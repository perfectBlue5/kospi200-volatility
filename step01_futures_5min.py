"""
step01_futures_5min.py
──────────────────────
선물 체결 틱 데이터(.dat) → 5분 집계 → parquet 저장

출력: output/futures_5min.parquet
컬럼: obsdate, obsdatetime, secid, price, volume

처리 흐름:
  1. 분기별 .dat 파일 읽기 → KOSPI200 선물 필터링
  2. 일별 거래량 최대 종목(근월물) 선택
  3. pd.cut으로 5분 bin 직접 계산 (groupby+resample 조합 회피)
  4. bin별 집계: 마지막 체결가, 거래량 합산
  5. 전체 격자 reindex → 체결 없는 bin ffill
     → 일별 구간 수가 정확히 M(75 또는 81)이 되도록 보장
     → step03 RV/BPV/TPQ 스케일링의 전제조건
  6. 일별 구간 수 검증 경고 출력
"""

import gc
from pathlib import Path
from time import time as timer

import pandas as pd
from tqdm import tqdm

from config import (
    FUTURES_DIR, OUTPUT_ROOT, FUTURES_5MIN_PATH,
    YEARS, QUARTERS, SKIP_QUARTERS_2014,
    DAT_COLUMNS, TRADING_START, TRADING_END, RESAMPLE_FREQ,
    M_AFTER, M_BEFORE, M_CHANGE_DATE,
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

M_CHANGE      = pd.Timestamp(M_CHANGE_DATE)
SESSION_START = pd.to_timedelta(TRADING_START)   # 09:00
SESSION_END   = pd.to_timedelta(TRADING_END)     # 15:45


# ── 헬퍼 함수 ─────────────────────────────────────────────────────────────────

def parse_trd_tm(s: pd.Series) -> pd.Series:
    """
    TRD_TM 파싱: '091939192' (9자리, HHMMSSMMM) → timedelta.
    원본 Series와 동일한 인덱스를 유지하며 파싱 불가 행은 NaT 반환.
    호출부에서 dropna로 처리.
    """
    s = s.astype(str).str.zfill(9)

    hours   = pd.to_numeric(s.str[0:2], errors="coerce")
    minutes = pd.to_numeric(s.str[2:4], errors="coerce")
    seconds = pd.to_numeric(s.str[4:6], errors="coerce")
    millis  = pd.to_numeric(s.str[6:9], errors="coerce")

    total_sec = hours * 3600 + minutes * 60 + seconds + millis / 1000
    return pd.to_timedelta(total_sec, unit="s")


def build_5min_grid(obsdate: pd.Timestamp) -> pd.DatetimeIndex:
    """
    해당 거래일의 5분 bin 시작 시각 격자 생성 (left-closed 기준).

    2016-08-01 이전: 09:00 ~ 15:10 시작 → 75구간
    2016-08-01 이후: 09:00 ~ 15:40 시작 → 81구간

    각 bin = [start, start+5min).
    마지막 bin = [15:40, 15:45) 또는 [15:10, 15:15).
    pd.cut(right=False)와 함께 사용.
    """
    if obsdate >= M_CHANGE:
        end_label = obsdate + pd.to_timedelta("15:40:00")
    else:
        end_label = obsdate + pd.to_timedelta("15:10:00")

    start_label = obsdate + pd.to_timedelta("09:00:00")
    return pd.date_range(start=start_label, end=end_label, freq=RESAMPLE_FREQ)


def read_futures_dat(path: Path) -> pd.DataFrame:
    """
    .dat 파일 읽기 → KOSPI200 선물 필터 → 필요 컬럼 정제.
    ISIN 앞 6자리 = 'KR4101' + 알파벳 한 자리 (KOSPI200 선물)
    반환 컬럼: obsdate, obsdatetime, secid, price, volume
    """
    df = pd.read_csv(
        path,
        delimiter="|",
        header=None,
        engine="python",
        on_bad_lines="skip",
        dtype=str,
    )

    # trailing 파이프로 생긴 빈 마지막 컬럼 제거
    if df.iloc[:, -1].isna().all() or (df.iloc[:, -1] == "").all():
        df = df.iloc[:, :-1]

    n_cols = min(len(DAT_COLUMNS), df.shape[1])
    df = df.iloc[:, :n_cols].copy()
    df.columns = DAT_COLUMNS[:n_cols]

    # KOSPI200 선물 필터
    df["ISIN_CODE"] = df["ISIN_CODE"].astype(str).str.strip()
    df = df[df["ISIN_CODE"].str.match(r"^KR4101[A-Z]")].copy()
    if df.empty:
        return pd.DataFrame()

    # 날짜 파싱
    df["TRD_DD"] = pd.to_datetime(
        df["TRD_DD"].astype(str).str.strip(),
        format="%Y%m%d",
        errors="coerce",
    )
    df = df.dropna(subset=["TRD_DD"]).copy()

    # 시각 파싱 — 인덱스 유지, NaT는 dropna로 제거
    df["TRD_TM"] = parse_trd_tm(df["TRD_TM"])
    df = df.dropna(subset=["TRD_TM"]).copy()

    # 정규 거래시간 필터: [09:00, 15:45]
    mask = (df["TRD_TM"] >= SESSION_START) & (df["TRD_TM"] <= SESSION_END)
    df = df[mask].copy()

    df["obsdate"]     = df["TRD_DD"]
    df["obsdatetime"] = df["TRD_DD"] + df["TRD_TM"]

    df["TRD_PRC"] = pd.to_numeric(df["TRD_PRC"], errors="coerce")
    df["TRDVOL"]  = pd.to_numeric(df["TRDVOL"],  errors="coerce")
    df = df.dropna(subset=["TRD_PRC", "TRDVOL"]).copy()
    df = df[df["TRD_PRC"] > 0].copy()

    return df.rename(columns={
        "ISIN_CODE": "secid",
        "TRD_PRC":   "price",
        "TRDVOL":    "volume",
    })[["obsdate", "obsdatetime", "secid", "price", "volume"]].reset_index(drop=True)


def resample_5min(df: pd.DataFrame) -> pd.DataFrame:
    """
    틱 데이터 → 5분 집계.

    처리 순서:
      1. 일별 거래량 최대 종목(근월물) 선택
      2. 날짜별 루프: pd.cut으로 5분 bin 직접 계산
      3. bin별 집계 (마지막 체결가, 거래량 합산)
      4. 전체 격자 reindex → 체결 없는 bin ffill
      5. ffill 후에도 NaN이면(장 시작 첫 bin 체결 없음) 제거
      6. 일별 구간 수 검증 경고
    """
    # 1. 근월물 선택: 날짜별 거래량 최대 secid
    daily_vol = df.groupby(["obsdate", "secid"])["volume"].sum().reset_index()
    nearest = (
        daily_vol
        .loc[daily_vol.groupby("obsdate")["volume"].idxmax()]
        [["obsdate", "secid"]]
        .reset_index(drop=True)
    )
    df = df.merge(nearest, on=["obsdate", "secid"], how="inner").copy()

    # secid lookup: 키를 pd.Timestamp로 명시적 보장 (groupby 키 타입 불일치 방지)
    secid_map = {
        pd.Timestamp(k): v
        for k, v in nearest.set_index("obsdate")["secid"].items()
    }

    results = []

    for obsdate, day_df in df.groupby("obsdate"):
        obsdate_ts = pd.Timestamp(obsdate)   # numpy.datetime64 → Timestamp 보장
        expected_M = M_AFTER if obsdate_ts >= M_CHANGE else M_BEFORE

        # 2. 5분 bin 격자 생성
        #    grid: 75 or 81개 bin 시작 시각 (DatetimeIndex)
        #    bin_edges: grid + 마지막 오른쪽 경계 1개 → pd.cut에 전달
        #    pd.DatetimeIndex.append() deprecated → 리스트 연결로 대체
        grid      = build_5min_grid(obsdate_ts)
        last_edge = grid[-1] + pd.Timedelta(RESAMPLE_FREQ)
        bin_edges = pd.DatetimeIndex(list(grid) + [last_edge])

        # pd.cut: right=False → [left, right) 구간, include_lowest=True
        day_df = day_df.copy()
        day_df["bin"] = pd.cut(
            day_df["obsdatetime"],
            bins=bin_edges,
            labels=grid,
            right=False,
            include_lowest=True,
        )

        day_df = day_df.dropna(subset=["bin"]).copy()
        day_df["bin"] = day_df["bin"].astype("datetime64[ns]")

        # 3. bin별 집계: 마지막 체결가, 거래량 합산
        agg = (
            day_df.groupby("bin", observed=True)
            .agg(price=("price", "last"), volume=("volume", "sum"))
        )

        # 4. 전체 격자 reindex → 체결 없는 bin NaN → ffill
        #    인덱스 이름 명시 후 reset_index → obsdatetime 컬럼으로 올라옴
        agg = agg.reindex(grid)
        agg.index.name = "obsdatetime"
        agg["price"]   = agg["price"].ffill()
        agg["volume"]  = agg["volume"].fillna(0)

        # 5. ffill 후에도 NaN인 행 제거 (장 시작 첫 bin에 체결이 전혀 없는 경우)
        agg = agg.dropna(subset=["price"])
        if agg.empty:
            continue

        agg = agg.reset_index()   # obsdatetime 컬럼으로 올라옴
        agg["obsdate"] = obsdate_ts
        agg["secid"]   = secid_map[obsdate_ts]   # Timestamp 키로 lookup

        # 6. 구간 수 검증
        actual_M = len(agg)
        if actual_M != expected_M:
            tqdm.write(
                f"  [WARN] {obsdate_ts.date()} "
                f"구간 수 {actual_M} ≠ 기대값 {expected_M}"
            )

        results.append(agg[["obsdate", "obsdatetime", "secid", "price", "volume"]])

    if not results:
        return pd.DataFrame(
            columns=["obsdate", "obsdatetime", "secid", "price", "volume"]
        )

    return (
        pd.concat(results, ignore_index=True)
        .sort_values(["obsdate", "obsdatetime"])
        .reset_index(drop=True)
    )


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main():
    t0 = timer()

    # 중간저장 디렉토리 (분기별 parquet)
    chunk_dir = OUTPUT_ROOT / "futures_5min_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    processed_chunks = []

    for year in YEARS:
        for quarter in QUARTERS:
            if year == 2014 and quarter in SKIP_QUARTERS_2014:
                continue

            # 이미 처리된 분기는 스킵
            chunk_path = chunk_dir / f"futures_5min_{year}_{quarter}.parquet"
            if chunk_path.exists():
                tqdm.write(f"[CACHED] {year} {quarter}  ({chunk_path.name})")
                processed_chunks.append(chunk_path)
                continue

            dat_path = FUTURES_DIR / f"DFKNXTRDSHRTH_{year}_{quarter}.dat"
            if not dat_path.exists():
                tqdm.write(f"[SKIP] {dat_path.name} not found")
                continue

            try:
                df_raw = read_futures_dat(dat_path)
                if df_raw.empty:
                    tqdm.write(f"[EMPTY] {year} {quarter}")
                    continue

                df_5min = resample_5min(df_raw)

                # 분기별 중간저장
                df_5min.to_parquet(chunk_path, index=False)
                processed_chunks.append(chunk_path)

                del df_raw, df_5min
                gc.collect()

                tqdm.write(f"[OK] {year} {quarter}  ({timer() - t0:.1f}s) → {chunk_path.name}")

            except Exception as e:
                tqdm.write(f"[ERROR] {year} {quarter}: {e}")

    if not processed_chunks:
        print("처리된 파일 없음")
        return

    # 중간저장된 분기별 parquet → 하나로 병합
    print(f"\n  분기별 파일 {len(processed_chunks)}개 병합 중...")
    df_all = pd.concat(
        [pd.read_parquet(p) for p in processed_chunks],
        ignore_index=True,
    )

    n_days = df_all["obsdate"].nunique()
    avg_M  = len(df_all) / n_days if n_days > 0 else 0

    print(f"\n저장 완료 → {FUTURES_5MIN_PATH}")
    print(f"행 수    : {len(df_all):,}")
    print(f"날짜 범위 : {df_all['obsdate'].min().date()} ~ {df_all['obsdate'].max().date()}")
    print(f"거래일 수 : {n_days}일  |  일평균 구간 수: {avg_M:.1f}")

    df_all.to_parquet(FUTURES_5MIN_PATH, index=False)


if __name__ == "__main__":
    main()