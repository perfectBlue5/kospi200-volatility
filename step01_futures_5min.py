"""
step01_futures_5min.py
──────────────────────
선물 체결 틱 데이터(.dat) → 5분 주가 집계 → CSV 저장

출력: output/futures_5min.csv
컬럼: obsdate, obsdatetime, secid, price, volume
"""

import gc
from pathlib import Path
from time import time as timer

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import (
    FUTURES_DIR, OUTPUT_ROOT,
    YEARS, QUARTERS, SKIP_QUARTERS_2014,
    DAT_COLUMNS, TRADING_START, TRADING_END, RESAMPLE_FREQ,
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
SAVE_PATH = OUTPUT_ROOT / "futures_5min.csv"


# ── 헬퍼 함수 ─────────────────────────────────────────────────────────────────

def read_futures_dat(path: Path) -> pd.DataFrame:
    """
    .dat 파일 읽기 → 필요한 컬럼만 추출 · 정제.
    KOSPI200 선물만 필터링 (ISIN 앞 7자리 = KR4101F).
    """
    df = pd.read_csv(
        path, delimiter="|", header=None, engine="python",
        on_bad_lines="skip",
    )
    # 컬럼 수가 파일마다 다를 수 있음 (BRD_ID 등 후기 추가 컬럼)
    n_cols = min(len(DAT_COLUMNS), df.shape[1])
    df = df.iloc[:, :n_cols]
    df.columns = DAT_COLUMNS[:n_cols]

    # KOSPI200 선물 필터 (KR4 + 101 + F…)
    df["ISIN_CODE"] = df["ISIN_CODE"].astype(str)
    df = df[df["ISIN_CODE"].str.match(r"^KR4101F")]

    # 필요 컬럼만 남기기
    df = df[["ISIN_CODE", "TRD_PRC", "TRDVOL", "TRD_DD", "TRD_TM",
             "ACC_TRDVOL"]].copy()

    # 날짜·시각 파싱
    df["TRD_DD"] = pd.to_datetime(df["TRD_DD"].astype(str), format="%Y%m%d",
                                  errors="coerce")
    df = df.dropna(subset=["TRD_DD"])

    df["TRD_TM"] = df["TRD_TM"].astype(str).str.zfill(9)
    df = df[df["TRD_TM"].str.len() == 9]

    df["TRD_TM"] = pd.to_timedelta(
        df["TRD_TM"].str[0:2] + "h" +
        df["TRD_TM"].str[2:4] + "m" +
        df["TRD_TM"].str[4:6] + "s" +
        df["TRD_TM"].str[6:9] + "ms",
        errors="coerce",
    )
    df = df.dropna(subset=["TRD_TM"])

    df["obsdate"]     = df["TRD_DD"]
    df["obsdatetime"] = df["TRD_DD"] + df["TRD_TM"]

    # 정규 거래시간만 (09:00 ~ 15:45)
    session_start = pd.to_timedelta(TRADING_START)
    session_end   = pd.to_timedelta(TRADING_END)
    df = df[(df["TRD_TM"] >= session_start) & (df["TRD_TM"] <= session_end)]

    df["TRD_PRC"] = pd.to_numeric(df["TRD_PRC"], errors="coerce")
    df["TRDVOL"]  = pd.to_numeric(df["TRDVOL"],  errors="coerce")
    df = df.dropna(subset=["TRD_PRC", "TRDVOL"])

    df = df.rename(columns={"ISIN_CODE": "secid", "TRD_PRC": "price",
                             "TRDVOL": "volume"})
    return df[["obsdate", "obsdatetime", "secid", "price", "volume"]]


def resample_5min(df: pd.DataFrame) -> pd.DataFrame:
    """
    틱 데이터 → 5분 집계.
    가장 거래량이 많은 근월물(secid)을 일별로 선택한 뒤 resample.
    """
    # 근월물 선택: 날짜별로 거래량 가장 많은 secid
    daily_vol = (
        df.groupby(["obsdate", "secid"])["volume"]
        .sum()
        .reset_index()
    )
    nearest = (
        daily_vol.loc[daily_vol.groupby("obsdate")["volume"].idxmax()]
        [["obsdate", "secid"]]
    )
    df = df.merge(nearest, on=["obsdate", "secid"], how="inner")

    # 5분 resample: 마지막 체결가, 거래량 합산
    df = df.set_index("obsdatetime")
    df_5min = (
        df.groupby(["obsdate", "secid"])
        .resample(RESAMPLE_FREQ)
        .agg(price=("price", "last"), volume=("volume", "sum"))
        .dropna(subset=["price"])
        .reset_index()
    )
    # 전방 채우기 (체결 없는 5분 구간)
    df_5min["price"] = (
        df_5min.groupby(["obsdate", "secid"])["price"]
        .transform(lambda x: x.ffill())
    )
    return df_5min.sort_values(["obsdate", "obsdatetime"]).reset_index(drop=True)


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main():
    chunks = []
    t0 = timer()

    for year in YEARS:
        for quarter in QUARTERS:
            if year == 2014 and quarter in SKIP_QUARTERS_2014:
                continue

            dat_path = FUTURES_DIR / f"DFKNXTRDSHRTH_{year}_{quarter}.dat"
            if not dat_path.exists():
                tqdm.write(f"[SKIP] {dat_path.name} not found")
                continue

            try:
                df_raw  = read_futures_dat(dat_path)
                df_5min = resample_5min(df_raw)
                chunks.append(df_5min)

                del df_raw, df_5min
                gc.collect()

                elapsed = timer() - t0
                tqdm.write(f"[OK] {year} {quarter}  ({elapsed:.1f}s)")

            except Exception as e:
                tqdm.write(f"[ERROR] {year} {quarter}: {e}")

    if chunks:
        df_all = pd.concat(chunks, ignore_index=True)
        df_all.to_csv(SAVE_PATH, index=False)
        print(f"\n저장 완료 → {SAVE_PATH}")
        print(f"행 수: {len(df_all):,}  |  날짜 범위: {df_all['obsdate'].min()} ~ {df_all['obsdate'].max()}")
    else:
        print("처리된 파일 없음")


if __name__ == "__main__":
    main()
