"""
step02_options_5min.py
──────────────────────
옵션 체결 틱 데이터(.dat) → 5분 집계 → MFIV² 계산 → parquet 저장

VKOSPI(V-KOSPI 200) 방법론을 정확히 준수하여 구현.
참조: KRX 「코스피 200 변동성지수 산출방법」 (2024.04)

출력:
  output/options_5min.parquet   옵션별 5분 최종 약정가 + volume
  output/mfiv_5min.parquet      5분 MFIV² 시계열 (step03 입력)
  output/mfiv_daily.parquet     일별 대표 MFIV (장 마감 직전 값)

주요 설계 결정 (VKOSPI 문서 기준):
  ① 가격 = 약정가격 (체결가)
     VKOSPI §2.8: "행사가격이 Ki인 옵션의 당일 중 가장 나중에 성립된 약정가격"
     → bid/ask mid가 아님. 5분 bin 내 마지막 체결가를 직접 사용.
  ② K0 = F 이상이면서 F에 가장 가까운 행사가격
     VKOSPI §2.5: "선도지수와 같거나 높은 행사가격 중 당해 선도지수와 가장 가까운 행사가격"
     (VIX는 반대로 F 이하에서 선택 — 여기서는 VKOSPI를 따름)
  ③ 선도지수 F: |Call - Put|이 최소인 행사가격에서 역산
     VKOSPI §2.4: "콜옵션가격과 풋옵션가격 차이의 절대값이 최소인 행사가격"
     단, "코스피200 지수와 가장 가까운 3개의 행사가격이거나,
          직전 F와 코스피200 사이의 행사가격" 범위 제한.
     → 우리는 선물가격을 기초자산 proxy로 사용하여 가까운 3개 행사가격으로 제한.
  ④ τ = 잔존기간(초) / 연간기간(초)
     VKOSPI §2.1: "모든 기간은 초 단위로 산출"
     잔존기간 = 산출시점 ~ 만기일 15:30 (2016-08-01 이전은 15:15)
     연간기간 = 365 × 86400 = 31,536,000초
  ⑤ Truncation rule
     VKOSPI §2.8: "행사가격이 Ki-1, Ki, Ki+1인 연속된 3개 옵션의 최종 약정가격 또는
     기준가격이 최저가인 0.01포인트에 해당하는 경우, 행사가격이 Ki인 옵션보다
     외가격인 옵션들의 최종 약정가격 또는 기준가격은 0.01포인트로 간주"
  ⑥ 옵션 보충 (BS 추정): 미구현
     논문은 보간(interpolation)을 생략하고 최근월 옵션만 사용.
     VKOSPI의 BS 보충은 상장되지 않은 행사가격을 위한 것이며,
     우리 데이터에는 실제 상장된 옵션만 있으므로 보충 불필요.
  ⑦ Q(K0) = (Call + Put) / 2
     VKOSPI §2.8, VIX 문서 동일: K0에서는 콜과 풋의 평균가격 사용.
  ⑧ 금리 = CD91일물 (연율, 만기 무관 flat term structure)
     VKOSPI §2.3: 「KRX 파생상품지수 등 기본방법론」에서 정하는 금리
  ⑨ ffill 미적용 (옵션)
     체결 없는 5분 구간은 stale price 위험 → 실제 체결 있는 bin만 사용.
"""

import gc
from pathlib import Path
from time import time as timer
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import (
    OPTIONS_DIR, FUTURES_5MIN_PATH, CD91_PATH, OUTPUT_ROOT,
    OPTIONS_5MIN_PATH, MFIV_5MIN_PATH,
    YEARS, QUARTERS, SKIP_QUARTERS_2014,
    DAT_COLUMNS, TRADING_START, TRADING_END, RESAMPLE_FREQ,
    SKIP_DTE, YEAR_MAP, MONTH_MAP,
    M_AFTER, M_BEFORE, M_CHANGE_DATE,
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

MFIV_DAILY_PATH = OUTPUT_ROOT / "mfiv_daily.parquet"

N_WORKERS    = max(1, cpu_count() - 1)
M_CHANGE     = pd.Timestamp(M_CHANGE_DATE)
SESSION_START = pd.to_timedelta(TRADING_START)
SESSION_END   = pd.to_timedelta(TRADING_END)

# 연간 초 수 (VKOSPI 기준: 365일)
SECONDS_PER_YEAR = 365 * 86400  # 31,536,000

# 옵션 최저가 (truncation rule 기준)
MIN_OPTION_PRICE = 0.01


# ══════════════════════════════════════════════════════════════════════════════
#  헬퍼 함수
# ══════════════════════════════════════════════════════════════════════════════

def parse_trd_tm(s: pd.Series) -> pd.Series:
    """TRD_TM '091939192' (9자리 HHMMSSMMM) → timedelta."""
    s = s.astype(str).str.zfill(9)
    hours   = pd.to_numeric(s.str[0:2], errors="coerce")
    minutes = pd.to_numeric(s.str[2:4], errors="coerce")
    seconds = pd.to_numeric(s.str[4:6], errors="coerce")
    millis  = pd.to_numeric(s.str[6:9], errors="coerce")
    total_sec = hours * 3600 + minutes * 60 + seconds + millis / 1000
    return pd.to_timedelta(total_sec, unit="s")


def build_5min_grid(obsdate: pd.Timestamp) -> pd.DatetimeIndex:
    """해당 거래일의 5분 bin 시작 시각 격자 생성."""
    end_label   = obsdate + pd.to_timedelta(
        "15:40:00" if obsdate >= M_CHANGE else "15:10:00"
    )
    start_label = obsdate + pd.to_timedelta("09:00:00")
    return pd.date_range(start=start_label, end=end_label, freq=RESAMPLE_FREQ)


def _second_thursday(year: int, month: int) -> pd.Timestamp:
    """해당 연월의 두 번째 목요일 (KOSPI200 옵션 만기일)."""
    first  = pd.Timestamp(year, month, 1)
    offset = (3 - first.weekday()) % 7
    return first + pd.Timedelta(days=offset) + pd.Timedelta(weeks=1)


def _expiry_time(obsdate: pd.Timestamp) -> pd.Timedelta:
    """
    만기일의 거래 종료 시각 (VKOSPI 기준).
    VKOSPI §2.1: "만기 또는 최종거래일 15:30까지"
    2016-08-01 이전: 만기일 거래시간 ~14:50 이지만, VKOSPI는 15:30 기준.
    → 일관되게 15:30 사용 (KRX 산출방법 원문 기준).
    """
    return pd.to_timedelta("15:30:00")


# ══════════════════════════════════════════════════════════════════════════════
#  ISIN 파싱
# ══════════════════════════════════════════════════════════════════════════════

def parse_options_isin(df: pd.DataFrame) -> pd.DataFrame:
    """
    KOSPI200 옵션 ISIN 파싱 (벡터화).

    ISIN 구조 (12자리):
      [0:2]  = 'KR'       국가코드
      [2]    = '4'         고정
      [3]    = '2'/'3'     2=콜, 3=풋
      [4:6]  = '01'        거래대상 (코스피200)
      [6]    = 만기연도 코드 (YEAR_MAP)
      [7]    = 만기월 코드 (MONTH_MAP)
      [8:11] = 행사가격 3자리 코드
      [11]   = 체크디짓

    행사가격 변환:
      끝자리 0, 5 → 정수 그대로 (예: 260 → 260.0)
      끝자리 2, 7 → +0.5 (예: 257 → 257.5, 262 → 262.5)
      → KOSPI200 옵션 2.5pt 간격에 정확히 부합
    """
    isin = df["ISIN_CODE"].astype(str).str.strip()

    # KOSPI200 옵션 필터: KR4 + (2 or 3) + 01 + ...
    mask = (
        (isin.str.len() == 12) &
        (isin.str[:3] == "KR4") &
        isin.str[3].isin(["2", "3"]) &
        (isin.str[4:6] == "01")
    )
    df   = df[mask].copy()
    isin = isin[mask]

    df["cpflag"]   = np.where(isin.str[3] == "2", "C", "P")
    df["expyear"]  = isin.str[6].map(YEAR_MAP)
    df["expmonth"] = isin.str[7].map(MONTH_MAP)

    # 행사가격 추출: ISIN[8:11]
    strike_code = isin.str[8:11]
    base        = pd.to_numeric(strike_code, errors="coerce")
    last_digit  = strike_code.str[-1]
    df["strike"] = np.where(
        last_digit.isin(["0", "5"]), base,
        np.where(last_digit.isin(["2", "7"]), base + 0.5, np.nan)
    )

    n_before  = len(df)
    df        = df.dropna(subset=["expyear", "expmonth", "strike"])
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        tqdm.write(f"  [WARN] ISIN 파싱 실패 {n_dropped}행 제거")

    df["expyear"]  = df["expyear"].astype(int)
    df["expmonth"] = df["expmonth"].astype(int)
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  틱 데이터 읽기
# ══════════════════════════════════════════════════════════════════════════════

# LST_ASKBID_TP_CD는 MFIV 계산에 불필요 (약정가격 = 체결가 직접 사용)
_NEEDED_COLS = ["ISIN_CODE", "TRD_PRC", "TRDVOL", "TRD_DD", "TRD_TM"]


def read_options_dat(path: Path) -> pd.DataFrame:
    """
    .dat 파일 읽기 → KOSPI200 옵션 필터 → 정제.

    반환 컬럼: obsdate, obsdatetime, cpflag, expyear, expmonth,
              strike, price, volume
    """
    col_indices = [DAT_COLUMNS.index(c) for c in _NEEDED_COLS
                   if c in DAT_COLUMNS]

    df = pd.read_csv(
        path,
        delimiter="|",
        header=None,
        engine="c",
        on_bad_lines="skip",
        dtype=str,
        usecols=col_indices,
    )
    df.columns = _NEEDED_COLS

    # 날짜/시각 파싱
    df["TRD_DD"] = pd.to_datetime(
        df["TRD_DD"].astype(str).str.strip(),
        format="%Y%m%d", errors="coerce",
    )
    df = df.dropna(subset=["TRD_DD"]).copy()

    df["TRD_TM"] = parse_trd_tm(df["TRD_TM"])
    df = df.dropna(subset=["TRD_TM"]).copy()

    # 정규 거래시간 필터
    mask = (df["TRD_TM"] >= SESSION_START) & (df["TRD_TM"] <= SESSION_END)
    df = df[mask].copy()

    df["obsdate"]     = df["TRD_DD"]
    df["obsdatetime"] = df["TRD_DD"] + df["TRD_TM"]

    # 가격/수량 파싱
    df["TRD_PRC"] = pd.to_numeric(df["TRD_PRC"], errors="coerce")
    df["TRDVOL"]  = pd.to_numeric(df["TRDVOL"],  errors="coerce")
    df = df.dropna(subset=["TRD_PRC", "TRDVOL"]).copy()
    df = df[df["TRD_PRC"] > 0].copy()

    df = df.rename(columns={"TRD_PRC": "price", "TRDVOL": "volume"})

    # ISIN 파싱
    df = parse_options_isin(df)

    return df[[
        "obsdate", "obsdatetime", "cpflag", "expyear", "expmonth",
        "strike", "price", "volume",
    ]].reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
#  5분 집계 (약정가격 기준, ffill 없음)
# ══════════════════════════════════════════════════════════════════════════════

def resample_options_5min(df: pd.DataFrame) -> pd.DataFrame:
    """
    옵션 틱 → 5분 집계.

    VKOSPI §2.8: "당일 중 가장 나중에 성립된 약정가격" 사용.
    → 5분 bin 내 마지막 체결가 = bin의 대표 약정가격.
    → bid/ask 구분 불필요. 체결가 자체가 약정가격.
    → 체결 없는 bin은 ffill 없이 제거 (stale price 방지).
    """
    ym_pairs = df[["expyear", "expmonth"]].drop_duplicates()
    exp_map  = {
        (int(r.expyear), int(r.expmonth)):
            _second_thursday(int(r.expyear), int(r.expmonth))
        for r in ym_pairs.itertuples()
    }

    key_cols = ["cpflag", "expyear", "expmonth", "strike"]
    results  = []

    for obsdate, day_df in df.groupby("obsdate"):
        obsdate_ts = pd.Timestamp(obsdate)

        # 시간순 정렬 보장: .last()가 가장 나중 체결가를 반환하도록
        day_df = day_df.sort_values("obsdatetime")

        # 5분 bin 계산
        grid      = build_5min_grid(obsdate_ts)
        last_edge = grid[-1] + pd.Timedelta(RESAMPLE_FREQ)
        bin_edges = pd.DatetimeIndex(list(grid) + [last_edge])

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

        # (종목키 + bin)별 집계: 마지막 체결가, 거래량 합산
        agg = (
            day_df
            .groupby(key_cols + ["bin"], observed=True)
            .agg(price=("price", "last"), volume=("volume", "sum"))
            .reset_index()
            .rename(columns={"bin": "obsdatetime"})
        )

        if agg.empty:
            continue

        agg["obsdate"] = obsdate_ts
        results.append(agg)

    if not results:
        return pd.DataFrame()

    df_out = pd.concat(results, ignore_index=True)

    # expdate, DTE 추가
    df_out["expdate"] = df_out.apply(
        lambda r: exp_map.get((int(r["expyear"]), int(r["expmonth"])), pd.NaT),
        axis=1,
    )
    df_out["expdate"] = pd.to_datetime(df_out["expdate"])
    df_out["DTE"]     = (df_out["expdate"] - df_out["obsdate"]).dt.days

    return df_out[[
        "obsdate", "obsdatetime", "cpflag", "expyear", "expmonth",
        "strike", "price", "volume", "expdate", "DTE",
    ]].sort_values(["obsdate", "obsdatetime", "strike"]).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MFIV 계산 (VKOSPI 방법론 정밀 구현)
# ══════════════════════════════════════════════════════════════════════════════

def _apply_truncation_rule(prices: dict, ks_sorted: np.ndarray,
                           K0: float, side: str) -> dict:
    """
    VKOSPI §2.8 truncation rule 적용.

    원문: "행사가격이 Ki-1, Ki, Ki+1인 연속된 3개 옵션의 최종 약정가격이
           최저가인 0.01포인트에 해당하는 경우,
           행사가격이 Ki인 옵션보다 외가격인 옵션들의 약정가격은
           0.01포인트로 간주합니다."

    해석: Ki-1, Ki, Ki+1 (중심이 Ki) 세 개 모두 ≤ 0.01이면,
          Ki보다 더 외가격인 모든 옵션 = 0.01.

    side='put':  K0 아래 풋 영역. 외가격 = Ki보다 낮은 행사가.
                 K0에 가까운 쪽(높은 K)에서 시작하여 낮은 K 방향으로 스캔.
    side='call': K0 위 콜 영역. 외가격 = Ki보다 높은 행사가.
                 K0에 가까운 쪽(낮은 K)에서 시작하여 높은 K 방향으로 스캔.
    """
    result = dict(prices)

    def _is_min_price(k):
        p = result.get(k, np.nan)
        return (not np.isnan(p)) and (p <= MIN_OPTION_PRICE)

    if side == "put":
        # K0 아래를 높은→낮은 순으로 나열 (ATM에서 OTM 방향)
        ks_otm = sorted([k for k in ks_sorted if k < K0], reverse=True)
        # 슬라이딩 윈도우: ks_otm[i-1], ks_otm[i], ks_otm[i+1] = Ki+1, Ki, Ki-1
        # (역순이므로 인덱스 i-1이 더 높은 행사가 = Ki+1)
        for i in range(1, len(ks_otm) - 1):
            k_plus1  = ks_otm[i - 1]   # Ki+1 (K0쪽, 더 ITM)
            k_center = ks_otm[i]       # Ki
            k_minus1 = ks_otm[i + 1]   # Ki-1 (더 OTM)
            if (_is_min_price(k_plus1) and
                _is_min_price(k_center) and
                _is_min_price(k_minus1)):
                # Ki보다 외가격 = Ki보다 낮은 모든 행사가
                for j in range(i, len(ks_otm)):
                    result[ks_otm[j]] = MIN_OPTION_PRICE
                break

    elif side == "call":
        # K0 위를 낮은→높은 순으로 나열 (ATM에서 OTM 방향)
        ks_otm = sorted([k for k in ks_sorted if k > K0])
        for i in range(1, len(ks_otm) - 1):
            k_minus1 = ks_otm[i - 1]   # Ki-1 (K0쪽, 더 ITM)
            k_center = ks_otm[i]       # Ki
            k_plus1  = ks_otm[i + 1]   # Ki+1 (더 OTM)
            if (_is_min_price(k_minus1) and
                _is_min_price(k_center) and
                _is_min_price(k_plus1)):
                # Ki보다 외가격 = Ki보다 높은 모든 행사가
                for j in range(i, len(ks_otm)):
                    result[ks_otm[j]] = MIN_OPTION_PRICE
                break

    return result


def _mfiv_one_worker(args):
    """
    단일 (obsdate, obsdatetime) 스냅샷의 MFIV² 계산.

    VKOSPI 산출공식:
      σ² = (2/T) Σ [ΔKi/Ki²] e^{rT} Q(Ki) − (1/T)(F/K0 − 1)²

    여기서:
      T   = τ (잔존기간, 연환산)
      F   = 선도지수
      K0  = F 이상이면서 F에 가장 가까운 행사가격
      Q(Ki): Ki < K0 → put, Ki > K0 → call, Ki = K0 → (call+put)/2
      ΔKi = (Ki+1 − Ki-1)/2, 양 끝은 인접 간격
    """
    (obsdate, obsdatetime, r, tau_seconds,
     calls_dict, puts_dict, ks, futures_price) = args

    tau = tau_seconds / SECONDS_PER_YEAR

    if tau <= 0 or len(ks) < 2:
        return (obsdate, obsdatetime, np.nan)

    calls = pd.Series(calls_dict)
    puts  = pd.Series(puts_dict)
    common = sorted(calls.index.intersection(puts.index))

    if len(common) == 0:
        return (obsdate, obsdatetime, np.nan)

    # ── 선도지수 F 결정 (VKOSPI §2.4) ────────────────────────────────────
    # "콜옵션가격과 풋옵션가격 차이의 절대값이 최소인 행사가격"
    # 단, "코스피200지수와 가장 가까운 3개의 행사가격" 범위 제한
    # → 선물가격을 기초자산 proxy로 사용

    common_arr = np.array(common)

    if np.isnan(futures_price) or futures_price <= 0:
        # 선물가격 없으면 전체 common에서 선택
        candidates = common_arr
    else:
        # 선물가격에 가장 가까운 3개 행사가격으로 제한
        dists = np.abs(common_arr - futures_price)
        idx_sorted = np.argsort(dists)
        candidates = common_arr[idx_sorted[:min(3, len(common_arr))]]

    # candidates 중 |Call - Put| 최소인 행사가격
    best_K = None
    best_diff = np.inf
    for k in candidates:
        diff = abs(calls[k] - puts[k])
        if diff < best_diff:
            best_diff = diff
            best_K = k

    if best_K is None:
        return (obsdate, obsdatetime, np.nan)

    F = best_K + np.exp(r * tau) * (calls[best_K] - puts[best_K])

    # ── K0 결정 (VKOSPI §2.5) ────────────────────────────────────────────
    # "선도지수와 같거나 높은 행사가격 중 당해 선도지수와 가장 가까운 행사가격"
    ks_arr = np.array(ks)
    valid_K0 = ks_arr[ks_arr >= F]
    if len(valid_K0) > 0:
        K0 = valid_K0[0]   # 이미 정렬되어 있으므로 첫 번째 = F에 가장 가까운
    else:
        K0 = ks_arr[-1]    # 모든 행사가격이 F 미만이면 가장 높은 것

    # ── Truncation rule (VKOSPI §2.8) ────────────────────────────────────
    puts_t  = _apply_truncation_rule(puts_dict,  ks_arr, K0, "put")
    calls_t = _apply_truncation_rule(calls_dict, ks_arr, K0, "call")

    # ── 사용할 스트라이크만 선별 (VIX/VKOSPI: selected options) ────────────
    # K < K0: 풋 가격이 있는 것만
    # K > K0: 콜 가격이 있는 것만
    # K = K0: 콜 또는 풋 중 하나라도 있으면 포함
    # ΔK는 이 선별된 스트라이크만으로 계산해야 정확
    used_ks = []
    used_prices = []

    for k in ks_arr:
        if k < K0:
            p = puts_t.get(k, np.nan)
            if not np.isnan(p) and p > 0:
                used_ks.append(k)
                used_prices.append(p)
        elif k > K0:
            p = calls_t.get(k, np.nan)
            if not np.isnan(p) and p > 0:
                used_ks.append(k)
                used_prices.append(p)
        else:
            # K0: 콜과 풋의 평균
            p_c = calls_t.get(k, np.nan)
            p_p = puts_t.get(k, np.nan)
            if np.isnan(p_c) and np.isnan(p_p):
                continue
            elif np.isnan(p_c):
                p = p_p
            elif np.isnan(p_p):
                p = p_c
            else:
                p = 0.5 * (p_c + p_p)
            if p > 0:
                used_ks.append(k)
                used_prices.append(p)

    if len(used_ks) < 2:
        return (obsdate, obsdatetime, np.nan)

    used_ks = np.array(used_ks)
    used_prices = np.array(used_prices)

    # ── ΔKi 계산 (선별된 스트라이크만) ─────────────────────────────────────
    n  = len(used_ks)
    dk = np.empty(n)
    dk[0]    = used_ks[1] - used_ks[0]
    dk[-1]   = used_ks[-1] - used_ks[-2]
    if n > 2:
        dk[1:-1] = (used_ks[2:] - used_ks[:-2]) / 2

    # ── σ² 적분 ───────────────────────────────────────────────────────────
    exp_rtau = np.exp(r * tau)
    total    = np.sum((dk / used_ks ** 2) * exp_rtau * used_prices)

    mfiv2 = (2.0 / tau) * total - (1.0 / tau) * (F / K0 - 1.0) ** 2

    # 수치적으로 음수가 될 수 있음 → 0으로 clamp
    return (obsdate, obsdatetime, float(max(mfiv2, 0.0)))


def calc_mfiv_parallel(df_options: pd.DataFrame,
                       df_cd91: pd.DataFrame,
                       df_futures_5min: pd.DataFrame = None):
    """
    옵션 5분 약정가 → MFIV² 시계열 계산 (병렬처리).

    처리 순서:
      1. DTE > SKIP_DTE 필터 → 근월물(DTE 최소) 선택
      2. CD91 금리 merge → r 계산
      3. τ(초) = (만기일 15:30 − 산출시점) 을 초 단위로 계산
      4. 선물 5분 가격 lookup (F 후보 제한용)
      5. 5분 스냅샷별 worker args 준비
      6. multiprocessing Pool로 병렬 계산
      7. mfiv_5min + mfiv_daily 반환
    """
    df = df_options[df_options["DTE"] > SKIP_DTE].copy()
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    # 근월물 선택: 날짜별 DTE 최소
    min_dte = (
        df.groupby("obsdate")["DTE"].min()
        .reset_index().rename(columns={"DTE": "min_DTE"})
    )
    df = df.merge(min_dte, on="obsdate")
    df = df[df["DTE"] == df["min_DTE"]].drop(columns="min_DTE")

    # 금리 merge
    df = df.merge(df_cd91, on="obsdate", how="left")
    df["rate_annual"] = df["rate_annual"].ffill().fillna(0)
    df["r"] = df["rate_annual"] / 100

    # τ 계산: 초 단위 (VKOSPI §2.1)
    # 만기 시각 = expdate + 15:30:00
    # 산출시점 = obsdatetime
    # τ(초) = (만기시각 - 산출시점).total_seconds()
    expiry_time_td = _expiry_time(None)  # 15:30:00
    df["expiry_datetime"] = df["expdate"] + expiry_time_td
    df["tau_seconds"] = (
        df["expiry_datetime"] - df["obsdatetime"]
    ).dt.total_seconds()

    # 선물 가격을 옵션 데이터에 merge (F 후보 제한용)
    # merge 기반이므로 datetime 타입 불일치 걱정 없음
    if df_futures_5min is not None and not df_futures_5min.empty:
        futures_price_df = (
            df_futures_5min[["obsdatetime", "price"]]
            .rename(columns={"price": "futures_price"})
            .drop_duplicates(subset=["obsdatetime"], keep="last")
        )
        df = df.merge(futures_price_df, on="obsdatetime", how="left")
    else:
        df["futures_price"] = np.nan

    print("  worker args 준비 중...")
    args_list = []
    dte_map   = {}

    for (obsdate, obsdatetime), grp in df.groupby(
        ["obsdate", "obsdatetime"], sort=False
    ):
        od  = pd.Timestamp(obsdate)
        odt = pd.Timestamp(obsdatetime)

        r_val          = float(grp["r"].iloc[0])
        tau_seconds    = float(grp["tau_seconds"].iloc[0])
        futures_price  = float(grp["futures_price"].iloc[0]) if pd.notna(grp["futures_price"].iloc[0]) else np.nan

        calls_dict = (
            grp[grp["cpflag"] == "C"]
            .groupby("strike")["price"].last()
            .to_dict()
        )
        puts_dict = (
            grp[grp["cpflag"] == "P"]
            .groupby("strike")["price"].last()
            .to_dict()
        )
        ks = sorted(grp["strike"].unique().tolist())

        args_list.append(
            (od, odt, r_val, tau_seconds,
             calls_dict, puts_dict, ks, futures_price)
        )
        dte_map[(od, odt)] = int(grp["DTE"].iloc[0])

    print(f"  MFIV 병렬계산 ({N_WORKERS} workers, {len(args_list):,}건)...")
    with Pool(N_WORKERS) as pool:
        results = list(tqdm(
            pool.imap(_mfiv_one_worker, args_list, chunksize=500),
            total=len(args_list),
            desc="MFIV 계산",
        ))

    rows = [
        {
            "obsdate":     od,
            "obsdatetime": odt,
            "mfiv2":       v,
            "DTE":         dte_map.get((od, odt), np.nan),
        }
        for od, odt, v in results if not np.isnan(v)
    ]
    mfiv_5min = pd.DataFrame(rows)

    if mfiv_5min.empty:
        return mfiv_5min, pd.DataFrame()

    mfiv_daily = (
        mfiv_5min
        .sort_values(["obsdate", "obsdatetime"])
        .groupby("obsdate")
        .agg(mfiv2=("mfiv2", "last"), DTE=("DTE", "last"))
        .reset_index()
    )

    return mfiv_5min, mfiv_daily


# ══════════════════════════════════════════════════════════════════════════════
#  메인
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print(f"CPU 코어: {cpu_count()}개, 사용: {N_WORKERS}개")

    # ── Phase 1: 옵션 틱 → 5분 약정가 집계 ────────────────────────────────
    print("\n=== Phase 1: 옵션 틱 → 5분 약정가 집계 ===")

    # 중간저장 디렉토리 (분기별 parquet)
    chunk_dir = OUTPUT_ROOT / "options_5min_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    t0 = timer()
    processed_chunks = []

    for year in YEARS:
        for quarter in QUARTERS:
            if year == 2014 and quarter in SKIP_QUARTERS_2014:
                continue

            # 이미 처리된 분기는 스킵 (중간저장 존재 시)
            chunk_path = chunk_dir / f"options_5min_{year}_{quarter}.parquet"
            if chunk_path.exists():
                tqdm.write(f"[CACHED] {year} {quarter}  ({chunk_path.name})")
                processed_chunks.append(chunk_path)
                continue

            dat_path = OPTIONS_DIR / f"DOKNXTRDSHRTH_{year}_{quarter}.dat"
            if not dat_path.exists():
                tqdm.write(f"[SKIP] {dat_path.name} not found")
                continue

            try:
                df_raw = read_options_dat(dat_path)
                if df_raw.empty:
                    tqdm.write(f"[EMPTY] {year} {quarter}")
                    continue

                df_5min = resample_options_5min(df_raw)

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
    df_options = pd.concat(
        [pd.read_parquet(p) for p in processed_chunks],
        ignore_index=True,
    )

    df_options.to_parquet(OPTIONS_5MIN_PATH, index=False)
    print(f"\noptions_5min 저장 완료 → {OPTIONS_5MIN_PATH}")
    print(f"행 수    : {len(df_options):,}")
    print(f"날짜 범위 : {df_options['obsdate'].min().date()} "
          f"~ {df_options['obsdate'].max().date()}")
    print(f"고유 행사가격 수: {df_options['strike'].nunique()}")
    print(f"행사가격 범위: {df_options['strike'].min()} ~ {df_options['strike'].max()}")

    # ── Phase 2: MFIV 계산 ────────────────────────────────────────────────
    print("\n=== Phase 2: MFIV 계산 (VKOSPI 방법론) ===")

    # CD91 금리 로드
    # 실제 파일 형식: BOM-UTF8, 컬럼 "변환"(날짜 YYYY/MM/DD), "원자료"(연율 %)
    if CD91_PATH.exists():
        df_cd91 = pd.read_csv(CD91_PATH, encoding="utf-8-sig")
        df_cd91 = df_cd91.rename(columns={
            df_cd91.columns[0]: "obsdate",
            df_cd91.columns[1]: "rate_annual",
        })
        df_cd91["obsdate"]     = pd.to_datetime(df_cd91["obsdate"])
        df_cd91["rate_annual"] = pd.to_numeric(df_cd91["rate_annual"], errors="coerce")
        df_cd91 = df_cd91.dropna(subset=["obsdate", "rate_annual"]).reset_index(drop=True)
        print(f"  CD91 금리 로드: {len(df_cd91)}일, "
              f"{df_cd91['rate_annual'].min():.2f}% ~ {df_cd91['rate_annual'].max():.2f}%")
    else:
        print("[WARNING] CD91.csv 없음 → 금리 0% 가정")
        df_cd91 = pd.DataFrame({
            "obsdate":     pd.to_datetime(df_options["obsdate"].unique()),
            "rate_annual": 0.0,
        })

    # 선물 5분 가격 로드 (F 후보 제한용)
    df_futures_5min = None
    if FUTURES_5MIN_PATH.exists():
        print("  선물 5분 데이터 로드 중...")
        df_futures_5min = pd.read_parquet(FUTURES_5MIN_PATH)
        print(f"  선물 5분 데이터: {len(df_futures_5min):,}행")
    else:
        print("  [INFO] 선물 5분 데이터 없음 → F 후보 제한 없이 전체 스트라이크 사용")

    mfiv_5min, mfiv_daily = calc_mfiv_parallel(
        df_options, df_cd91, df_futures_5min
    )

    if mfiv_5min.empty:
        print("[ERROR] MFIV 계산 결과 없음")
        return

    mfiv_5min.to_parquet(MFIV_5MIN_PATH, index=False)
    mfiv_daily.to_parquet(MFIV_DAILY_PATH, index=False)

    print(f"\nmfiv_5min  저장 → {MFIV_5MIN_PATH}  ({len(mfiv_5min):,}행)")
    print(f"mfiv_daily 저장 → {MFIV_DAILY_PATH}  ({len(mfiv_daily):,}일)")
    print(f"날짜 범위: {mfiv_daily['obsdate'].min().date()} "
          f"~ {mfiv_daily['obsdate'].max().date()}")

    # 기본 통계 출력
    print(f"\nMFIV² 통계 (일별 마지막):")
    print(f"  mean:   {mfiv_daily['mfiv2'].mean():.6f}")
    print(f"  median: {mfiv_daily['mfiv2'].median():.6f}")
    print(f"  std:    {mfiv_daily['mfiv2'].std():.6f}")
    print(f"  min:    {mfiv_daily['mfiv2'].min():.6f}")
    print(f"  max:    {mfiv_daily['mfiv2'].max():.6f}")

    # MFIV (변동성 단위, %) 확인
    valid = mfiv_daily["mfiv2"][mfiv_daily["mfiv2"] > 0]
    if len(valid) > 0:
        mfiv_pct = np.sqrt(valid) * 100
        print(f"\nMFIV (√MFIV² × 100, %) 통계:")
        print(f"  mean:   {mfiv_pct.mean():.2f}%")
        print(f"  median: {mfiv_pct.median():.2f}%")
        print(f"  min:    {mfiv_pct.min():.2f}%")
        print(f"  max:    {mfiv_pct.max():.2f}%")


if __name__ == "__main__":
    main()
