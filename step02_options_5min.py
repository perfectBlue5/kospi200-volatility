"""
step02_options_5min.py
──────────────────────
옵션 체결 틱 데이터(.dat) → 5분 mid-price 집계 → MFIV 계산 → CSV 저장

출력:
  output/options_5min.csv   (5분 집계 mid-price)
  output/mfiv_5min.csv      (5분 MFIV²)
  output/mfiv_daily.csv     (일별 MFIV² 마지막값, 논문 Table 4.1용)
"""

import gc
from pathlib import Path
from time import time as timer

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import (
    OPTIONS_DIR, CD91_PATH, OUTPUT_ROOT,
    YEARS, QUARTERS, SKIP_QUARTERS_2014,
    DAT_COLUMNS, TRADING_START, TRADING_END, RESAMPLE_FREQ,
    SKIP_DTE, YEAR_MAP, MONTH_MAP,
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
OPTIONS_5MIN_PATH = OUTPUT_ROOT / "options_5min.csv"
MFIV_5MIN_PATH    = OUTPUT_ROOT / "mfiv_5min.csv"
MFIV_DAILY_PATH   = OUTPUT_ROOT / "mfiv_daily.csv"


# ── ISIN 파싱 ─────────────────────────────────────────────────────────────────

def parse_strike(secid: str) -> float | None:
    """
    ISIN에서 행사가 추출.
    마지막 3자리: 끝이 0/5 → 그대로, 2/7 → +0.5, 나머지 → NaN
    """
    last3 = secid[-3:]
    try:
        base = float(last3)
    except ValueError:
        return np.nan
    last_digit = last3[-1]
    if last_digit in ("0", "5"):
        return base
    elif last_digit in ("2", "7"):
        return base + 0.5
    return np.nan


def parse_options_isin(df: pd.DataFrame) -> pd.DataFrame:
    """
    ISIN_CODE → secid, expyear, expmonth, cpflag, strike 컬럼 추가.
    KOSPI200 옵션만 (secid 시작: '2' 콜, '3' 풋; 중간 01 = KOSPI200).
    """
    df = df.copy()
    df["ISIN_CODE"] = df["ISIN_CODE"].astype(str)
    df["secid"] = df["ISIN_CODE"].str[3:-1]   # KR4 제거, 체크코드 제거

    mask = (
        df["secid"].str[0].isin(["2", "3"]) &
        (df["secid"].str[1:3] == "01") &
        df["secid"].str[-3:].str.isdigit()
    )
    df = df[mask].copy()

    df["expyear"]  = df["secid"].str[3].map(YEAR_MAP)
    df["expmonth"] = df["secid"].str[4].map(MONTH_MAP)
    df["cpflag"]   = np.where(df["secid"].str[0] == "2", "C", "P")
    df["strike"]   = df["secid"].apply(parse_strike)
    df = df.dropna(subset=["expyear", "expmonth", "strike"])
    df[["expyear", "expmonth"]] = df[["expyear", "expmonth"]].astype(int)
    return df


# ── 틱 데이터 읽기 ────────────────────────────────────────────────────────────

def read_options_dat(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path, delimiter="|", header=None, engine="python",
        on_bad_lines="skip",
    )
    n_cols = min(len(DAT_COLUMNS), df.shape[1])
    df = df.iloc[:, :n_cols]
    df.columns = DAT_COLUMNS[:n_cols]

    # 날짜·시각
    df["TRD_DD"] = pd.to_datetime(df["TRD_DD"].astype(str), format="%Y%m%d",
                                  errors="coerce")
    df = df.dropna(subset=["TRD_DD"])

    df["TRD_TM"] = df["TRD_TM"].astype(str).str.zfill(9)
    df = df[df["TRD_TM"].str.len() == 9]
    df["TRD_TM"] = pd.to_timedelta(
        df["TRD_TM"].str[0:2] + "h" + df["TRD_TM"].str[2:4] + "m" +
        df["TRD_TM"].str[4:6] + "s" + df["TRD_TM"].str[6:9] + "ms",
        errors="coerce",
    )
    df = df.dropna(subset=["TRD_TM"])

    df["obsdate"]     = df["TRD_DD"]
    df["obsdatetime"] = df["TRD_DD"] + df["TRD_TM"]

    # 정규 거래시간
    session_start = pd.to_timedelta(TRADING_START)
    session_end   = pd.to_timedelta(TRADING_END)
    df = df[(df["TRD_TM"] >= session_start) & (df["TRD_TM"] <= session_end)]

    # bid/ask 구분 (1=매도호가→ask, 2=매수호가→bid)
    df["LST_ASKBID_TP_CD"] = pd.to_numeric(df["LST_ASKBID_TP_CD"],
                                            errors="coerce")
    df = df[df["LST_ASKBID_TP_CD"].isin([1, 2])]
    df["baflag"] = df["LST_ASKBID_TP_CD"].map({1: "A", 2: "B"})

    df["TRD_PRC"] = pd.to_numeric(df["TRD_PRC"], errors="coerce")
    df["TRDVOL"]  = pd.to_numeric(df["TRDVOL"],  errors="coerce")
    df = df.dropna(subset=["TRD_PRC", "TRDVOL"])

    df = df.rename(columns={"TRD_PRC": "price", "TRDVOL": "volume"})
    df = parse_options_isin(df)

    return df[[
        "obsdate", "obsdatetime", "secid", "expyear", "expmonth",
        "cpflag", "strike", "baflag", "price", "volume",
    ]]


# ── 5분 집계 → mid-price ──────────────────────────────────────────────────────

def resample_options_5min(df: pd.DataFrame) -> pd.DataFrame:
    """
    각 (obsdate, secid, baflag) 조합을 5분 resample → 마지막 가격.
    bid/ask mid = (ask_price + bid_price) / 2.
    """
    group_keys = ["obsdate", "secid", "expyear", "expmonth",
                  "cpflag", "strike", "baflag"]
    df = df.set_index("obsdatetime")

    df_5min = (
        df.groupby(group_keys, observed=True)
        .resample(RESAMPLE_FREQ)
        .agg(price=("price", "last"), volume=("volume", "sum"))
        .dropna(subset=["price"])
        .reset_index()
    )

    # bid/ask pivot → mid-price
    df_pivot = df_5min.pivot_table(
        index=["obsdate", "obsdatetime", "secid", "expyear",
               "expmonth", "cpflag", "strike"],
        columns="baflag",
        values="price",
    ).reset_index()
    df_pivot.columns.name = None

    # mid-price: 둘 다 있으면 평균, 하나만 있으면 그 값
    if "A" in df_pivot.columns and "B" in df_pivot.columns:
        df_pivot["mid"] = df_pivot[["A", "B"]].mean(axis=1)
    elif "A" in df_pivot.columns:
        df_pivot["mid"] = df_pivot["A"]
    else:
        df_pivot["mid"] = df_pivot["B"]

    df_pivot = df_pivot.dropna(subset=["mid"])
    df_pivot = df_pivot.rename(columns={"mid": "price"})

    # 만기일 계산 (매월 두 번째 목요일)
    df_pivot["expdate"] = df_pivot.apply(
        lambda r: _second_thursday(r["expyear"], r["expmonth"]), axis=1
    )
    df_pivot["DTE"] = (df_pivot["expdate"] - df_pivot["obsdate"]).dt.days

    return df_pivot.sort_values(["obsdate", "obsdatetime", "secid"]).reset_index(drop=True)


def _second_thursday(year: int, month: int) -> pd.Timestamp:
    """해당 년월의 두 번째 목요일 반환."""
    first = pd.Timestamp(year, month, 1)
    # 목요일 = weekday 3
    offset = (3 - first.weekday()) % 7
    first_thu = first + pd.Timedelta(days=offset)
    return first_thu + pd.Timedelta(weeks=1)


# ── MFIV 계산 (VIX/VKOSPI 방식) ─────────────────────────────────────────────

def calc_mfiv_at(df_slice: pd.DataFrame, r: float, tau: float) -> float:
    """
    단일 obsdatetime의 옵션 데이터로 MFIV² 계산 (식 2.1).

    df_slice: 해당 시각의 옵션 데이터 (cpflag, strike, price 컬럼 필요)
    r   : 연환산 무위험이자율
    tau : 잔존만기 (연환산; DTE / 365)
    """
    if df_slice.empty or tau <= 0:
        return np.nan

    # Forward price 근사: ATM 콜-풋 패리티에서 추정
    # F = 가장 근접한 행사가 × e^(rτ) (VKOSPI 방식으로 단순화)
    calls = df_slice[df_slice["cpflag"] == "C"].set_index("strike")["price"]
    puts  = df_slice[df_slice["cpflag"] == "P"].set_index("strike")["price"]

    # K0: F보다 작은 최근접 거래 행사가
    common_strikes = calls.index.intersection(puts.index)
    if common_strikes.empty:
        return np.nan

    # ATM 추정: |C-P| 최소 행사가
    diff = (calls.loc[common_strikes] - puts.loc[common_strikes]).abs()
    atm_K = diff.idxmin()
    F = atm_K + np.exp(r * tau) * (calls[atm_K] - puts[atm_K])
    K0 = common_strikes[common_strikes <= F].max() if any(common_strikes <= F) else common_strikes.min()

    # MFIV² = (2/τ) × e^(rτ) × Σ(ΔK/K²) × price − (1/τ)(F/K0 − 1)²
    all_strikes = df_slice["strike"].sort_values().unique()
    delta_K = pd.Series(index=all_strikes, dtype=float)
    for i, k in enumerate(all_strikes):
        if i == 0:
            delta_K[k] = all_strikes[1] - all_strikes[0]
        elif i == len(all_strikes) - 1:
            delta_K[k] = all_strikes[-1] - all_strikes[-2]
        else:
            delta_K[k] = (all_strikes[i + 1] - all_strikes[i - 1]) / 2

    total = 0.0
    for _, row in df_slice.iterrows():
        k = row["strike"]
        if k < K0:
            opt_price = puts.get(k, np.nan)
        elif k > K0:
            opt_price = calls.get(k, np.nan)
        else:
            opt_price = 0.5 * (calls.get(k, np.nan) + puts.get(k, np.nan))
        if np.isnan(opt_price):
            continue
        total += (delta_K[k] / k**2) * np.exp(r * tau) * opt_price

    mfiv2 = (2 / tau) * total - (1 / tau) * (F / K0 - 1)**2
    return max(mfiv2, 0.0)   # 음수 방지


def calc_mfiv_daily(df_options: pd.DataFrame, df_cd91: pd.DataFrame) -> pd.DataFrame:
    """
    df_options: options_5min.csv (obsdate, obsdatetime, expdate, DTE, cpflag, strike, price)
    df_cd91   : CD91 일별 금리 (obsdate, rate_annual)
    → mfiv_5min, mfiv_daily 반환
    """
    df_options = df_options[df_options["DTE"] > SKIP_DTE].copy()

    # 날짜별 가장 가까운 만기(최근월물)만 사용
    nearest_exp = (
        df_options.groupby("obsdate")["DTE"]
        .min()
        .reset_index()
        .rename(columns={"DTE": "min_DTE"})
    )
    df_options = df_options.merge(nearest_exp, on="obsdate")
    df_options = df_options[df_options["DTE"] == df_options["min_DTE"]].drop(columns="min_DTE")

    # 무위험이자율 merge
    df_options = df_options.merge(df_cd91, on="obsdate", how="left")
    df_options["rate_annual"] = df_options["rate_annual"].ffill()
    df_options["r"]   = df_options["rate_annual"] / 100
    df_options["tau"] = df_options["DTE"] / 365

    # obsdatetime 단위 MFIV² 계산
    results = []
    for (obsdate, obsdatetime), group in tqdm(
        df_options.groupby(["obsdate", "obsdatetime"]),
        desc="MFIV 계산"
    ):
        r   = group["r"].iloc[0]
        tau = group["tau"].iloc[0]
        mfiv2 = calc_mfiv_at(group, r, tau)
        results.append({
            "obsdate": obsdate,
            "obsdatetime": obsdatetime,
            "mfiv2": mfiv2,
            "DTE": group["DTE"].iloc[0],
        })

    df_mfiv_5min = pd.DataFrame(results).dropna(subset=["mfiv2"])
    df_mfiv_5min["mfiv"] = np.sqrt(df_mfiv_5min["mfiv2"].clip(lower=0)) * 100  # %

    # 일별 마지막값
    df_mfiv_daily = (
        df_mfiv_5min.groupby("obsdate")
        .agg(mfiv2=("mfiv2", "last"), mfiv=("mfiv", "last"), DTE=("DTE", "last"))
        .reset_index()
    )

    return df_mfiv_5min, df_mfiv_daily


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main():
    # Step 1: 틱 → 5분 집계
    print("=== Step 1: 옵션 틱 → 5분 집계 ===")
    chunks = []
    t0 = timer()

    for year in YEARS:
        for quarter in QUARTERS:
            if year == 2014 and quarter in SKIP_QUARTERS_2014:
                continue

            dat_path = OPTIONS_DIR / f"DOKNXTRDSHRTH_{year}_{quarter}.dat"
            if not dat_path.exists():
                tqdm.write(f"[SKIP] {dat_path.name}")
                continue

            try:
                df_raw  = read_options_dat(dat_path)
                df_5min = resample_options_5min(df_raw)
                chunks.append(df_5min)
                del df_raw, df_5min
                gc.collect()
                tqdm.write(f"[OK] {year} {quarter}  ({timer()-t0:.1f}s)")
            except Exception as e:
                tqdm.write(f"[ERROR] {year} {quarter}: {e}")

    if not chunks:
        print("처리된 파일 없음")
        return

    df_options = pd.concat(chunks, ignore_index=True)
    df_options.to_csv(OPTIONS_5MIN_PATH, index=False)
    print(f"options_5min 저장 완료 → {OPTIONS_5MIN_PATH}  ({len(df_options):,}행)")
    del chunks
    gc.collect()

    # Step 2: MFIV 계산
    print("\n=== Step 2: MFIV 계산 ===")
    if CD91_PATH.exists():
        df_cd91 = pd.read_csv(CD91_PATH, parse_dates=["obsdate"])
    else:
        print(f"[WARNING] CD91.csv 없음 → 금리 0% 가정")
        df_cd91 = pd.DataFrame({
            "obsdate": df_options["obsdate"].unique(),
            "rate_annual": 0.0,
        })

    df_mfiv_5min, df_mfiv_daily = calc_mfiv_daily(df_options, df_cd91)

    df_mfiv_5min.to_csv(MFIV_5MIN_PATH,  index=False)
    df_mfiv_daily.to_csv(MFIV_DAILY_PATH, index=False)
    print(f"mfiv_5min  저장 → {MFIV_5MIN_PATH}")
    print(f"mfiv_daily 저장 → {MFIV_DAILY_PATH}")
    print(f"날짜 범위: {df_mfiv_daily['obsdate'].min()} ~ {df_mfiv_daily['obsdate'].max()}")


if __name__ == "__main__":
    main()
