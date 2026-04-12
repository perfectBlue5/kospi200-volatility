"""
step03_realized_variance.py
───────────────────────────
5분 시계열 → RV / BPV / TPQ 계산 + BNS / ABD 점프 감지 → parquet 저장

입력:
  output/mfiv_5min.parquet     → output/mfiv_variance.parquet
  output/futures_5min.parquet  → output/futures_variance.parquet

처리 흐름:
  1. 5분 시계열 로드 → 일별 수익률 계산
     - MFIV:   level difference (§4: "interval differences of mid levels")
               단, 정확히 5분 전 체결이 있는 구간만 사용.
               step02에서 ffill 제거로 체결 없는 구간이 빠지므로
               단순 shift(1) 사용 시 10분/15분 간격 차이가 섞임.
               prev_time = obsdatetime - 5min 기준으로 merge하여
               정확히 5분 간격인 구간만 return 계산.
     - 선물:   log-return (표준 수익률, shift(1) — 선물은 ffill 유지)
  2. staggered BPV / TPQ 계산 (k=1, 식 2.19~2.20)
     - lag가 유효한 구간만 합산 (첫 2/4개 구간 자동 제외)
     - 일별 실제 구간 수 M을 데이터에서 직접 계산 (단축거래일 자동 반영)
  3. BNS test: 일별 점프 존재 여부 (식 2.16, α=0.001)
  4. ABD test: 구간별 점프 여부 → 일별 집계 (식 2.18, α=0.0001)
  5. 공통 점프: BNS ∩ ABD (보수적 접근)
"""

import numpy as np
import pandas as pd
import scipy.stats as stats
import scipy.special as special

from config import (
    MFIV_5MIN_PATH, FUTURES_5MIN_PATH,
    MFIV_VARIANCE_PATH, FUTURES_VARIANCE_PATH,
    ALPHA_BNS, ALPHA_ABD,
)

# ── 상수 ─────────────────────────────────────────────────────────────────────
MU1      = np.sqrt(2 / np.pi)
MU4OVER3 = 2 ** (2 / 3) * special.gamma(7 / 6) / special.gamma(1 / 2)
THETA    = MU1 ** (-4) + 2 * MU1 ** (-2) - 5


# ── 수익률 계산 ───────────────────────────────────────────────────────────────

def compute_returns_mfiv(df_5min: pd.DataFrame) -> pd.DataFrame:
    """
    MFIV 5분 level difference 계산.
    r_{t,j} = MFIV²_{t,j} - MFIV²_{t,j-5min}

    step02에서 ffill을 제거했으므로 체결 없는 5분 구간이 빠져있음.
    단순 shift(1)을 쓰면 10분/15분 간격 차이가 5분 차이처럼 계산되는 문제 발생.
    → prev_time = obsdatetime - 5min 기준으로 merge하여
      정확히 5분 전 체결이 있는 구간만 return 계산.
    """
    df = df_5min.sort_values(["obsdate", "obsdatetime"]).copy()

    # 현재 시각에서 정확히 5분 전 시각 계산
    df["prev_time"] = df["obsdatetime"] - pd.Timedelta("5min")

    # (obsdate, obsdatetime) → price lookup 테이블
    price_lookup = df.set_index(["obsdate", "obsdatetime"])["price"]

    # prev_time 기준으로 이전 가격 조회
    # (obsdate, prev_time) 쌍이 price_lookup에 없으면 NaN
    prev_idx = list(zip(df["obsdate"], df["prev_time"]))
    df["prev_price"] = [price_lookup.get(idx, np.nan) for idx in prev_idx]

    df["ret"] = df["price"] - df["prev_price"]

    # 정확히 5분 전 체결이 없는 구간은 NaN → 제거
    df = df.dropna(subset=["ret"]).reset_index(drop=True)

    return df[["obsdate", "obsdatetime", "price", "ret"]]


def compute_returns_futures(df_5min: pd.DataFrame) -> pd.DataFrame:
    """
    선물 5분 log-return 계산.
    r_{t,j} = log(P_{t,j}) - log(P_{t,j-1})

    선물은 ffill 유지이므로 shift(1) 사용 가능.
    첫 구간(shift 결과 NaN)은 dropna로 제거.
    """
    df = df_5min.sort_values(["obsdate", "obsdatetime"]).copy()
    df["ret"] = (
        df.groupby("obsdate")["price"]
        .transform(lambda x: np.log(x.replace(0, np.nan))
                              - np.log(x.shift(1).replace(0, np.nan)))
    )
    return df.dropna(subset=["ret"]).reset_index(drop=True)


# ── staggered lag 계산 (공통) ─────────────────────────────────────────────────

def _add_staggered_lags(df: pd.DataFrame) -> pd.DataFrame:
    """
    staggered returns k=1:
      ret_lag2: r_{t,j-2}  (BPV, TPQ 공통)
      ret_lag4: r_{t,j-4}  (TPQ 전용)

    groupby("obsdate") 안에서 shift → 날짜 경계를 넘지 않음.
    lag가 없는 행(NaN)은 그대로 유지 — 이후 dropna로 각 지표별 유효 구간만 집계.

    주의: MFIV의 경우 compute_returns_mfiv에서 이미 불연속 구간을 제거했으므로
    여기서의 shift(2), shift(4)는 연속된 유효 return 시계열 내에서만 동작함.
    """
    df = df.copy()
    df["ret_lag2"] = df.groupby("obsdate")["ret"].transform(lambda x: x.shift(2))
    df["ret_lag4"] = df.groupby("obsdate")["ret"].transform(lambda x: x.shift(4))
    return df


# ── RV / BPV / TPQ 계산 ──────────────────────────────────────────────────────

def compute_rv_bpv_tpq(df: pd.DataFrame) -> pd.DataFrame:
    """
    일별 RV, BPV, TPQ 계산 (staggered k=1, 식 2.11~2.15, 2.19~2.20).

    - RV:  전체 구간 합산 (식 2.11)
    - BPV: lag2 유효 구간만 합산, 스케일 μ₁⁻² × M/(M-2) (식 2.19)
    - TPQ: lag2, lag4 유효 구간만 합산, 스케일 μ₄/₃⁻³ × M²/(M-4) (식 2.20)

    M: 날짜별 실제 수익률 구간 수 (단축거래일 자동 반영)
    """
    df = _add_staggered_lags(df)

    df["rv_i"] = df["ret"] ** 2

    df_bpv = df.dropna(subset=["ret_lag2"]).copy()
    df_bpv["bpv_i"] = np.abs(df_bpv["ret"]) * np.abs(df_bpv["ret_lag2"])

    df_tpq = df.dropna(subset=["ret_lag2", "ret_lag4"]).copy()
    df_tpq["tpq_i"] = (
        np.abs(df_tpq["ret"]) ** (4 / 3) *
        np.abs(df_tpq["ret_lag2"]) ** (4 / 3) *
        np.abs(df_tpq["ret_lag4"]) ** (4 / 3)
    )

    daily_rv = (
        df.groupby("obsdate")
        .agg(M=("rv_i", "count"), rv=("rv_i", "sum"))
        .reset_index()
    )
    daily_bpv = (
        df_bpv.groupby("obsdate")["bpv_i"].sum()
        .reset_index().rename(columns={"bpv_i": "bpv_raw"})
    )
    daily_tpq = (
        df_tpq.groupby("obsdate")["tpq_i"].sum()
        .reset_index().rename(columns={"tpq_i": "tpq_raw"})
    )

    daily = (
        daily_rv
        .merge(daily_bpv, on="obsdate", how="left")
        .merge(daily_tpq, on="obsdate", how="left")
        .fillna({"bpv_raw": 0.0, "tpq_raw": 0.0})
    )

    daily["bpv"] = MU1 ** (-2) * (daily["M"] / (daily["M"] - 2)) * daily["bpv_raw"]
    daily["tpq"] = MU4OVER3 ** (-3) * (daily["M"] ** 2 / (daily["M"] - 4)) * daily["tpq_raw"]

    return daily[["obsdate", "M", "rv", "bpv", "tpq"]]


# ── BNS 점프 감지 ─────────────────────────────────────────────────────────────

def detect_jumps_bns(daily: pd.DataFrame) -> pd.DataFrame:
    """
    BNS test (식 2.16, Barndorff-Nielsen & Shephard 2006).
    """
    df = daily.copy()

    safe_bpv2 = df["bpv"].replace(0, np.nan)
    threshold = (
        np.sqrt(THETA * np.maximum(1.0, df["tpq"] / safe_bpv2 ** 2) / df["M"])
        * stats.norm.ppf(1 - ALPHA_BNS)
    )
    jump_ratio     = (df["rv"] - df["bpv"]) / df["rv"].replace(0, np.nan)
    df["jump_BNS"] = (jump_ratio > threshold).astype(int)
    df["jv_BNS"]   = df["jump_BNS"] * np.maximum(df["rv"] - df["bpv"], 0.0)
    df["cv_BNS"]   = df["rv"] - df["jv_BNS"]

    return df


# ── ABD 점프 감지 ─────────────────────────────────────────────────────────────

def detect_jumps_abd(df_ret: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """
    ABD test (식 2.18, Andersen, Bollerslev & Dobrev 2007).
    """
    df = _add_staggered_lags(df_ret)
    df["rv_i"] = df["ret"] ** 2

    df_bpv = df.dropna(subset=["ret_lag2"]).copy()
    df_bpv["bpv_i_raw"] = np.abs(df_bpv["ret"]) * np.abs(df_bpv["ret_lag2"])
    bpv_sum = (
        df_bpv.groupby("obsdate")["bpv_i_raw"].sum()
        .reset_index()
    )
    bpv_sum.columns = ["obsdate", "bpv_raw_sum"]

    M_daily = (
        df.groupby("obsdate")["ret"].count()
        .reset_index()
    )
    M_daily.columns = ["obsdate", "M"]

    df = df.merge(M_daily, on="obsdate", how="left")
    df = df.merge(bpv_sum, on="obsdate", how="left")

    df["bpv_raw_sum"] = df["bpv_raw_sum"].fillna(0.0)
    df["bpv_daily"]   = MU1 ** (-2) * (df["M"] / (df["M"] - 2)) * df["bpv_raw_sum"]

    beta_ABD         = 1 - (1 - ALPHA_ABD) ** (1.0 / df["M"])
    df["zscore_ABD"] = (
        np.sqrt(df["bpv_daily"] / df["M"])
        * stats.norm.ppf(1 - beta_ABD / 2)
    )
    df["jump_ABD"] = (np.abs(df["ret"]) > df["zscore_ABD"]).astype(int)
    df["jv_ABD_i"] = df["jump_ABD"] * df["rv_i"]
    df["cv_ABD_i"] = (1 - df["jump_ABD"]) * df["rv_i"]

    abd_daily = (
        df.groupby("obsdate")
        .agg(
            jump_ABD_sum=("jump_ABD",   "sum"),
            jv_ABD      =("jv_ABD_i",   "sum"),
            cv_ABD      =("cv_ABD_i",   "sum"),
            zscore_ABD  =("zscore_ABD", "last"),
        )
        .reset_index()
    )
    abd_daily["jump_ABD_exist"] = (abd_daily["jump_ABD_sum"] > 0).astype(int)

    daily = daily.merge(
        abd_daily[["obsdate", "jump_ABD_exist", "jump_ABD_sum",
                   "jv_ABD", "cv_ABD", "zscore_ABD"]],
        on="obsdate", how="left"
    )

    daily["jump_common"] = (
        (daily["jump_BNS"] == 1) & (daily["jump_ABD_exist"] == 1)
    ).astype(int)

    return daily


# ── 전체 파이프라인 ───────────────────────────────────────────────────────────

def process_mfiv(input_path, output_path):
    """MFIV 5분 데이터 → RV/BPV/TPQ + 점프 감지."""
    print("\n=== MFIV RV / BPV / TPQ 계산 + 점프 감지 ===")

    df_5min = pd.read_parquet(input_path)
    df_5min = df_5min.rename(columns={"mfiv2": "price"})

    print(f"입력: {len(df_5min):,}행  "
          f"{df_5min['obsdate'].min().date()} ~ {df_5min['obsdate'].max().date()}")

    df_ret = compute_returns_mfiv(df_5min)

    # 불규칙 간격 제거 후 실제 사용된 구간 수 확인
    total_before = len(df_5min)
    total_after  = len(df_ret)
    print(f"5분 간격 필터링: {total_before:,} → {total_after:,}행 "
          f"({total_before - total_after:,}개 불규칙 구간 제거)")

    daily  = compute_rv_bpv_tpq(df_ret)
    print(f"일별 집계: {len(daily):,}일  |  평균 M: {daily['M'].mean():.1f}")

    daily = detect_jumps_bns(daily)
    print(f"BNS 점프 일수: {daily['jump_BNS'].sum()}")

    daily = detect_jumps_abd(df_ret, daily)
    print(f"ABD 점프 일수: {daily['jump_ABD_exist'].sum()}")
    print(f"공통 점프 일수: {daily['jump_common'].sum()}")

    daily.to_parquet(output_path, index=False)
    print(f"저장 완료 → {output_path}")
    return daily


def process_futures(input_path, output_path):
    """선물 5분 데이터 → RV/BPV/TPQ + 점프 감지."""
    print("\n=== 선물 RV / BPV / TPQ 계산 + 점프 감지 ===")

    df_5min = pd.read_parquet(input_path)

    print(f"입력: {len(df_5min):,}행  "
          f"{df_5min['obsdate'].min().date()} ~ {df_5min['obsdate'].max().date()}")

    df_ret = compute_returns_futures(df_5min)
    daily  = compute_rv_bpv_tpq(df_ret)
    print(f"일별 집계: {len(daily):,}일  |  평균 M: {daily['M'].mean():.1f}")

    daily = detect_jumps_bns(daily)
    print(f"BNS 점프 일수: {daily['jump_BNS'].sum()}")

    daily = detect_jumps_abd(df_ret, daily)
    print(f"ABD 점프 일수: {daily['jump_ABD_exist'].sum()}")
    print(f"공통 점프 일수: {daily['jump_common'].sum()}")

    daily.to_parquet(output_path, index=False)
    print(f"저장 완료 → {output_path}")
    return daily


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main():
    process_mfiv(MFIV_5MIN_PATH, MFIV_VARIANCE_PATH)

    if FUTURES_5MIN_PATH.exists():
        process_futures(FUTURES_5MIN_PATH, FUTURES_VARIANCE_PATH)
    else:
        print(f"\n[SKIP] {FUTURES_5MIN_PATH.name} 없음")


if __name__ == "__main__":
    main()