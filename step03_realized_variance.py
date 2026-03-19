"""
step03_realized_variance.py
───────────────────────────
5분 MFIV 시계열 → RV / BPV / TPQ 계산 + BNS / ABD 점프 감지 → CSV 저장

입력:  output/mfiv_5min.csv
출력:  output/mfiv_variance.csv

논문 핵심 수식:
  식(2.11)  RV  = Σ r²
  식(2.13)  BPV = μ₁⁻² × M/(M-2) × Σ|r_j||r_{j-2}|  (staggered k=1)
  식(2.15)  TPQ = μ_{4/3}⁻³ × M²/(M-4) × Σ|r_j|^(4/3)|r_{j-2}|^(4/3)|r_{j-4}|^(4/3)
  식(2.14)  BNS z-score
  식(2.17)  ABD z-score
"""

import numpy as np
import pandas as pd
import scipy.stats as stats
import scipy.special as special

from config import (
    OUTPUT_ROOT,
    M_AFTER, M_BEFORE, M_CHANGE_DATE,
    ALPHA_BNS, ALPHA_ABD,
)

INPUT_PATH  = OUTPUT_ROOT / "mfiv_5min.csv"
OUTPUT_PATH = OUTPUT_ROOT / "mfiv_variance.csv"

# ── 상수 ─────────────────────────────────────────────────────────────────────
MU1       = np.sqrt(2 / np.pi)                                  # E[|Z|]
MU4OVER3  = 2**(2/3) * special.gamma(7/6) / special.gamma(1/2) # E[|Z|^(4/3)]
THETA     = MU1**(-4) + 2 * MU1**(-2) - 5

M_CHANGE  = pd.Timestamp(M_CHANGE_DATE)


def get_M(obsdate: pd.Timestamp) -> int:
    """날짜에 따른 M 반환 (거래시간 변경 반영)."""
    return M_AFTER if obsdate >= M_CHANGE else M_BEFORE


# ── 핵심 계산 ─────────────────────────────────────────────────────────────────

def compute_rv_bpv_tpq(df_5min: pd.DataFrame) -> pd.DataFrame:
    """
    5분 MFIV 수익률 → RV, BPV, TPQ (일별).

    df_5min 컬럼: obsdate, obsdatetime, mfiv2
    returns: obsdate별 rv, bpv, tpq, M
    """
    df = df_5min.sort_values(["obsdate", "obsdatetime"]).copy()

    # 수익률: log 차분 (식 2.8 참조; MFIV를 stochastic vol로 모델링)
    df["ret"] = (
        df.groupby("obsdate")["mfiv2"]
        .transform(lambda x: np.log(x) - np.log(x.shift(1)))
    )
    df = df.dropna(subset=["ret"]).copy()

    # staggered 수익률 (k=1 → shift(2), shift(4) 사용)
    df["ret_lag2"] = df.groupby("obsdate")["ret"].transform(lambda x: x.shift(2)).fillna(0)
    df["ret_lag4"] = df.groupby("obsdate")["ret"].transform(lambda x: x.shift(4)).fillna(0)

    # 구간별 적분값
    df["rv_i"]  = df["ret"] ** 2
    df["bpv_i"] = np.abs(df["ret"]) * np.abs(df["ret_lag2"])
    df["tpq_i"] = (
        np.abs(df["ret"])**(4/3) *
        np.abs(df["ret_lag2"])**(4/3) *
        np.abs(df["ret_lag4"])**(4/3)
    )

    # 날짜별 M 할당
    date_M = (
        df[["obsdate"]].drop_duplicates()
        .assign(M=lambda x: x["obsdate"].apply(get_M))
    )
    df = df.merge(date_M, on="obsdate")

    # 일별 집계
    daily = df.groupby("obsdate").agg(
        M=("M", "last"),
        rv=("rv_i", "sum"),
        bpv_raw=("bpv_i", "sum"),
        tpq_raw=("tpq_i", "sum"),
    ).reset_index()

    # BPV 보정 (식 2.13: μ₁⁻² × M/(M-2))
    daily["bpv"] = MU1**(-2) * (daily["M"] / (daily["M"] - 2)) * daily["bpv_raw"]
    # TPQ 보정 (식 2.15: μ_{4/3}⁻³ × M²/(M-4))
    daily["tpq"] = MU4OVER3**(-3) * (daily["M"]**2 / (daily["M"] - 4)) * daily["tpq_raw"]

    return daily[["obsdate", "M", "rv", "bpv", "tpq"]]


def detect_jumps(daily: pd.DataFrame) -> pd.DataFrame:
    """
    BNS 검정 (식 2.14~2.16) + ABD 검정 (식 2.17~2.18) 적용.
    공통 점프(Common) = BNS ∩ ABD.
    """
    df = daily.copy()

    # BNS z-score (식 2.16)
    safe_bpv2 = df["bpv"].replace(0, np.nan)
    df["zscore_BNS"] = (
        np.sqrt(THETA * np.maximum(1, df["tpq"] / safe_bpv2**2) / df["M"])
        * stats.norm.ppf(1 - ALPHA_BNS)
    )
    df["jumpratio"]  = (df["rv"] - df["bpv"]) / df["rv"].replace(0, np.nan)
    df["jump_BNS"]   = (df["jumpratio"] > df["zscore_BNS"]).astype(int)

    # CV / JV (BNS)
    df["jv_BNS"] = df["jump_BNS"] * np.maximum(df["rv"] - df["bpv"], 0)
    df["cv_BNS"] = df["rv"] - df["jv_BNS"]

    # ABD: intradaily에서 계산해야 정확하지만
    # daily 수준에서는 "BNS가 있으면 ABD도 있다"는 보수적 교집합 사용
    # → 아래 함수에서 5min 데이터를 별도로 받아 처리
    return df


def detect_jumps_abd(df_5min: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """
    ABD 검정 (식 2.17~2.18): 구간별 수익률 이상치 감지.
    날짜별로 존재 여부(jump_ABD_exist)와 구간별 점프분산(jv_ABD) 집계.
    """
    df = df_5min.sort_values(["obsdate", "obsdatetime"]).copy()
    df["ret"] = (
        df.groupby("obsdate")["mfiv2"]
        .transform(lambda x: np.log(x) - np.log(x.shift(1)))
    )
    df = df.dropna(subset=["ret"]).copy()
    df["ret_lag2"] = df.groupby("obsdate")["ret"].transform(lambda x: x.shift(2)).fillna(0)

    # BPV 재계산 (구간별)
    df["bpv_i"] = MU1**(-2) * np.abs(df["ret"]) * np.abs(df["ret_lag2"])

    # 날짜별 M 및 bpv 합산
    date_M = (
        df[["obsdate"]].drop_duplicates()
        .assign(M=lambda x: x["obsdate"].apply(get_M))
    )
    df = df.merge(date_M, on="obsdate")
    df["bpv_daily"] = df.groupby("obsdate")["bpv_i"].transform("sum")
    df["bpv_daily"] = df["bpv_daily"] * MU1**(-2) * (df["M"] / (df["M"] - 2))

    # ABD 임계값 (식 2.18)
    beta_ABD = 1 - (1 - ALPHA_ABD) ** (1 / df["M"])
    df["zscore_ABD"] = np.sqrt(df["bpv_daily"] / df["M"]) * stats.norm.ppf(1 - beta_ABD / 2)
    df["jump_ABD"]   = (np.abs(df["ret"]) > df["zscore_ABD"]).astype(int)

    # 구간별 점프분산
    df["rv_i"]  = df["ret"]**2
    df["jv_ABD_i"] = df["jump_ABD"] * df["rv_i"]

    # 일별 집계
    abd_daily = df.groupby("obsdate").agg(
        jump_ABD_sum=("jump_ABD", "sum"),
        jv_ABD=("jv_ABD_i", "sum"),
        cv_ABD=("rv_i", lambda x: x[df.loc[x.index, "jump_ABD"] == 0].sum()),
        zscore_ABD=("zscore_ABD", "last"),
    ).reset_index()
    abd_daily["jump_ABD_exist"] = (abd_daily["jump_ABD_sum"] > 0).astype(int)

    # 기존 daily와 합치기
    daily = daily.merge(abd_daily[[
        "obsdate", "jump_ABD_exist", "jump_ABD_sum",
        "jv_ABD", "cv_ABD", "zscore_ABD"
    ]], on="obsdate", how="left")

    # 공통 점프 (BNS ∩ ABD, 논문 기준)
    daily["jump_common"] = (
        (daily["jump_BNS"] == 1) & (daily["jump_ABD_exist"] == 1)
    ).astype(int)

    return daily


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main():
    print("=== RV / BPV / TPQ 계산 + 점프 감지 ===")

    df_5min = pd.read_csv(INPUT_PATH, parse_dates=["obsdate", "obsdatetime"])
    print(f"입력: {len(df_5min):,}행, {df_5min['obsdate'].min()} ~ {df_5min['obsdate'].max()}")

    # RV / BPV / TPQ
    daily = compute_rv_bpv_tpq(df_5min)
    print(f"일별 집계: {len(daily):,}일")

    # BNS 점프
    daily = detect_jumps(daily)
    print(f"BNS 점프 일수: {daily['jump_BNS'].sum()}")

    # ABD 점프 (5분 데이터 재활용)
    daily = detect_jumps_abd(df_5min, daily)
    print(f"ABD 점프 일수: {daily['jump_ABD_exist'].sum()}")
    print(f"공통 점프 일수: {daily['jump_common'].sum()}")

    # 저장
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUTPUT_PATH, index=False)
    print(f"\n저장 완료 → {OUTPUT_PATH}")
    print(daily[[
        "obsdate", "rv", "cv_BNS", "jv_BNS",
        "jump_ABD_exist", "jump_common"
    ]].describe())


if __name__ == "__main__":
    main()
