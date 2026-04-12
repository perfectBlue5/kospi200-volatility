"""
step04_hawkes.py
────────────────
점프 날짜 → Hawkes 모형 MLE 추정 → 일별 점프강도 λ_t 계산 → parquet 저장

Hawkes 지수 커널 과정 (식 2.21~2.23):
  λ_t = μ + Σ_{t_q<t} α·e^{-β(t-t_q)}
  log L (Ogata 1981): 식 2.22
  R(q) 재귀: 식 2.23

입력:  output/mfiv_variance.parquet
       output/futures_variance.parquet
출력:  output/hawkes_lambda.parquet

처리 흐름:
  1. MFIV 점프 날짜 (BNS / ABD / Common) → Hawkes MLE 추정 → λ_MFIV 시계열
  2. 선물 수익률 점프 날짜 (BNS / ABD / Common) → Hawkes MLE 추정 → λ_Return 시계열
  3. 전체 영업일 격자에 합쳐서 저장
"""

import warnings
from typing import Optional

import numpy as np
import pandas as pd
import scipy.optimize as opt
import scipy.stats as stats

from config import (
    MFIV_VARIANCE_PATH, FUTURES_VARIANCE_PATH,
    HAWKES_LAMBDA_PATH,
    START_DATE, END_DATE,
    HAWKES_INIT,
)


# ── 유틸 ──────────────────────────────────────────────────────────────────────

def _to_days(dates, start_date: pd.Timestamp) -> np.ndarray:
    """날짜 배열 → start_date 기준 경과 일수 (float)."""
    return (pd.DatetimeIndex(dates) - start_date).total_seconds() / 86400


def _t_N(end_date: pd.Timestamp, start_date: pd.Timestamp) -> float:
    """관측 종료 시점을 start_date 기준 일수로 변환."""
    return (end_date - start_date).total_seconds() / 86400


# ── Hawkes log-likelihood ─────────────────────────────────────────────────────

def _compute_R(t_q_days: np.ndarray, beta: float) -> np.ndarray:
    """
    R(q) 재귀 계산 (식 2.23).

      R(0) = 0
      R(q) = exp(-β·(t_q - t_{q-1})) · (1 + R(q-1))

    t_q_days[q] - t_q_days[q-1]: q번째와 q-1번째 이벤트 사이의 실제 간격.
    np.diff를 쓰지 않고 직접 인덱싱하여 off-by-one 오류를 원천 방지.
    """
    Q = len(t_q_days)
    R = np.empty(Q)
    R[0] = 0.0
    for q in range(1, Q):
        dt   = t_q_days[q] - t_q_days[q - 1]
        R[q] = np.exp(-beta * dt) * (1.0 + R[q - 1])
    return R


def hawkes_neg_loglik(params: np.ndarray,
                      t_q_days: np.ndarray,
                      t_N: float) -> float:
    """
    Hawkes 음의 log-likelihood (식 2.22, Ogata 1981).

    log L = -μ·t_N
            - (α/β)·Σ_q [1 - exp(-β·(t_N - t_q))]
            + Σ_q log(μ + α·R(q))

    log-space 파라미터: params = [log_μ, log_α, log_β]
    → exp 취하면 항상 양수 보장.

    수치 안정성:
      - intensity = μ + α·R(q) ≤ 0이면 log 불가
        → 조기에 1e10 반환하여 최적화기가 해당 방향을 피하게 함
    """
    log_mu, log_alpha, log_beta = params
    mu    = np.exp(log_mu)
    alpha = np.exp(log_alpha)
    beta  = np.exp(log_beta)

    Q = len(t_q_days)
    if Q == 0:
        return 1e10

    R         = _compute_R(t_q_days, beta)
    intensity = mu + alpha * R

    if np.any(intensity <= 0):
        return 1e10

    term1  = -mu * t_N
    term2  = -(alpha / beta) * np.sum(1.0 - np.exp(-beta * (t_N - t_q_days)))
    term3  = np.sum(np.log(intensity))
    loglik = term1 + term2 + term3

    if not np.isfinite(loglik):
        return 1e10

    return -loglik


def fit_hawkes(jump_dates,
               start_date: pd.Timestamp,
               end_date: pd.Timestamp) -> Optional[dict]:
    """
    Hawkes MLE 추정 (log-space L-BFGS-B).

    jump_dates가 비어있으면 추정 불가 → None 반환.
    반환: μ, α, β, 표준오차(delta method), p-value, log-likelihood
    """
    if len(jump_dates) == 0:
        warnings.warn("점프 날짜 없음 → Hawkes 추정 불가")
        return None

    t_q_days = _to_days(jump_dates, start_date)
    t_N      = _t_N(end_date, start_date)

    init   = [np.log(HAWKES_INIT["mu"]),
              np.log(HAWKES_INIT["alpha"]),
              np.log(HAWKES_INIT["beta"])]
    bounds = [(-10, 5), (-10, 5), (-10, 5)]

    result = opt.minimize(
        hawkes_neg_loglik,
        x0     = init,
        args   = (t_q_days, t_N),
        method = "L-BFGS-B",
        bounds = bounds,
        options= {"maxiter": 5000, "ftol": 1e-12, "gtol": 1e-8},
    )

    if not result.success:
        warnings.warn(f"Hawkes 수렴 실패: {result.message}")

    mu     = np.exp(result.x[0])
    alpha  = np.exp(result.x[1])
    beta   = np.exp(result.x[2])
    loglik = -result.fun

    # 표준오차: 수치 Hessian → 역행렬 → delta method
    # delta method: se(exp(θ)) = exp(θ) · se(θ)
    try:
        hess = opt.approx_fprime(
            result.x,
            lambda p: opt.approx_fprime(
                p,
                lambda q: hawkes_neg_loglik(q, t_q_days, t_N),
                1e-5,
            ),
            1e-5,
        )
        cov_log  = np.linalg.pinv(hess)
        diag_var = np.diag(cov_log)
        # 대각 원소 음수 → 수치적으로 신뢰 불가 → NaN
        se_log   = np.where(diag_var >= 0, np.sqrt(diag_var), np.nan)
        mu_se    = mu    * se_log[0]
        alpha_se = alpha * se_log[1]
        beta_se  = beta  * se_log[2]
    except Exception:
        mu_se = alpha_se = beta_se = np.nan

    def pval(est, se):
        if np.isnan(se) or se == 0:
            return np.nan
        return 2 * (1 - stats.norm.cdf(abs(est / se)))

    return {
        "mu": mu, "alpha": alpha, "beta": beta,
        "mu_se": mu_se, "alpha_se": alpha_se, "beta_se": beta_se,
        "mu_pval":    pval(mu,    mu_se),
        "alpha_pval": pval(alpha, alpha_se),
        "beta_pval":  pval(beta,  beta_se),
        "loglik":     loglik,
    }


# ── 일별 λ_t 계산 ─────────────────────────────────────────────────────────────

def compute_lambda_series(params: dict,
                          jump_dates,
                          date_range: pd.DatetimeIndex,
                          start_date: pd.Timestamp) -> pd.Series:
    """
    λ_t = μ + Σ_{t_q < t} α·e^{-β(t-t_q)}  (식 2.21)

    브로드캐스팅으로 벡터화:
      diff[i, q] = t[i] - t_q[q]
      t_q < t 조건 (diff > 0) 인 항만 합산.

    점프가 없으면 fit_hawkes가 None을 반환하므로 이 함수는
    항상 유효한 params와 함께 호출됨.
    """
    mu, alpha, beta = params["mu"], params["alpha"], params["beta"]

    t_q = np.array(_to_days(jump_dates, start_date))  # (Q,)
    t   = np.array(_to_days(date_range, start_date))  # (N,)

    if len(t_q) == 0:
        return pd.Series(np.full(len(t), mu), index=date_range, name="lambda")

    diff    = t[:, None] - t_q[None, :]               # (N, Q)
    mask    = diff > 0                                 # t_q < t 조건
    safe_diff = np.where(mask, diff, 0.0)
    contrib = np.where(mask, alpha * np.exp(-beta * safe_diff), 0.0)
    lambdas = mu + contrib.sum(axis=1)                # (N,)

    return pd.Series(lambdas, index=date_range, name="lambda")


# ── 단일 점프 시계열 처리 헬퍼 ───────────────────────────────────────────────

def _estimate_and_compute(jump_dates,
                          label: str,
                          date_range: pd.DatetimeIndex,
                          start: pd.Timestamp,
                          end: pd.Timestamp) -> Optional[pd.Series]:
    """
    jump_dates → fit_hawkes → compute_lambda_series.
    추정 실패 시 None 반환 (호출부에서 SKIP 처리).
    """
    print(f"    점프 일수: {len(jump_dates)}")
    if len(jump_dates) == 0:
        print(f"    [SKIP] 점프 없음 → {label} 스킵")
        return None

    params = fit_hawkes(jump_dates.values, start, end)
    if params is None:
        return None

    print(f"    μ={params['mu']:.4f}  α={params['alpha']:.4f}  "
          f"β={params['beta']:.4f}  logL={params['loglik']:.2f}")

    return compute_lambda_series(params, jump_dates.values, date_range, start)


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main():
    start      = pd.Timestamp(START_DATE)
    end        = pd.Timestamp(END_DATE)
    date_range = pd.bdate_range(start=start, end=end)

    # ── MFIV 점프 Hawkes 추정 ─────────────────────────────────────────────
    print("=== MFIV 점프 Hawkes 추정 ===")
    df_mfiv = pd.read_parquet(MFIV_VARIANCE_PATH)
    df_mfiv = df_mfiv[df_mfiv["obsdate"].between(start, end)]

    results_mfiv = {}
    for jump_col, label in [
        ("jump_BNS",       "BNS"),
        ("jump_ABD_exist", "ABD"),
        ("jump_common",    "Common"),
    ]:
        print(f"\n  [MFIV {label}]")
        jump_dates = df_mfiv.loc[df_mfiv[jump_col] == 1, "obsdate"]
        lam = _estimate_and_compute(jump_dates, label, date_range, start, end)
        if lam is not None:
            results_mfiv[f"lambda_MFIV_{label}"] = lam

    # ── 선물 수익률 점프 Hawkes 추정 ──────────────────────────────────────
    print("\n=== 선물 수익률 점프 Hawkes 추정 ===")
    results_ret = {}

    if not FUTURES_VARIANCE_PATH.exists():
        print(f"[WARNING] {FUTURES_VARIANCE_PATH.name} 없음 → 선물 점프 스킵")
    else:
        df_futures = pd.read_parquet(FUTURES_VARIANCE_PATH)
        df_futures = df_futures[df_futures["obsdate"].between(start, end)]

        for jump_col, label in [
            ("jump_BNS",       "BNS"),
            ("jump_ABD_exist", "ABD"),
            ("jump_common",    "Common"),
        ]:
            print(f"\n  [Return {label}]")
            if jump_col not in df_futures.columns:
                print(f"    [SKIP] {jump_col} 컬럼 없음")
                continue

            jump_dates = df_futures.loc[df_futures[jump_col] == 1, "obsdate"]
            lam = _estimate_and_compute(jump_dates, label, date_range, start, end)
            if lam is not None:
                results_ret[f"lambda_Return_{label}"] = lam

    # ── 합치기 & 저장 ─────────────────────────────────────────────────────
    df_lambda = pd.DataFrame({"obsdate": date_range})

    for name, series in {**results_mfiv, **results_ret}.items():
        df_lambda[name] = series.values

    # MFIV 점프 컬럼 참조용 (step05에서 window별 필터링에 사용)
    df_lambda = df_lambda.merge(
        df_mfiv[["obsdate", "jump_BNS", "jump_ABD_exist", "jump_common"]].rename(
            columns={
                "jump_BNS":       "jump_MFIV_BNS",
                "jump_ABD_exist": "jump_MFIV_ABD",
                "jump_common":    "jump_MFIV_Common",
            }
        ),
        on="obsdate",
        how="left",
    )

    df_lambda.to_parquet(HAWKES_LAMBDA_PATH, index=False)

    print(f"\n저장 완료 → {HAWKES_LAMBDA_PATH}")
    print(f"행 수: {len(df_lambda):,}  |  날짜 범위: "
          f"{df_lambda['obsdate'].min().date()} ~ {df_lambda['obsdate'].max().date()}")

    # λ 기술통계 출력 (×100 = percentage 단위로 직접 확인 가능)
    lambda_cols = [c for c in df_lambda.columns if c.startswith("lambda_")]
    if lambda_cols:
        print("\nλ 기술통계 (×100, percentage 단위):")
        print((df_lambda[lambda_cols] * 100).describe().round(4).to_string())


if __name__ == "__main__":
    main()