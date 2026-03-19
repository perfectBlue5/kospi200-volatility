"""
step04_hawkes.py
────────────────
점프 날짜 → Hawkes 모형 MLE 추정 → 일별 점프강도 λ_t 계산 → CSV 저장

기존 코드 문제: PyTorch Adam 10,000 iter → 불안정, 느림
개선: scipy.optimize.minimize (L-BFGS-B) → 수렴 보장, ~10배 빠름

논문 수식:
  식(2.21) λ_t = μ + Σ_{t_q<t} α × e^{-β(t-t_q)}
  식(2.22) log-likelihood (Ogata 1981)
  식(2.23) R(q) 재귀식

입력:  output/mfiv_variance.csv       (MFIV 점프)
       output/futures_variance.csv    (선물 점프; step03을 선물에도 적용한 결과)
출력:  output/hawkes_lambda.csv
"""

import warnings
import numpy as np
import pandas as pd
import scipy.optimize as opt
import scipy.stats as stats

from config import OUTPUT_ROOT, START_DATE, END_DATE, HAWKES_INIT

MFIV_VAR_PATH     = OUTPUT_ROOT / "mfiv_variance.csv"
FUTURES_VAR_PATH  = OUTPUT_ROOT / "futures_variance.csv"
OUTPUT_PATH       = OUTPUT_ROOT / "hawkes_lambda.csv"


# ── Hawkes log-likelihood (Ogata 1981, 식 2.22) ───────────────────────────────

def _compute_R(t_diffs: np.ndarray, beta: float) -> np.ndarray:
    """
    R(q) 재귀 계산 (식 2.23).
    t_diffs: t_q - t_{q-1} 배열 (일 단위, 길이 Q)
    """
    Q = len(t_diffs)
    R = np.empty(Q)
    R[0] = 0.0
    for q in range(1, Q):
        R[q] = np.exp(-beta * t_diffs[q - 1]) * (1.0 + R[q - 1])
    return R


def hawkes_neg_loglik(params: np.ndarray, t_q_days: np.ndarray,
                      t_N: float) -> float:
    """
    음의 log-likelihood (최소화 대상).
    params    = [log_mu, log_alpha, log_beta]  (양수 보장을 위해 log 변환)
    t_q_days  = jump 발생 시각 (start_date 기준 일수, 길이 Q)
    t_N       = 마지막 관측일 (일수)
    """
    log_mu, log_alpha, log_beta = params
    mu    = np.exp(log_mu)
    alpha = np.exp(log_alpha)
    beta  = np.exp(log_beta)

    if beta <= 0 or mu <= 0 or alpha <= 0:
        return 1e10

    Q = len(t_q_days)
    if Q == 0:
        return 1e10

    # R(q) 재귀
    t_diffs = np.diff(t_q_days, prepend=0.0)   # t_0 = 0 (start_date)
    R = _compute_R(t_diffs, beta)

    # 식(2.22) 세 항
    term1 = -mu * t_N
    term2 = -(alpha / beta) * np.sum(1 - np.exp(-beta * (t_N - t_q_days)))
    term3 = np.sum(np.log(mu + alpha * R))

    return -(term1 + term2 + term3)


def fit_hawkes(jump_dates: np.ndarray, start_date: pd.Timestamp,
               end_date: pd.Timestamp) -> dict:
    """
    jump_dates : np.array of pd.Timestamp (점프 발생일)
    returns    : {'mu', 'alpha', 'beta', 'mu_se', 'alpha_se', 'beta_se',
                  'mu_pval', 'alpha_pval', 'beta_pval', 'loglik'}
    """
    # 일 단위 시간 변환
    t_q_days = (jump_dates - start_date).astype("timedelta64[D]").astype(float)
    t_N      = (end_date - start_date) / np.timedelta64(1, "D")

    init = [
        np.log(HAWKES_INIT["mu"]),
        np.log(HAWKES_INIT["alpha"]),
        np.log(HAWKES_INIT["beta"]),
    ]
    bounds = [(-10, 5), (-10, 5), (-10, 5)]   # log 공간에서 bounds

    result = opt.minimize(
        hawkes_neg_loglik,
        x0=init,
        args=(t_q_days, t_N),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 5000, "ftol": 1e-12, "gtol": 1e-8},
    )

    if not result.success:
        warnings.warn(f"Hawkes 수렴 실패: {result.message}")

    mu    = np.exp(result.x[0])
    alpha = np.exp(result.x[1])
    beta  = np.exp(result.x[2])
    loglik = -result.fun

    # 표준오차: Hessian 역행렬 (log 공간) → delta method
    try:
        hess = opt.approx_fprime(
            result.x,
            lambda p: opt.approx_fprime(
                p, lambda q: hawkes_neg_loglik(q, t_q_days, t_N), 1e-5
            ),
            1e-5,
        )
        # hess는 이미 음의 log-likelihood의 2차 미분 (양수 정부호 기대)
        cov_log = np.linalg.pinv(hess)
        se_log  = np.sqrt(np.diag(np.abs(cov_log)))
        # delta method: se(θ) = θ × se(log θ)
        mu_se    = mu    * se_log[0]
        alpha_se = alpha * se_log[1]
        beta_se  = beta  * se_log[2]
    except Exception:
        mu_se = alpha_se = beta_se = np.nan

    # z-score & p-value (one-sided > 0)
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
        "loglik": loglik,
    }


# ── 일별 λ_t 계산 ─────────────────────────────────────────────────────────────

def compute_lambda_series(params: dict, jump_dates: np.ndarray,
                           date_range: pd.DatetimeIndex,
                           start_date: pd.Timestamp) -> pd.Series:
    """
    λ_t = μ + Σ_{t_q < t} α × e^{-β(t - t_q)}  (식 2.21)
    date_range: 계산할 날짜 범위
    """
    mu, alpha, beta = params["mu"], params["alpha"], params["beta"]
    t_q_days = (jump_dates - start_date).astype("timedelta64[D]").astype(float)

    lambdas = []
    for d in date_range:
        t = (d - start_date) / np.timedelta64(1, "D")
        past = t_q_days[t_q_days < t]
        lam = mu + alpha * np.sum(np.exp(-beta * (t - past)))
        lambdas.append(lam)

    return pd.Series(lambdas, index=date_range, name="lambda")


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main():
    start = pd.Timestamp(START_DATE)
    end   = pd.Timestamp(END_DATE)
    date_range = pd.bdate_range(start=start, end=end)   # 영업일만

    # ── MFIV 점프 ─────────────────────────────────────────────────────────
    print("=== MFIV 점프 Hawkes 추정 ===")
    df_mfiv = pd.read_csv(MFIV_VAR_PATH, parse_dates=["obsdate"])
    df_mfiv = df_mfiv[df_mfiv["obsdate"].between(start, end)]

    results_mfiv = {}
    for jump_col, label in [
        ("jump_BNS",    "BNS"),
        ("jump_ABD_exist", "ABD"),
        ("jump_common", "Common"),
    ]:
        jump_dates = df_mfiv.loc[df_mfiv[jump_col] == 1, "obsdate"].values
        jump_dates = pd.DatetimeIndex(jump_dates)
        print(f"  MFIV {label}: {len(jump_dates)}일 점프")

        params = fit_hawkes(jump_dates, start, end)
        print(f"    μ={params['mu']:.4f}  α={params['alpha']:.4f}  "
              f"β={params['beta']:.4f}  logL={params['loglik']:.1f}")

        lam_series = compute_lambda_series(params, jump_dates.values, date_range, start)
        results_mfiv[f"lambda_MFIV_{label}"] = lam_series

    # ── 선물(Return) 점프 ─────────────────────────────────────────────────
    print("\n=== 선물 수익률 점프 Hawkes 추정 ===")
    df_futures = pd.read_csv(FUTURES_VAR_PATH, parse_dates=["obsdate"])
    df_futures = df_futures[df_futures["obsdate"].between(start, end)]

    results_ret = {}
    for jump_col, label in [
        ("jump_BNS",    "BNS"),
        ("jump_ABD_exist", "ABD"),
        ("jump_common", "Common"),
    ]:
        if jump_col not in df_futures.columns:
            continue
        jump_dates = df_futures.loc[df_futures[jump_col] == 1, "obsdate"].values
        jump_dates = pd.DatetimeIndex(jump_dates)
        print(f"  Return {label}: {len(jump_dates)}일 점프")

        params = fit_hawkes(jump_dates, start, end)
        print(f"    μ={params['mu']:.4f}  α={params['alpha']:.4f}  "
              f"β={params['beta']:.4f}  logL={params['loglik']:.1f}")

        lam_series = compute_lambda_series(params, jump_dates.values, date_range, start)
        results_ret[f"lambda_Return_{label}"] = lam_series

    # ── 합치기 & 저장 ─────────────────────────────────────────────────────
    df_lambda = pd.DataFrame({"obsdate": date_range})
    for name, series in {**results_mfiv, **results_ret}.items():
        df_lambda[name] = series.values

    # MFIV variance에서 jump 컬럼 가져오기 (reference)
    df_lambda = df_lambda.merge(
        df_mfiv[["obsdate", "jump_BNS", "jump_ABD_exist", "jump_common"]].rename(
            columns={"jump_BNS": "jump_MFIV_BNS",
                     "jump_ABD_exist": "jump_MFIV_ABD",
                     "jump_common": "jump_MFIV_Common"}
        ),
        on="obsdate", how="left"
    )

    df_lambda.to_csv(OUTPUT_PATH, index=False)
    print(f"\n저장 완료 → {OUTPUT_PATH}")
    print(df_lambda.describe())


if __name__ == "__main__":
    main()
