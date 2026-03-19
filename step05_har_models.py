"""
step05_har_models.py
─────────────────────
논문 Chapter 3 / 5 구현.

In-sample OLS (Newey-West HAC) + Rolling OOS + DM test.

모델 4종 (식 3.1~3.5):
  Model 1: HAR-RV          rv_d, rv_w, rv_m
  Model 2: HAR-RV-IVJI     + λ_MFIV (MFIV 점프강도)
  Model 3: HAR-RV-RJI      + λ_Return (선물 수익률 점프강도)
  Model 4: HAR-RV-IVJI-RJI + λ_MFIV + λ_Return

jump_type별로 BNS / ABD / Common 세 가지 실행.

입력:  output/mfiv_variance.csv
       output/hawkes_lambda.csv
출력:  output/insample_{jump_type}.csv
       output/oos_{jump_type}.csv
       output/dm_test_{jump_type}.csv
"""

import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import scipy.stats as stats
from tqdm import tqdm

from config import (
    OUTPUT_ROOT,
    HAR_DAILY_LAG, HAR_WEEKLY_LAG, HAR_MONTHLY_LAG,
    TRAIN_WINDOW, TEST_WINDOW, HAC_MAXLAGS,
    START_DATE, END_DATE,
)

MFIV_VAR_PATH  = OUTPUT_ROOT / "mfiv_variance.csv"
LAMBDA_PATH    = OUTPUT_ROOT / "hawkes_lambda.csv"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


# ── HAR 변수 생성 ─────────────────────────────────────────────────────────────

def build_har_features(df: pd.DataFrame, rv_col: str = "rv") -> pd.DataFrame:
    """
    일별 RV → 일/주/월 lagged 변수 생성 (식 3.2).
    """
    df = df.sort_values("obsdate").copy()
    df["rv_d"] = df[rv_col].shift(HAR_DAILY_LAG)
    df["rv_w"] = (
        df[rv_col]
        .shift(1)
        .rolling(HAR_WEEKLY_LAG, min_periods=HAR_WEEKLY_LAG)
        .mean()
    )
    df["rv_m"] = (
        df[rv_col]
        .shift(1)
        .rolling(HAR_MONTHLY_LAG, min_periods=HAR_MONTHLY_LAG)
        .mean()
    )
    return df


# ── OLS 추정 (Newey-West HAC) ─────────────────────────────────────────────────

def fit_ols_hac(y: pd.Series, X: pd.DataFrame,
                maxlags: int = HAC_MAXLAGS) -> sm.regression.linear_model.RegressionResultsWrapper:
    X_const = sm.add_constant(X, has_constant="add")
    model = sm.OLS(y, X_const).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags}
    )
    return model


# ── In-sample 결과 정리 ───────────────────────────────────────────────────────

def extract_insample_results(model, model_name: str) -> dict:
    row = {"model": model_name}
    for param, coef, se, pval in zip(
        model.params.index, model.params,
        model.bse, model.pvalues
    ):
        row[f"coef_{param}"]  = coef
        row[f"se_{param}"]    = se
        row[f"pval_{param}"]  = pval
    row["adj_r2"] = model.rsquared_adj
    row["rmse"]   = np.sqrt(model.mse_resid)
    row["dw"]     = sm.stats.stattools.durbin_watson(model.resid)
    return row


# ── DM test (Diebold-Mariano, 식 3.6~3.8) ────────────────────────────────────

def dm_test(e1: np.ndarray, e2: np.ndarray,
            h: int = TEST_WINDOW) -> dict:
    """
    e1: baseline(Model 1) 예측 오차
    e2: challenger 예측 오차
    d_t = g(e1_t) - g(e2_t)  (MSE loss)
    귀무: E[d_t] = 0  (동일 예측력)
    대안: E[d_t] > 0  (challenger가 더 좋음, DM > 0)
    """
    d = e1**2 - e2**2
    d_bar = np.mean(d)
    T = len(d)

    # HAC 분산 (truncation lag = h-1, 식 3.8)
    X = np.ones((T, 1))
    model = sm.OLS(d, X).fit(
        cov_type="HAC", cov_kwds={"maxlags": h - 1}
    )
    var_d = model.cov_HC0[0, 0]
    if var_d <= 0:
        return {"dm_stat": np.nan, "dm_pval": np.nan, "rejected": False}

    # Harvey, Leybourne, Newbold (1997) 보정
    correction = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dm_stat = d_bar / np.sqrt(var_d / T) * correction

    # 단측 검정 (challenger > baseline)
    dm_pval = 1 - stats.norm.cdf(dm_stat)
    return {
        "dm_stat": dm_stat,
        "dm_pval": dm_pval,
        "rejected": dm_pval < 0.1,   # 10% 유의수준
    }


# ── 단일 jump_type에 대한 전체 실행 ──────────────────────────────────────────

def run_for_jump_type(df: pd.DataFrame, jump_type: str):
    """
    jump_type: 'BNS', 'ABD', 'Common'
    df 컬럼: obsdate, rv, rv_d, rv_w, rv_m,
              lambda_MFIV_{jump_type}, lambda_Return_{jump_type}
    """
    lambda_iv  = f"lambda_MFIV_{jump_type}"
    lambda_ret = f"lambda_Return_{jump_type}"

    df = df.dropna(subset=["rv_d", "rv_w", "rv_m",
                             lambda_iv, lambda_ret]).reset_index(drop=True)

    y = df["rv"]
    base_X = df[["rv_d", "rv_w", "rv_m"]]

    # ── In-sample ────────────────────────────────────────────────────────
    models_is = {
        "HAR-RV":          fit_ols_hac(y, base_X),
        "HAR-RV-IVJI":     fit_ols_hac(y, df[["rv_d", "rv_w", "rv_m", lambda_iv]]),
        "HAR-RV-RJI":      fit_ols_hac(y, df[["rv_d", "rv_w", "rv_m", lambda_ret]]),
        "HAR-RV-IVJI-RJI": fit_ols_hac(y, df[["rv_d", "rv_w", "rv_m",
                                                lambda_iv, lambda_ret]]),
    }

    rows_is = [extract_insample_results(m, name)
               for name, m in models_is.items()]
    df_is = pd.DataFrame(rows_is)

    print(f"\n[{jump_type}] In-sample Adj-R²:")
    for _, r in df_is.iterrows():
        print(f"  {r['model']:<22} {r['adj_r2']:.4f}  RMSE={r['rmse']:.4f}")

    # ── Rolling OOS ──────────────────────────────────────────────────────
    n = len(df)
    n_windows = n - TRAIN_WINDOW - TEST_WINDOW + 1
    if n_windows <= 0:
        warnings.warn(f"[{jump_type}] 샘플 부족: {n} < {TRAIN_WINDOW + TEST_WINDOW}")
        return df_is, pd.DataFrame(), pd.DataFrame()

    oos_rows = []
    pbar = tqdm(range(n_windows), desc=f"OOS [{jump_type}]", leave=False)

    for i in pbar:
        train = df.iloc[i: i + TRAIN_WINDOW]
        test  = df.iloc[i + TRAIN_WINDOW: i + TRAIN_WINDOW + TEST_WINDOW]

        y_train = train["rv"]
        y_test  = test["rv"]

        def _fit_predict(feature_cols):
            X_tr = sm.add_constant(train[feature_cols], has_constant="add")
            X_te = sm.add_constant(test[feature_cols],  has_constant="add")
            m = sm.OLS(y_train, X_tr).fit(
                cov_type="HAC", cov_kwds={"maxlags": HAC_MAXLAGS}
            )
            pred = m.predict(X_te)
            err  = y_test.values - pred.values
            coefs = {k: v for k, v in zip(m.params.index, m.params)}
            pvals = {k: v for k, v in zip(m.pvalues.index, m.pvalues)}
            return pred, err, m.params, m.pvalues, m.rsquared_adj

        pred1, err1, c1, p1, r2_1 = _fit_predict(["rv_d", "rv_w", "rv_m"])
        pred2, err2, c2, p2, r2_2 = _fit_predict(["rv_d", "rv_w", "rv_m", lambda_iv])
        pred3, err3, c3, p3, r2_3 = _fit_predict(["rv_d", "rv_w", "rv_m", lambda_ret])
        pred4, err4, c4, p4, r2_4 = _fit_predict(["rv_d", "rv_w", "rv_m",
                                                     lambda_iv, lambda_ret])

        row = {
            "obsdate_start": train["obsdate"].iloc[0],
            "obsdate_test":  test["obsdate"].iloc[0],
            # RMSE per window
            "rmse_m1": np.sqrt(np.mean(err1**2)),
            "rmse_m2": np.sqrt(np.mean(err2**2)),
            "rmse_m3": np.sqrt(np.mean(err3**2)),
            "rmse_m4": np.sqrt(np.mean(err4**2)),
            # Adj R² (in-window)
            "adj_r2_m1": r2_1, "adj_r2_m2": r2_2,
            "adj_r2_m3": r2_3, "adj_r2_m4": r2_4,
            # λ 계수 & p-value
            "coef_lambda_iv_m2":   c2.get(lambda_iv, np.nan),
            "pval_lambda_iv_m2":   p2.get(lambda_iv, np.nan),
            "coef_lambda_ret_m3":  c3.get(lambda_ret, np.nan),
            "pval_lambda_ret_m3":  p3.get(lambda_ret, np.nan),
            "coef_lambda_iv_m4":   c4.get(lambda_iv, np.nan),
            "pval_lambda_iv_m4":   p4.get(lambda_iv, np.nan),
            "coef_lambda_ret_m4":  c4.get(lambda_ret, np.nan),
            "pval_lambda_ret_m4":  p4.get(lambda_ret, np.nan),
            # 예측 오차 (DM용)
            "_err1": err1, "_err2": err2, "_err3": err3, "_err4": err4,
        }
        oos_rows.append(row)

    df_oos = pd.DataFrame(oos_rows)

    # ── DM test 집계 ─────────────────────────────────────────────────────
    # DM test: window별 수행 → 유의 비율 보고 (논문 Table 5.2~5.3)
    dm_results = []
    for _, row in df_oos.iterrows():
        for m_idx, err_col in enumerate(["_err2", "_err3", "_err4"], start=2):
            dm = dm_test(row["_err1"], row[err_col], h=TEST_WINDOW)
            dm_results.append({
                "obsdate_start": row["obsdate_start"],
                "model": f"Model{m_idx}",
                **dm,
            })

    df_dm = pd.DataFrame(dm_results)

    # 정리: 예측 오차 컬럼 제거
    df_oos = df_oos.drop(columns=["_err1", "_err2", "_err3", "_err4"])

    # 유의 비율 출력
    print(f"\n[{jump_type}] OOS DM test 유의 비율 (10% 수준):")
    for model in ["Model2", "Model3", "Model4"]:
        sub = df_dm[df_dm["model"] == model]
        sig_pct = sub["rejected"].mean() * 100
        print(f"  {model}: {sig_pct:.1f}%")

    return df_is, df_oos, df_dm


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main():
    print("=== 데이터 로드 ===")
    df_var    = pd.read_csv(MFIV_VAR_PATH,  parse_dates=["obsdate"])
    df_lambda = pd.read_csv(LAMBDA_PATH,    parse_dates=["obsdate"])

    df = df_var.merge(df_lambda, on="obsdate", how="inner")
    df = df[(df["obsdate"] >= START_DATE) & (df["obsdate"] <= END_DATE)]
    df = build_har_features(df, rv_col="rv")
    print(f"병합 후 {len(df):,}일  ({df['obsdate'].min()} ~ {df['obsdate'].max()})")

    for jump_type in ["BNS", "ABD", "Common"]:
        # lambda 컬럼명 확인
        lam_iv  = f"lambda_MFIV_{jump_type}"
        lam_ret = f"lambda_Return_{jump_type}"
        if lam_iv not in df.columns or lam_ret not in df.columns:
            print(f"[SKIP] {jump_type}: lambda 컬럼 없음")
            continue

        df_is, df_oos, df_dm = run_for_jump_type(df.copy(), jump_type)

        # 저장
        df_is.to_csv(OUTPUT_ROOT / f"insample_{jump_type}.csv",  index=False)
        df_oos.to_csv(OUTPUT_ROOT / f"oos_{jump_type}.csv",       index=False)
        df_dm.to_csv(OUTPUT_ROOT / f"dm_test_{jump_type}.csv",    index=False)
        print(f"[{jump_type}] 저장 완료")

    print("\n전체 완료")


if __name__ == "__main__":
    main()
