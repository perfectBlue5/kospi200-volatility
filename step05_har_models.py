"""
step05_har_models.py
─────────────────────
HAR-RV 모델 In-sample 추정 + Rolling OOS + DM test

모델 4종 (식 3.1~3.5):
  Model 1: HAR-RV          rv_d, rv_w, rv_m
  Model 2: HAR-RV-IVJI     + λ_MFIV
  Model 3: HAR-RV-RJI      + λ_Return
  Model 4: HAR-RV-IVJI-RJI + λ_MFIV + λ_Return

입력:  output/mfiv_variance.parquet
       output/hawkes_lambda.parquet
출력:  output/insample_{jump_type}.csv
       output/oos_{jump_type}.csv
       output/dm_test_{jump_type}.csv

처리 흐름:
  1. mfiv_variance + hawkes_lambda merge → HAR 변수 생성
  2. In-sample OLS (Newey-West HAC) → 계수/adj-R²/RMSE 저장
  3. Rolling OOS (train=700, test=300) → 창별 예측 오차 수집
  4. DM test (Harvey et al. 1997 correction):
     - loss = MSE, d_t = e1_t² - e2_t²
     - h = 1 (1-step ahead forecast)
     - HAC maxlags = TEST_WINDOW - 1 = 299 (논문 §3.2 rule-of-thumb)
     - 단측 검정 (H1: challenger < baseline MSE)
  5. DM 유의 비율 (논문 §5.2 Table 5.3 기준):
     - Model2: lambda_iv 계수 유의(p<0.1)한 창 중 DM 기각 비율
     - Model3: lambda_ret 계수 유의(p<0.1)한 창 중 DM 기각 비율
     - Model4: lambda_iv AND lambda_ret 둘 다 유의한 창 중 DM 기각 비율
     - 전체 창 기준도 함께 출력
"""

import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import scipy.stats as stats
from tqdm import tqdm

from config import (
    OUTPUT_ROOT,
    MFIV_VARIANCE_PATH, HAWKES_LAMBDA_PATH,
    HAR_DAILY_LAG, HAR_WEEKLY_LAG, HAR_MONTHLY_LAG,
    TRAIN_WINDOW, TEST_WINDOW, HAC_MAXLAGS,
    START_DATE, END_DATE,
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# h=1: 1-step ahead forecast
FORECAST_H = 1


# ── HAR 변수 생성 ─────────────────────────────────────────────────────────────

def build_har_features(df: pd.DataFrame, rv_col: str = "rv") -> pd.DataFrame:
    """
    일별 RV → 일/주/월 lagged 변수 생성 (식 3.2).

      rv_d[t] = RV[t-1]
      rv_w[t] = mean(RV[t-5], ..., RV[t-1])
      rv_m[t] = mean(RV[t-22], ..., RV[t-1])
    """
    df = df.sort_values("obsdate").reset_index(drop=True).copy()
    rv = df[rv_col].values

    rv_d = np.full(len(rv), np.nan)
    rv_w = np.full(len(rv), np.nan)
    rv_m = np.full(len(rv), np.nan)

    for i in range(len(rv)):
        if i >= HAR_DAILY_LAG:
            rv_d[i] = rv[i - HAR_DAILY_LAG]
        if i >= HAR_WEEKLY_LAG:
            rv_w[i] = np.mean(rv[i - HAR_WEEKLY_LAG: i])
        if i >= HAR_MONTHLY_LAG:
            rv_m[i] = np.mean(rv[i - HAR_MONTHLY_LAG: i])

    df["rv_d"] = rv_d
    df["rv_w"] = rv_w
    df["rv_m"] = rv_m
    return df


# ── OLS 유틸 ─────────────────────────────────────────────────────────────────

def _make_X(arrays, col_names):
    """배열 목록 → constant 포함 DataFrame."""
    return sm.add_constant(
        pd.DataFrame(np.column_stack(arrays), columns=col_names),
        has_constant="add",
    )


def _ols_hac(y, X_df, maxlags=HAC_MAXLAGS):
    """OLS + Newey-West HAC."""
    return sm.OLS(np.array(y), X_df).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags}
    )


def _ols_and_error(y_tr, Xtr, y_te, Xte):
    """OLS 추정 후 test set 예측오차 반환."""
    m   = _ols_hac(y_tr, Xtr)
    err = np.asarray(y_te - m.predict(Xte), dtype=float)
    return m, err


# ── In-sample 결과 정리 ───────────────────────────────────────────────────────

def extract_insample_results(model, model_name: str) -> dict:
    row = {"model": model_name}
    for param in model.params.index:
        row[f"coef_{param}"] = model.params[param]
        row[f"se_{param}"]   = model.bse[param]
        row[f"pval_{param}"] = model.pvalues[param]
    row["adj_r2"] = model.rsquared_adj
    row["rmse"]   = np.sqrt(model.mse_resid)
    row["dw"]     = sm.stats.stattools.durbin_watson(model.resid)
    return row


# ── DM test (Harvey et al. 1997) ─────────────────────────────────────────────

def dm_test(e1: np.ndarray, e2: np.ndarray) -> dict:
    """
    Diebold-Mariano test (Harvey, Leybourne & Newbold 1997 correction).

    H0: 동일 예측력
    H1: challenger(e2)가 baseline(e1)보다 낮은 MSE (단측 우측)

    d_t = e1_t² - e2_t²
    d_bar > 0 이면 challenger가 더 정확

    h = 1 (1-step ahead forecast)
    HAC maxlags = TEST_WINDOW - 1 = 299 (논문 §3.2 rule-of-thumb)

    Harvey et al. correction:
      correction = sqrt((T + 1 - 2h + h(h-1)/T) / T)
      h=1이면: correction = sqrt(T/T) = 1

    p-value = 1 - Φ(DM)  (단측 우측)
    """
    e1    = np.asarray(e1, dtype=float)
    e2    = np.asarray(e2, dtype=float)
    d     = e1 ** 2 - e2 ** 2
    T     = len(d)
    h     = FORECAST_H  # = 1
    d_bar = np.mean(d)

    X     = np.ones((T, 1))
    model = sm.OLS(d, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_MAXLAGS})
    var_d = model.cov_params()[0, 0]

    if var_d <= 0 or np.isnan(var_d):
        return {"dm_stat": np.nan, "dm_pval": np.nan, "rejected": False}

    correction = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dm_stat    = (d_bar / np.sqrt(var_d)) * correction
    dm_pval    = 1 - stats.norm.cdf(dm_stat)

    return {
        "dm_stat":  float(dm_stat),
        "dm_pval":  float(dm_pval),
        "rejected": bool(dm_pval < 0.1),
    }


# ── 단일 jump_type 실행 ───────────────────────────────────────────────────────

def run_for_jump_type(df: pd.DataFrame, jump_type: str):
    lambda_iv  = f"lambda_MFIV_{jump_type}"
    lambda_ret = f"lambda_Return_{jump_type}"

    df = df.dropna(subset=["rv_d", "rv_w", "rv_m",
                            lambda_iv, lambda_ret]).reset_index(drop=True)
    print(f"  [{jump_type}] 유효 샘플: {len(df)}일")

    y  = df["rv"].values
    rd = df["rv_d"].values
    rw = df["rv_w"].values
    rm = df["rv_m"].values
    li = df[lambda_iv].values
    lr = df[lambda_ret].values

    col1 = ["rv_d", "rv_w", "rv_m"]
    col2 = ["rv_d", "rv_w", "rv_m", lambda_iv]
    col3 = ["rv_d", "rv_w", "rv_m", lambda_ret]
    col4 = ["rv_d", "rv_w", "rv_m", lambda_iv, lambda_ret]

    # ── In-sample ────────────────────────────────────────────────────────
    models_is = {
        "HAR-RV":          _ols_hac(y, _make_X([rd, rw, rm],         col1)),
        "HAR-RV-IVJI":     _ols_hac(y, _make_X([rd, rw, rm, li],     col2)),
        "HAR-RV-RJI":      _ols_hac(y, _make_X([rd, rw, rm, lr],     col3)),
        "HAR-RV-IVJI-RJI": _ols_hac(y, _make_X([rd, rw, rm, li, lr], col4)),
    }
    df_is = pd.DataFrame([
        extract_insample_results(m, name) for name, m in models_is.items()
    ])

    print(f"\n[{jump_type}] In-sample Adj-R²:")
    for _, r in df_is.iterrows():
        print(f"  {r['model']:<22} adj-R²={r['adj_r2']:.4f}  RMSE={r['rmse']:.6f}")

    # ── Rolling OOS ──────────────────────────────────────────────────────
    n         = len(df)
    n_windows = n - TRAIN_WINDOW - TEST_WINDOW + 1
    if n_windows <= 0:
        warnings.warn(f"[{jump_type}] 샘플 부족: {n} < {TRAIN_WINDOW + TEST_WINDOW}")
        return df_is, pd.DataFrame(), pd.DataFrame()

    all_err  = {1: [], 2: [], 3: [], 4: []}
    oos_rows = []

    for i in tqdm(range(n_windows), desc=f"OOS [{jump_type}]", leave=False):
        tr = slice(i, i + TRAIN_WINDOW)
        te = slice(i + TRAIN_WINDOW, i + TRAIN_WINDOW + TEST_WINDOW)

        y_tr, y_te   = y[tr], y[te]
        rd_tr, rd_te = rd[tr], rd[te]
        rw_tr, rw_te = rw[tr], rw[te]
        rm_tr, rm_te = rm[tr], rm[te]
        li_tr, li_te = li[tr], li[te]
        lr_tr, lr_te = lr[tr], lr[te]

        m1, e1 = _ols_and_error(
            y_tr, _make_X([rd_tr, rw_tr, rm_tr], col1),
            y_te, _make_X([rd_te, rw_te, rm_te], col1),
        )
        m2, e2 = _ols_and_error(
            y_tr, _make_X([rd_tr, rw_tr, rm_tr, li_tr], col2),
            y_te, _make_X([rd_te, rw_te, rm_te, li_te], col2),
        )
        m3, e3 = _ols_and_error(
            y_tr, _make_X([rd_tr, rw_tr, rm_tr, lr_tr], col3),
            y_te, _make_X([rd_te, rw_te, rm_te, lr_te], col3),
        )
        m4, e4 = _ols_and_error(
            y_tr, _make_X([rd_tr, rw_tr, rm_tr, li_tr, lr_tr], col4),
            y_te, _make_X([rd_te, rw_te, rm_te, li_te, lr_te], col4),
        )

        all_err[1].append(e1)
        all_err[2].append(e2)
        all_err[3].append(e3)
        all_err[4].append(e4)

        oos_rows.append({
            "obsdate_start":      df["obsdate"].iloc[i],
            "obsdate_test":       df["obsdate"].iloc[i + TRAIN_WINDOW],
            "rmse_m1":            float(np.sqrt(np.mean(e1 ** 2))),
            "rmse_m2":            float(np.sqrt(np.mean(e2 ** 2))),
            "rmse_m3":            float(np.sqrt(np.mean(e3 ** 2))),
            "rmse_m4":            float(np.sqrt(np.mean(e4 ** 2))),
            "adj_r2_m1":          float(m1.rsquared_adj),
            "adj_r2_m2":          float(m2.rsquared_adj),
            "adj_r2_m3":          float(m3.rsquared_adj),
            "adj_r2_m4":          float(m4.rsquared_adj),
            "coef_lambda_iv_m2":  float(m2.params.get(lambda_iv,  np.nan)),
            "pval_lambda_iv_m2":  float(m2.pvalues.get(lambda_iv,  np.nan)),
            "coef_lambda_ret_m3": float(m3.params.get(lambda_ret, np.nan)),
            "pval_lambda_ret_m3": float(m3.pvalues.get(lambda_ret, np.nan)),
            "coef_lambda_iv_m4":  float(m4.params.get(lambda_iv,  np.nan)),
            "pval_lambda_iv_m4":  float(m4.pvalues.get(lambda_iv,  np.nan)),
            "coef_lambda_ret_m4": float(m4.params.get(lambda_ret, np.nan)),
            "pval_lambda_ret_m4": float(m4.pvalues.get(lambda_ret, np.nan)),
        })

    df_oos = pd.DataFrame(oos_rows)

    # ── DM test ───────────────────────────────────────────────────────────
    dm_results = []
    for i in range(len(oos_rows)):
        for m_idx in [2, 3, 4]:
            dm = dm_test(all_err[1][i], all_err[m_idx][i])
            dm_results.append({
                "obsdate_start":      oos_rows[i]["obsdate_start"],
                "model":              f"Model{m_idx}",
                "rmse_m1":            oos_rows[i]["rmse_m1"],
                f"rmse_m{m_idx}":     oos_rows[i][f"rmse_m{m_idx}"],
                "pval_lambda_iv_m2":  oos_rows[i]["pval_lambda_iv_m2"],
                "pval_lambda_ret_m3": oos_rows[i]["pval_lambda_ret_m3"],
                "pval_lambda_iv_m4":  oos_rows[i]["pval_lambda_iv_m4"],
                "pval_lambda_ret_m4": oos_rows[i]["pval_lambda_ret_m4"],
                **dm,
            })

    df_dm = pd.DataFrame(dm_results)

    # ── 결과 출력 ─────────────────────────────────────────────────────────

    # In-sample 계수 테이블
    print(f"\n[{jump_type}] In-sample 결과:")
    print(f"  {'모델':<22} {'adj-R²':>8} {'RMSE':>10} {'λ_MFIV coef':>12} {'p-val':>8} {'λ_Ret coef':>12} {'p-val':>8}")
    for _, r in df_is.iterrows():
        coef_iv  = r.get(f"coef_{lambda_iv}",  np.nan)
        pval_iv  = r.get(f"pval_{lambda_iv}",  np.nan)
        coef_ret = r.get(f"coef_{lambda_ret}", np.nan)
        pval_ret = r.get(f"pval_{lambda_ret}", np.nan)
        c_iv_str  = f"{coef_iv:>12.6f}" if not np.isnan(coef_iv) else f"{'—':>12}"
        p_iv_str  = f"{pval_iv:>8.4f}"  if not np.isnan(pval_iv) else f"{'—':>8}"
        c_ret_str = f"{coef_ret:>12.6f}" if not np.isnan(coef_ret) else f"{'—':>12}"
        p_ret_str = f"{pval_ret:>8.4f}"  if not np.isnan(pval_ret) else f"{'—':>8}"
        print(f"  {r['model']:<22} {r['adj_r2']:>8.4f} {r['rmse']:>10.6f} {c_iv_str} {p_iv_str} {c_ret_str} {p_ret_str}")

    # OOS RMSE
    print(f"\n[{jump_type}] OOS RMSE 평균:")
    for k in [1, 2, 3, 4]:
        print(f"  Model{k}: {df_oos[f'rmse_m{k}'].mean():.6f}")

    # λ 유의 비율 + DM 기각률 (λ유의창 기준)
    print(f"\n[{jump_type}] λ 유의 비율 & DM 기각률 (10% 수준, λ유의창 기준):")
    print(f"  {'모델':<22} {'λ유의 비율':>10} {'DM 기각률':>10} {'λ유의창':>8} {'전체창':>8}")

    sub2     = df_dm[df_dm["model"] == "Model2"]
    sig2     = sub2[sub2["pval_lambda_iv_m2"] < 0.1]
    pct2_lam = len(sig2) / len(sub2) * 100 if len(sub2) > 0 else 0
    pct2_dm  = sig2["rejected"].mean() * 100 if len(sig2) > 0 else 0
    print(f"  {'Model2 (+λ_MFIV)':<22} {pct2_lam:>9.1f}% {pct2_dm:>9.1f}% {len(sig2):>8} {len(sub2):>8}")

    sub3     = df_dm[df_dm["model"] == "Model3"]
    sig3     = sub3[sub3["pval_lambda_ret_m3"] < 0.1]
    pct3_lam = len(sig3) / len(sub3) * 100 if len(sub3) > 0 else 0
    pct3_dm  = sig3["rejected"].mean() * 100 if len(sig3) > 0 else 0
    print(f"  {'Model3 (+λ_Return)':<22} {pct3_lam:>9.1f}% {pct3_dm:>9.1f}% {len(sig3):>8} {len(sub3):>8}")

    sub4     = df_dm[df_dm["model"] == "Model4"]
    sig4     = sub4[
        (sub4["pval_lambda_iv_m4"] < 0.1) &
        (sub4["pval_lambda_ret_m4"] < 0.1)
    ]
    pct4_lam = len(sig4) / len(sub4) * 100 if len(sub4) > 0 else 0
    pct4_dm  = sig4["rejected"].mean() * 100 if len(sig4) > 0 else 0
    print(f"  {'Model4 (+둘 다)':<22} {pct4_lam:>9.1f}% {pct4_dm:>9.1f}% {len(sig4):>8} {len(sub4):>8}")

    return df_is, df_oos, df_dm


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main():
    print("=== 데이터 로드 ===")
    df_var    = pd.read_parquet(MFIV_VARIANCE_PATH)
    df_lambda = pd.read_parquet(HAWKES_LAMBDA_PATH)

    df = df_var.merge(df_lambda, on="obsdate", how="inner")
    df = df[
        (df["obsdate"] >= pd.Timestamp(START_DATE)) &
        (df["obsdate"] <= pd.Timestamp(END_DATE))
    ]
    df = df.sort_values("obsdate").reset_index(drop=True)
    df = build_har_features(df, rv_col="rv")

    print(f"병합 후 {len(df):,}일  "
          f"({df['obsdate'].min().date()} ~ {df['obsdate'].max().date()})")
    print(f"rv_d NaN: {df['rv_d'].isna().sum()}  "
          f"rv_w NaN: {df['rv_w'].isna().sum()}  "
          f"rv_m NaN: {df['rv_m'].isna().sum()}")

    for jump_type in ["BNS", "ABD", "Common"]:
        lam_iv  = f"lambda_MFIV_{jump_type}"
        lam_ret = f"lambda_Return_{jump_type}"
        if lam_iv not in df.columns or lam_ret not in df.columns:
            print(f"[SKIP] {jump_type}: lambda 컬럼 없음")
            continue

        print(f"\n{'='*50}")
        print(f"  jump_type = {jump_type}")
        print(f"{'='*50}")

        df_is, df_oos, df_dm = run_for_jump_type(df.copy(), jump_type)

        df_is.to_csv( OUTPUT_ROOT / f"insample_{jump_type}.csv",  index=False)
        df_oos.to_csv(OUTPUT_ROOT / f"oos_{jump_type}.csv",       index=False)
        df_dm.to_csv( OUTPUT_ROOT / f"dm_test_{jump_type}.csv",   index=False)
        print(f"[{jump_type}] 저장 완료")

    print("\n전체 완료")


if __name__ == "__main__":
    main()