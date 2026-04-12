"""
step05_1_har_cj_models.py
──────────────────────────
HAR-RV 베이스라인 대비 CJ 및 점프강도(Poisson / Hawkes) 효과 비교

모델 4종:
  Model 1: HAR-RV              rv_d, rv_w, rv_m
  Model 2: HAR-RV-CJ           cv_d, cv_w, cv_m, jv_d, jv_w, jv_m
  Model 3: HAR-RV-CJ-PI        Model 2 + λ_Poisson (rolling train 내 점프 비율)
  Model 4: HAR-RV-CJ-HI        Model 2 + λ_Hawkes  (Hawkes 시변 점프강도)

DM test 비교:
  (A) M1 vs M2: CJ 분리 효과
  (B) M2 vs M3: Poisson λ 순수 추가 효과
  (C) M2 vs M4: Hawkes λ 순수 추가 효과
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
FORECAST_H = 1


def build_har_features(df, cv_col, jv_col):
    df = df.sort_values("obsdate").reset_index(drop=True).copy()
    rv, cv, jv = df["rv"].values, df[cv_col].values, df[jv_col].values
    n = len(rv)
    for prefix, arr in [("rv", rv), ("cv", cv), ("jv", jv)]:
        d = np.full(n, np.nan); w = np.full(n, np.nan); m = np.full(n, np.nan)
        for i in range(n):
            if i >= HAR_DAILY_LAG:   d[i] = arr[i - HAR_DAILY_LAG]
            if i >= HAR_WEEKLY_LAG:  w[i] = np.mean(arr[i - HAR_WEEKLY_LAG:i])
            if i >= HAR_MONTHLY_LAG: m[i] = np.mean(arr[i - HAR_MONTHLY_LAG:i])
        df[f"{prefix}_d"] = d; df[f"{prefix}_w"] = w; df[f"{prefix}_m"] = m
    return df


def _make_X(arrays, col_names):
    return sm.add_constant(
        pd.DataFrame(np.column_stack(arrays), columns=col_names),
        has_constant="add",
    )

def _ols_hac(y, X_df):
    return sm.OLS(np.array(y), X_df).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_MAXLAGS}
    )

def _ols_and_error(y_tr, Xtr, y_te, Xte):
    m = _ols_hac(y_tr, Xtr)
    return m, np.asarray(y_te - m.predict(Xte), dtype=float)


def extract_insample_results(model, model_name):
    row = {"model": model_name}
    for p in model.params.index:
        row[f"coef_{p}"] = model.params[p]
        row[f"se_{p}"]   = model.bse[p]
        row[f"pval_{p}"] = model.pvalues[p]
    row["adj_r2"] = model.rsquared_adj
    row["rmse"]   = np.sqrt(model.mse_resid)
    row["dw"]     = sm.stats.stattools.durbin_watson(model.resid)
    return row


def dm_test(e1, e2):
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    d = e1**2 - e2**2
    T, h = len(d), FORECAST_H
    d_bar = np.mean(d)
    model = sm.OLS(d, np.ones((T,1))).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_MAXLAGS}
    )
    var_d = model.cov_params()[0, 0]
    if var_d <= 0 or np.isnan(var_d):
        return {"dm_stat": np.nan, "dm_pval": np.nan, "rejected": False}
    correction = np.sqrt((T + 1 - 2*h + h*(h-1)/T) / T)
    dm_stat = (d_bar / np.sqrt(var_d)) * correction
    dm_pval = 1 - stats.norm.cdf(dm_stat)
    return {"dm_stat": float(dm_stat), "dm_pval": float(dm_pval),
            "rejected": bool(dm_pval < 0.1)}


def run_for_jump_type(df, jump_type, jump_col):
    lambda_hawkes = f"lambda_MFIV_{jump_type}"

    df = df.dropna(subset=[
        "rv_d","rv_w","rv_m","cv_d","cv_w","cv_m",
        "jv_d","jv_w","jv_m", lambda_hawkes, jump_col,
    ]).reset_index(drop=True)
    print(f"  [{jump_type}] 유효 샘플: {len(df)}일")

    y  = df["rv"].values
    rd, rw, rm = df["rv_d"].values, df["rv_w"].values, df["rv_m"].values
    cd, cw, cm = df["cv_d"].values, df["cv_w"].values, df["cv_m"].values
    jd, jw, jm = df["jv_d"].values, df["jv_w"].values, df["jv_m"].values
    lh = df[lambda_hawkes].values
    jc = df[jump_col].values

    col1 = ["rv_d", "rv_w", "rv_m"]
    col2 = ["cv_d", "cv_w", "cv_m", "jv_d", "jv_w", "jv_m"]
    col3 = col2 + ["lambda_poisson"]
    col4 = col2 + [lambda_hawkes]

    # ── In-sample ────────────────────────────────────────────────────────
    lp_is = np.full(len(y), jc.mean())
    models_is = {
        "HAR-RV":       _ols_hac(y, _make_X([rd,rw,rm], col1)),
        "HAR-RV-CJ":    _ols_hac(y, _make_X([cd,cw,cm,jd,jw,jm], col2)),
        "HAR-RV-CJ-PI": _ols_hac(y, _make_X([cd,cw,cm,jd,jw,jm,lp_is], col3)),
        "HAR-RV-CJ-HI": _ols_hac(y, _make_X([cd,cw,cm,jd,jw,jm,lh], col4)),
    }
    df_is = pd.DataFrame([extract_insample_results(m, n) for n, m in models_is.items()])

    print(f"\n[{jump_type}] In-sample Adj-R²:")
    for _, r in df_is.iterrows():
        print(f"  {r['model']:<25} adj-R²={r['adj_r2']:.4f}  RMSE={r['rmse']:.6f}")

    # ── Rolling OOS ──────────────────────────────────────────────────────
    n = len(df)
    n_windows = n - TRAIN_WINDOW - TEST_WINDOW + 1
    if n_windows <= 0:
        warnings.warn(f"[{jump_type}] 샘플 부족")
        return df_is, pd.DataFrame(), pd.DataFrame()

    all_err = {1:[], 2:[], 3:[], 4:[]}
    oos_rows = []

    for i in tqdm(range(n_windows), desc=f"OOS [{jump_type}]", leave=False):
        tr = slice(i, i+TRAIN_WINDOW)
        te = slice(i+TRAIN_WINDOW, i+TRAIN_WINDOW+TEST_WINDOW)

        y_tr, y_te = y[tr], y[te]
        rd_tr,rd_te = rd[tr],rd[te]; rw_tr,rw_te = rw[tr],rw[te]; rm_tr,rm_te = rm[tr],rm[te]
        cd_tr,cd_te = cd[tr],cd[te]; cw_tr,cw_te = cw[tr],cw[te]; cm_tr,cm_te = cm[tr],cm[te]
        jd_tr,jd_te = jd[tr],jd[te]; jw_tr,jw_te = jw[tr],jw[te]; jm_tr,jm_te = jm[tr],jm[te]
        lh_tr,lh_te = lh[tr],lh[te]; jc_tr = jc[tr]

        pv = jc_tr.mean()
        lp_tr = np.full(TRAIN_WINDOW, pv)
        lp_te = np.full(TEST_WINDOW, pv)

        m1,e1 = _ols_and_error(y_tr, _make_X([rd_tr,rw_tr,rm_tr],col1),
                                y_te, _make_X([rd_te,rw_te,rm_te],col1))
        m2,e2 = _ols_and_error(y_tr, _make_X([cd_tr,cw_tr,cm_tr,jd_tr,jw_tr,jm_tr],col2),
                                y_te, _make_X([cd_te,cw_te,cm_te,jd_te,jw_te,jm_te],col2))
        m3,e3 = _ols_and_error(y_tr, _make_X([cd_tr,cw_tr,cm_tr,jd_tr,jw_tr,jm_tr,lp_tr],col3),
                                y_te, _make_X([cd_te,cw_te,cm_te,jd_te,jw_te,jm_te,lp_te],col3))
        m4,e4 = _ols_and_error(y_tr, _make_X([cd_tr,cw_tr,cm_tr,jd_tr,jw_tr,jm_tr,lh_tr],col4),
                                y_te, _make_X([cd_te,cw_te,cm_te,jd_te,jw_te,jm_te,lh_te],col4))

        for k,e in [(1,e1),(2,e2),(3,e3),(4,e4)]: all_err[k].append(e)

        oos_rows.append({
            "obsdate_start": df["obsdate"].iloc[i],
            "obsdate_test":  df["obsdate"].iloc[i+TRAIN_WINDOW],
            "rmse_m1": float(np.sqrt(np.mean(e1**2))),
            "rmse_m2": float(np.sqrt(np.mean(e2**2))),
            "rmse_m3": float(np.sqrt(np.mean(e3**2))),
            "rmse_m4": float(np.sqrt(np.mean(e4**2))),
            "adj_r2_m1": float(m1.rsquared_adj),
            "adj_r2_m2": float(m2.rsquared_adj),
            "adj_r2_m3": float(m3.rsquared_adj),
            "adj_r2_m4": float(m4.rsquared_adj),
            "poisson_val": float(pv),
            "pval_lambda_pi_m3": float(m3.pvalues.get("lambda_poisson", np.nan)),
            "pval_lambda_hi_m4": float(m4.pvalues.get(lambda_hawkes, np.nan)),
        })

    df_oos = pd.DataFrame(oos_rows)

    # ── DM test ──────────────────────────────────────────────────────────
    # (A) M1 vs M2: CJ 분리 효과
    # (B) M2 vs M3: Poisson λ 순수 추가 효과
    # (C) M2 vs M4: Hawkes λ 순수 추가 효과
    dm_results = []
    for i in range(len(oos_rows)):
        dm_cj = dm_test(all_err[1][i], all_err[2][i])
        dm_results.append({
            "obsdate_start": oos_rows[i]["obsdate_start"],
            "comparison": "M1_vs_M2_CJ",
            "baseline_rmse": oos_rows[i]["rmse_m1"],
            "challenger_rmse": oos_rows[i]["rmse_m2"],
            "pval_lambda": np.nan,
            **dm_cj,
        })

        dm_pi = dm_test(all_err[2][i], all_err[3][i])
        dm_results.append({
            "obsdate_start": oos_rows[i]["obsdate_start"],
            "comparison": "M2_vs_M3_Poisson",
            "baseline_rmse": oos_rows[i]["rmse_m2"],
            "challenger_rmse": oos_rows[i]["rmse_m3"],
            "pval_lambda": oos_rows[i]["pval_lambda_pi_m3"],
            **dm_pi,
        })

        dm_hi = dm_test(all_err[2][i], all_err[4][i])
        dm_results.append({
            "obsdate_start": oos_rows[i]["obsdate_start"],
            "comparison": "M2_vs_M4_Hawkes",
            "baseline_rmse": oos_rows[i]["rmse_m2"],
            "challenger_rmse": oos_rows[i]["rmse_m4"],
            "pval_lambda": oos_rows[i]["pval_lambda_hi_m4"],
            **dm_hi,
        })

    df_dm = pd.DataFrame(dm_results)

    # ── 결과 출력 ─────────────────────────────────────────────────────────

    # In-sample 계수 테이블
    print(f"\n[{jump_type}] In-sample 결과:")
    print(f"  {'모델':<25} {'adj-R²':>8} {'RMSE':>10} {'λ_PI coef':>12} {'p-val':>8} {'λ_HI coef':>12} {'p-val':>8}")
    for _, r in df_is.iterrows():
        coef_pi = r.get("coef_lambda_poisson", np.nan)
        pval_pi = r.get("pval_lambda_poisson", np.nan)
        coef_hi = r.get(f"coef_{lambda_hawkes}", np.nan)
        pval_hi = r.get(f"pval_{lambda_hawkes}", np.nan)
        c_pi_str = f"{coef_pi:>12.6f}" if not np.isnan(coef_pi) else f"{'—':>12}"
        p_pi_str = f"{pval_pi:>8.4f}"  if not np.isnan(pval_pi) else f"{'—':>8}"
        c_hi_str = f"{coef_hi:>12.6f}" if not np.isnan(coef_hi) else f"{'—':>12}"
        p_hi_str = f"{pval_hi:>8.4f}"  if not np.isnan(pval_hi) else f"{'—':>8}"
        print(f"  {r['model']:<25} {r['adj_r2']:>8.4f} {r['rmse']:>10.6f} {c_pi_str} {p_pi_str} {c_hi_str} {p_hi_str}")

    # OOS RMSE
    print(f"\n[{jump_type}] OOS RMSE 평균:")
    for k in [1,2,3,4]:
        print(f"  Model{k}: {df_oos[f'rmse_m{k}'].mean():.6f}")

    # DM test: CJ 효과 (M1 vs M2)
    print(f"\n[{jump_type}] DM test (10% 수준):")
    sub_cj = df_dm[df_dm["comparison"]=="M1_vs_M2_CJ"]
    pct_cj = sub_cj["rejected"].mean()*100
    print(f"  M1(RV) vs M2(CJ):  DM 기각률 = {pct_cj:.1f}%  (전체 {len(sub_cj)}창)")

    # Poisson 순수 효과 (M2 vs M3): λ유의 비율 + DM 기각률
    print(f"\n  {'비교 (vs CJ baseline)':<30} {'λ유의 비율':>10} {'DM 기각률':>10} {'λ유의창':>8} {'전체창':>8}")
    sub_pi = df_dm[df_dm["comparison"]=="M2_vs_M3_Poisson"]
    sig_pi = sub_pi[sub_pi["pval_lambda"]<0.1]
    pct_pi_lam = len(sig_pi)/len(sub_pi)*100 if len(sub_pi)>0 else 0
    pct_pi_dm  = sig_pi["rejected"].mean()*100 if len(sig_pi)>0 else 0
    print(f"  {'M2(CJ) vs M3(CJ+Poisson)':<30} {pct_pi_lam:>9.1f}% {pct_pi_dm:>9.1f}% {len(sig_pi):>8} {len(sub_pi):>8}")

    # Hawkes 순수 효과 (M2 vs M4)
    sub_hi = df_dm[df_dm["comparison"]=="M2_vs_M4_Hawkes"]
    sig_hi = sub_hi[sub_hi["pval_lambda"]<0.1]
    pct_hi_lam = len(sig_hi)/len(sub_hi)*100 if len(sub_hi)>0 else 0
    pct_hi_dm  = sig_hi["rejected"].mean()*100 if len(sig_hi)>0 else 0
    print(f"  {'M2(CJ) vs M4(CJ+Hawkes)':<30} {pct_hi_lam:>9.1f}% {pct_hi_dm:>9.1f}% {len(sig_hi):>8} {len(sub_hi):>8}")

    return df_is, df_oos, df_dm


def main():
    print("=== 데이터 로드 ===")
    df_var = pd.read_parquet(MFIV_VARIANCE_PATH)
    df_lambda = pd.read_parquet(HAWKES_LAMBDA_PATH)

    df = df_var.merge(df_lambda, on="obsdate", how="inner")
    df = df[(df["obsdate"]>=pd.Timestamp(START_DATE)) &
            (df["obsdate"]<=pd.Timestamp(END_DATE))]
    df = df.sort_values("obsdate").reset_index(drop=True)

    print(f"병합 후 {len(df):,}일  "
          f"({df['obsdate'].min().date()} ~ {df['obsdate'].max().date()})")

    type_config = {
        "BNS":    {"cv_col":"cv_BNS",  "jv_col":"jv_BNS",  "jump_col":"jump_BNS"},
        "ABD":    {"cv_col":"cv_ABD",  "jv_col":"jv_ABD",  "jump_col":"jump_ABD_exist"},
        "Common": {"cv_col":"cv_BNS",  "jv_col":"jv_BNS",  "jump_col":"jump_common"},
    }

    for jump_type, cfg in type_config.items():
        lam_hi = f"lambda_MFIV_{jump_type}"
        missing = [c for c in [cfg["cv_col"],cfg["jv_col"],cfg["jump_col"],lam_hi]
                   if c not in df.columns]
        if missing:
            print(f"[SKIP] {jump_type}: 컬럼 없음 → {missing}")
            continue

        print(f"\n{'='*50}")
        print(f"  jump_type = {jump_type} (CV/JV: {cfg['cv_col']}/{cfg['jv_col']})")
        print(f"{'='*50}")

        df_jt = build_har_features(df.copy(), cfg["cv_col"], cfg["jv_col"])
        df_is, df_oos, df_dm = run_for_jump_type(df_jt, jump_type, cfg["jump_col"])

        df_is.to_csv(OUTPUT_ROOT/f"insample_cj_{jump_type}.csv", index=False)
        df_oos.to_csv(OUTPUT_ROOT/f"oos_cj_{jump_type}.csv", index=False)
        df_dm.to_csv(OUTPUT_ROOT/f"dm_test_cj_{jump_type}.csv", index=False)
        print(f"[{jump_type}] 저장 완료")

    print("\n전체 완료")


if __name__ == "__main__":
    main()
