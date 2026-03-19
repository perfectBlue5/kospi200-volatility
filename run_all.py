"""
run_all.py
──────────
전체 파이프라인을 순서대로 실행하는 마스터 스크립트.

실행 순서:
  1. step01  선물 틱 → 5분 집계
  2. step02  옵션 틱 → 5분 집계 + MFIV 계산
  3. step03  MFIV 5분 → RV / BPV / TPQ + 점프 감지  (MFIV용)
  3b. (선물 RV는 step03를 futures_5min.csv에도 동일하게 적용)
  4. step04  Hawkes MLE → 일별 λ_t
  5. step05  HAR 모델 + OOS + DM test

개별 스크립트로 따로 돌려도 됨.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# ── Step별 실행 함수 import ───────────────────────────────────────────────────
from config import OUTPUT_ROOT

def run_step(name: str, fn):
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    fn()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="KOSPI200 RV 파이프라인")
    parser.add_argument(
        "--steps", nargs="+",
        choices=["1", "2", "3", "4", "5", "all"],
        default=["all"],
        help="실행할 스텝 번호 (기본: all)",
    )
    args = parser.parse_args()
    steps = set(args.steps)
    run_all = "all" in steps

    if run_all or "1" in steps:
        from step01_futures_5min import main as step01
        run_step("Step 1: 선물 틱 → 5분 집계", step01)

    if run_all or "2" in steps:
        from step02_options_5min import main as step02
        run_step("Step 2: 옵션 틱 → 5분 집계 + MFIV", step02)

    if run_all or "3" in steps:
        from step03_realized_variance import main as step03
        run_step("Step 3: MFIV RV / BPV / TPQ + 점프 감지", step03)

        # 선물 RV도 동일하게 처리
        import pandas as pd
        from config import OUTPUT_ROOT as OUT
        futures_5min_path = OUT / "futures_5min.csv"
        if futures_5min_path.exists():
            print("\n→ 선물 RV 계산 (step03 재활용)")
            from step03_realized_variance import (
                compute_rv_bpv_tpq, detect_jumps, detect_jumps_abd
            )
            df_f = pd.read_csv(futures_5min_path, parse_dates=["obsdate", "obsdatetime"])
            df_f = df_f.rename(columns={"price": "mfiv2"})   # 함수 인터페이스 통일
            # log-return 계산을 위한 price 컬럼을 mfiv2로 재명명
            daily_f = compute_rv_bpv_tpq(df_f)
            daily_f = detect_jumps(daily_f)
            daily_f = detect_jumps_abd(df_f, daily_f)
            daily_f.to_csv(OUT / "futures_variance.csv", index=False)
            print(f"futures_variance.csv 저장 완료 ({len(daily_f):,}일)")

    if run_all or "4" in steps:
        from step04_hawkes import main as step04
        run_step("Step 4: Hawkes MLE → λ_t", step04)

    if run_all or "5" in steps:
        from step05_har_models import main as step05
        run_step("Step 5: HAR 모델 + OOS + DM test", step05)

    print("\n\n✅ 파이프라인 완료")
    print(f"결과 폴더: {OUTPUT_ROOT}")
