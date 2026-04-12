"""
config.py
─────────
프로젝트 전체에서 공유하는 경로·파라미터 상수.
DATA_ROOT 하나만 맞게 설정하면 모든 스크립트가 작동함.
"""

from pathlib import Path

# ── 경로 ────────────────────────────────────────────────────────────────────
DATA_ROOT   = Path("/Users/cheonghanoh/Desktop/Career/7. URP/2026_1 URP Program/project/data")
OUTPUT_ROOT = Path("/Users/cheonghanoh/Desktop/Career/7. URP/2026_1 URP Program/project/output")

FUTURES_DIR = DATA_ROOT / "선물 체결 틱데이터"
OPTIONS_DIR = DATA_ROOT / "옵션 체결 틱데이터"
CD91_PATH   = DATA_ROOT / "CD91.csv"   # 무위험이자율 (일별)

# 중간 산출물 저장 경로
FUTURES_5MIN_PATH     = OUTPUT_ROOT / "futures_5min.parquet"
OPTIONS_5MIN_PATH     = OUTPUT_ROOT / "options_5min.parquet"
MFIV_5MIN_PATH        = OUTPUT_ROOT / "mfiv_5min.parquet"
FUTURES_VARIANCE_PATH = OUTPUT_ROOT / "futures_variance.parquet"
MFIV_VARIANCE_PATH    = OUTPUT_ROOT / "mfiv_variance.parquet"
HAWKES_LAMBDA_PATH    = OUTPUT_ROOT / "hawkes_lambda.parquet"
HAR_RESULTS_PATH      = OUTPUT_ROOT / "har_results.parquet"

# ── 처리 대상 기간 ────────────────────────────────────────────────────────
YEARS    = range(2014, 2024)
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]

# 2014년 Q1~Q2 데이터 없음 (Q3 = 7월부터 시작)
# 논문 §4: "July 2014 to December 2023"
SKIP_QUARTERS_2014 = {"Q1", "Q2"}

# Hawkes 추정 및 HAR 회귀의 샘플 기준 시작/종료일
# START_DATE는 Hawkes 과정의 t=0 기준점이므로 실제 데이터 시작일과 일치시킴
START_DATE = "2014-07-01"
END_DATE   = "2023-12-31"

# ── 5분 집계 ────────────────────────────────────────────────────────────────
TRADING_START = "09:00:00"
TRADING_END   = "15:45:00"
RESAMPLE_FREQ = "5min"

# 하루 5분 구간 수 (M):
#   2016-08-01 이후: 09:00~15:45 → 81구간
#   2016-08-01 이전: 09:00~15:15 → 75구간
# RV/BPV/TPQ 스케일링에 직접 사용되므로 날짜별로 정확히 분기해야 함
M_AFTER       = 81
M_BEFORE      = 75
M_CHANGE_DATE = "2016-08-01"

# ── MFIV 계산 ────────────────────────────────────────────────────────────────
# 만기 임박 옵션은 가격 변동이 극심해 노이즈 원천이 됨
# 만기 3일 이내 옵션은 제외하고 다음 근월물로 대체
SKIP_DTE = 3

# ── 점프 감지 ────────────────────────────────────────────────────────────────
# BNS test (Barndorff-Nielsen & Shephard 2006): 일별 점프 존재 여부
# 보수적 유의수준 α=0.001 사용
ALPHA_BNS = 0.001

# ABD test (Andersen, Bollerslev & Dobrev 2007): 구간별 점프 여부
# α=0.0001 (per-interval), β = 1-(1-α)^(1/M) 은 step03에서 M에 따라 동적 계산
ALPHA_ABD = 0.0001

# ── Hawkes 모형 ──────────────────────────────────────────────────────────────
# 지수 커널 Hawkes 과정: λ_t = μ + Σ α·exp(-β(t-t_q))
# log-space 최적화를 쓰므로 여기서의 값은 exp(·) 전의 실제 파라미터 초기값
# μ: 기저 강도, α: 점프 직접 충격, β: 충격 감쇠 속도
HAWKES_INIT = {"mu": 0.08, "alpha": 0.02, "beta": 0.08}

# ── HAR 모형 ─────────────────────────────────────────────────────────────────
# Corsi (2009) HAR-RV: 일/주/월 이질적 시간지평의 실현분산 평균
HAR_DAILY_LAG   = 1
HAR_WEEKLY_LAG  = 5
HAR_MONTHLY_LAG = 22

# ── OOS rolling window ────────────────────────────────────────────────────────
# 훈련 700일, 검증 300일의 rolling window
# HAC truncation lag: k-step ahead 예측오차의 자기공분산은 lag k-1까지 유효
TRAIN_WINDOW = 700
TEST_WINDOW  = 300
HAC_MAXLAGS  = TEST_WINDOW - 1   # = 299

# ── ISIN 코드 매핑 ────────────────────────────────────────────────────────────
YEAR_MAP = {
    'A': 2006, 'B': 2007, 'C': 2008, 'D': 2009, 'E': 2010,
    'F': 2011, 'G': 2012, 'H': 2013, 'J': 2014, 'K': 2015,
    'L': 2016, 'M': 2017, 'N': 2018, 'P': 2019, 'Q': 2020,
    'R': 2021, 'S': 2022, 'T': 2023, 'V': 2024, 'W': 2025,
    '6': 2026, '7': 2027, '8': 2028, '9': 2029, '0': 2030,
    '1': 2031, '2': 2032, '3': 2033, '4': 2034, '5': 2035,
}
MONTH_MAP = {
    '1': 1,  '2': 2,  '3': 3,  '4': 4,  '5': 5,  '6': 6,
    '7': 7,  '8': 8,  '9': 9,  'A': 10, 'B': 11, 'C': 12,
}

# ── .dat 컬럼명 (지수선물 / 지수옵션 공통) ────────────────────────────────────
DAT_COLUMNS = [
    "TRADE_DATE", "REGUL_OFFHR_TP_CD", "ISIN_CODE", "JONG_INDEX",
    "TRD_PRC", "TRDVOL", "TRD_TP_CD", "TRD_DD", "TRD_TM",
    "NBMM_TRD_PRC", "FUTRMM_TRD_PRC", "OPEN_PRICE", "HIGH_PRICE",
    "LOW_PRICE", "LST_PRC", "ACC_TRDVOL", "ACC_AMT",
    "LST_ASKBID_TP_CD", "LP_HD_QTY", "DATA_TYPE", "MSG_SEQ",
    "BRD_ID", "SESSION_ID", "DYNMC_UPLMTPRC", "DYNMC_LWLMTPRC",
]

# ── 파일명 패턴 ───────────────────────────────────────────────────────────────
FUTURES_FILE_PATTERN = "DFKNXTRDSHRTH_{year}_Q{q}.dat"
OPTIONS_FILE_PATTERN = "DOKNXTRDSHRTH_{year}_Q{q}.dat"
