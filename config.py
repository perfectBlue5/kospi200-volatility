"""
config.py
─────────
프로젝트 전체에서 공유하는 경로·파라미터 상수.
실제 경로만 DATA_ROOT 하나 바꾸면 모든 스크립트가 작동함.
"""

from pathlib import Path

# ── 경로 ────────────────────────────────────────────────────────────────────
DATA_ROOT   = Path(r"/path/to/your/tick_data")   # ← 여기만 수정
OUTPUT_ROOT = Path(r"/path/to/your/output")       # ← 여기만 수정

FUTURES_DIR = DATA_ROOT / "선물 체결 틱데이터(2010.Q1~2023.Q4)"
OPTIONS_DIR = DATA_ROOT / "옵션 체결 틱데이터(2010.Q1~2023.Q4)"
CD91_PATH   = DATA_ROOT / "CD91.csv"              # 무위험이자율 (일별)

# ── 처리 대상 기간 ────────────────────────────────────────────────────────
YEARS    = range(2014, 2024)
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]
SKIP_QUARTERS_2014 = {"Q1", "Q2", "Q3"}           # 2014년 Q1~Q3 스킵 (논문 기준 2014-07-31~)

START_DATE = "2014-06-30"
END_DATE   = "2023-12-31"

# ── 5분 집계 ────────────────────────────────────────────────────────────────
TRADING_START = "09:00"
TRADING_END   = "15:45"
RESAMPLE_FREQ = "5min"

# M: 하루 5분 intradaily 구간 수
# - 2016-08-01 이후 09:00~15:45 → 81구간
# - 2016-08-01 이전 09:00~15:15 → 75구간
M_AFTER  = 81
M_BEFORE = 75
M_CHANGE_DATE = "2016-08-01"

# ── MFIV 계산 ────────────────────────────────────────────────────────────────
SKIP_DTE = 3                  # 만기 3일 이내 옵션 제외

# ── 점프 감지 ────────────────────────────────────────────────────────────────
ALPHA_BNS = 0.001
ALPHA_ABD = 0.0001            # per-interval 유의수준; beta_ABD = 1-(1-alpha)^(1/M)

# ── Hawkes 모형 ──────────────────────────────────────────────────────────────
HAWKES_INIT = {"mu": 0.05, "alpha": 0.10, "beta": 0.10}   # 초기값

# ── HAR 모형 ─────────────────────────────────────────────────────────────────
HAR_DAILY_LAG   = 1
HAR_WEEKLY_LAG  = 5
HAR_MONTHLY_LAG = 22

# ── OOS rolling window ────────────────────────────────────────────────────────
TRAIN_WINDOW = 700   # 논문 기준
TEST_WINDOW  = 300   # 논문 기준
HAC_MAXLAGS  = TEST_WINDOW - 1   # DM test truncation lag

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
    '1': 1, '2': 2, '3': 3, '4': 4, '5': 5, '6': 6,
    '7': 7, '8': 8, '9': 9, 'A': 10, 'B': 11, 'C': 12,
}

# ── .dat 컬럼명 (지수선물/지수옵션 공통) ─────────────────────────────────────
DAT_COLUMNS = [
    "TRADE_DATE", "REGUL_OFFHR_TP_CD", "ISIN_CODE", "JONG_INDEX",
    "TRD_PRC", "TRDVOL", "TRD_TP_CD", "TRD_DD", "TRD_TM",
    "NBMM_TRD_PRC", "FUTRMM_TRD_PRC", "OPEN_PRICE", "HIGH_PRICE",
    "LOW_PRICE", "LST_PRC", "ACC_TRDVOL", "ACC_AMT",
    "LST_ASKBID_TP_CD", "LP_HD_QTY", "DATA_TYPE", "MSG_SEQ",
    "BRD_ID", "SESSION_ID", "DYNMC_UPLMTPRC", "DYNMC_LWLMTPRC",
]
