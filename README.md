# KOSPI200 Realized Volatility — Self-Exciting Jump Intensity

## 프로젝트 구조

```
project/
├── config.py                        # 경로·파라미터 설정 (여기만 수정)
├── run_all.py                       # 마스터 실행 스크립트
│
├── step01_futures_5min.py           # 선물 틱 → 5분봉 집계
├── step02_options_5min.py           # 옵션 틱 → 5분봉 + MFIV 산출
├── step03_realized_variance.py      # RV / BPV / TPQ + 점프 감지 (BNS, ABD)
├── step04_hawkes.py                 # Hawkes MLE → 일별 자기흥분 점프강도 λ_t
├── step05_har_models.py             # HAR-RV 모델 + Rolling OOS + DM test
├── step05_1_har_cj_models.py        # HAR-RV-CJ 확장 모델 (5종 비교)
├── validate_mfiv_vs_vkospi.ipynb    # MFIV vs VKOSPI 검증 노트북
│
├── data/
│   ├── 선물 체결 틱데이터/            # 선물 원시 틱 (.dat)
│   ├── 옵션 체결 틱데이터/            # 옵션 원시 틱 (.dat)
│   ├── CD91.csv                     # CD91일물 금리 (한국은행 ECOS에서 다운받을 수 있음)
│   ├── KOSPI Volatility Historical Data.csv  # VKOSPI 과거 하루간격 데이터 (Investing.com에서 하루간격 다운받아 검증용으로 사용)
│   ├── KOSPI200 옵션명정리.xlsx       # 옵션 종목코드-행사가 매핑
│   └── 체결스펙 (코스콤 유가 코스닥 선물 옵션).xlsx  # 틱데이터 컬럼 스펙
│
└── output/                          # 결과물 (자동 생성)
```

## 파이프라인 개요

| 단계 | 파일 | 설명 |
|------|------|------|
| step01 | `step01_futures_5min.py` | 선물 체결 틱데이터를 5분 간격으로 리샘플링 |
| step02 | `step02_options_5min.py` | 옵션 체결 틱데이터 5분 집계 + VKOSPI 방법론 기반 MFIV² 산출 |
| step03 | `step03_realized_variance.py` | 일별 Realized Variance, Bipower Variation, 점프 감지 (BNS/ABD) |
| step04 | `step04_hawkes.py` | Hawkes process MLE로 자기흥분 점프강도 λ_t 추정 |
| step05 | `step05_har_models.py` | HAR-RV 모델 In-sample/OOS 추정 + Diebold-Mariano test |
| step05-1 | `step05_1_har_cj_models.py` | HAR-RV-CJ 확장 5종 모델 비교 (CJ, IVJI, RJI 조합) |
| 검증 | `validate_mfiv_vs_vkospi.ipynb` | 산출된 MFIV와 KRX VKOSPI 공식 데이터 간 정합성 검증 |

## 데이터 요구사항

### 틱데이터 (코스콤)

| 파일 | 위치 | 형식 |
|------|------|------|
| 선물 틱 | `data/선물 체결 틱데이터/DFKNXTRDSHRTH_{year}_{quarter}.dat` | `\|` 구분, 25컬럼 |
| 옵션 틱 | `data/옵션 체결 틱데이터/DOKNXTRDSHRTH_{year}_{quarter}.dat` | `\|` 구분, 25컬럼 |

컬럼 스펙은 `data/체결스펙 (코스콤 유가 코스닥 선물 옵션).xlsx` 참조.

### 보조 데이터

| 파일 | 출처 | 용도 |
|------|------|------|
| `CD91.csv` | [한국은행 ECOS](https://ecos.bok.or.kr) | MFIV 무위험금리 (CD91일물, 연율 %) |
| `KOSPI Volatility Historical Data.csv` | KRX / Investing.com | MFIV 검증용 VKOSPI 시계열 |
| `KOSPI200 옵션명정리.xlsx` | 수작업 정리 | 옵션 종목코드 → 행사가·만기 매핑 |

CD91 금리: ECOS → 통계검색 → 금리 → 시장금리(일별) → CD수익률(91일), 기간 2014/06/25 ~ 2023/12/31

## 실행 방법

### 1. config.py 경로 설정
```python
DATA_ROOT   = Path(r"/your/project/data")
OUTPUT_ROOT = Path(r"/your/project/output")
```

### 2. 단계별 실행 (권장)
```bash
python step01_futures_5min.py       # ~수분
python step02_options_5min.py       # ~수시간 (틱데이터 2.5GB+)
python step03_realized_variance.py  # ~수분
python step04_hawkes.py             # ~수분
python step05_har_models.py         # ~수십분
python step05_1_har_cj_models.py    # ~수분
```

### 3. 전체 파이프라인 실행
```bash
python run_all.py                   # 전체
python run_all.py --steps 4 5       # 특정 단계만
```

## 중간저장

step01, step02는 분기별로 중간저장하여 중단 후 재실행 시 이어서 처리:
- `output/futures_5min_chunks/futures_5min_{year}_{quarter}.parquet`
- `output/options_5min_chunks/options_5min_{year}_{quarter}.parquet`

이미 처리된 분기는 `[CACHED]`로 표시되며 자동 스킵됩니다.
전체 재처리가 필요하면 해당 chunks 폴더를 삭제 후 재실행하세요.

## 출력 파일

### parquet (중간 산출물)

| 파일 | 생성 단계 | 내용 |
|------|-----------|------|
| `futures_5min.parquet` | step01 | 5분 선물 가격 |
| `options_5min.parquet` | step02 | 옵션별 5분 약정가 |
| `mfiv_5min.parquet` | step02 | 5분 MFIV² |
| `mfiv_daily.parquet` | step02 | 일별 MFIV² (장 마감 직전) |
| `futures_variance.parquet` | step03 | 선물 일별 RV, 점프 플래그 |
| `mfiv_variance.parquet` | step03 | MFIV 일별 RV, BPV, CV, JV, 점프 플래그 |
| `hawkes_lambda.parquet` | step04 | 일별 MFIV·Return 점프강도 λ_t |

### csv (최종 결과)

| 파일 | 생성 단계 | 내용 |
|------|-----------|------|
| `insample_{BNS/ABD/Common}.csv` | step05 | In-sample 회귀 계수, adj-R², RMSE |
| `insample_cj_{BNS/ABD/Common}.csv` | step05-1 | HAR-RV-CJ 확장모델 In-sample 결과 |
| `oos_{BNS/ABD/Common}.csv` | step05 | Rolling OOS RMSE, 계수, p-value |
| `oos_cj_{BNS/ABD/Common}.csv` | step05-1 | HAR-RV-CJ 확장모델 OOS 결과 |

## MFIV 산출 방법론

VKOSPI 방법론 준수 (KRX 「코스피 200 변동성지수 산출방법」 2024.04):

| 항목 | 구현 | 근거 |
|------|------|------|
| 가격 | 5분 bin 내 마지막 체결가 (약정가격) | VKOSPI §2.8 |
| K0 | F 이상이면서 가장 가까운 행사가격 | VKOSPI §2.5 |
| 선도지수 F | 선물가격 기준, \|C-P\| 최소인 행사가에서 산출 | VKOSPI §2.4 |
| Truncation | 연속 3개 0.01pt → 외가격 전부 절단 | VKOSPI §2.8 |
| Q(K0) | 콜·풋 평균가격 | VKOSPI §2.8 |
| 금리 | CD91일물, flat term structure | VKOSPI §2.3 |
| 만기 제외 | DTE ≤ 3일 → 차근월 사용 | 논문 §4 |
