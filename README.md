# MarketPulse 📈

**Event-Driven Financial Data Platform for Indian IT Stocks**

MarketPulse is an end-to-end financial data engineering, analytics, and event-study platform focused on the Indian Information Technology (IT) sector. It automates financial market data and news ingestion, transforms raw data across Bronze/Silver/Gold data lake layers, loads an analytical PostgreSQL warehouse, conducts financial event studies, trains predictive machine learning models, and serves insights via FastAPI and an interactive Streamlit dashboard.

---

## Architecture Overview

```
DATA SOURCES (APIs & RSS Feeds)
    │
    ▼
DATA INGESTION (Module 2: Market & News Ingestion)
    │
    ▼
BRONZE LAYER (Module 3: Raw Landing JSON Lake)
    ├── data/raw/market_data/ (or data/bronze/market_data/)
    └── data/raw/news/        (or data/bronze/news/)
    │
    ▼
DATA PROCESSING & VALIDATION (Module 4: Cleaning, Validation & Quarantine)
    ├── Financial Validation Rules (High >= Low, High >= Open/Close, Positive Prices)
    ├── Text Cleaning & Canonical Entity Normalization
    ├── Statistical Outlier Detection (Z-Score & IQR)
    └── data/quarantine/ (Isolated invalid records with audit trails)
    │
    ▼
SILVER LAYER (Module 3 & 4: Certified Partitioned Parquet Lake)
    ├── data/silver/stock_prices/year=YYYY/month=MM/
    └── data/silver/news_articles/year=YYYY/month=MM/
    │
    ▼
GOLD LAYER (Module 3 & 4: Analytics-Ready Parquet Lake)
    ├── data/gold/daily_returns/daily_returns.parquet
    └── data/gold/company_metrics/company_metrics.parquet
    │
    ▼
POSTGRESQL DATA WAREHOUSE (Star Schema)
    │
    ├──────────────────────────┐
    ▼                          ▼
FINANCIAL ANALYTICS      MACHINE LEARNING
    │                          │
    └──────────┬───────────────┘
               ▼
        FASTAPI BACKEND
               │
               ▼
      STREAMLIT DASHBOARD
```

---

## Tracked Assets

MarketPulse initially tracks key Indian IT giants and the sector benchmark:

| Company | NSE Symbol | Sector |
|---|---|---|
| Infosys Limited | `INFY` | Information Technology |
| Tata Consultancy Services Limited | `TCS` | Information Technology |
| Wipro Limited | `WIPRO` | Information Technology |
| HCL Technologies Limited | `HCLTECH` | Information Technology |
| Tech Mahindra Limited | `TECHM` | Information Technology |
| LTIMindtree Limited | `LTIM` | Information Technology |
| Persistent Systems Limited | `PERSISTENT` | Information Technology |
| **Benchmark**: NIFTY IT Index | `^CNXIT` | Sector Benchmark |

---

## Project Structure

```text
marketpulse/
├── src/
│   └── marketpulse/
│       ├── __init__.py        # Package version and metadata
│       ├── config.py          # Centralized configuration, Medallion paths & logging
│       ├── main.py            # CLI entry point, ingestion, lake & processing triggers
│       ├── ingestion/         # [Module 2] Data Ingestion Engine
│       │   ├── __init__.py    # Ingestion exports
│       │   ├── base.py        # BaseCollector, CollectorResult envelope & Bronze writer
│       │   ├── market_data.py # OHLCV prices collector (live + deterministic fallback)
│       │   ├── news_data.py   # RSS news collector, SHA-256 deduplication & entity tagging
│       │   └── ingestion_runner.py # Ingestion pipeline coordinator & audit logging
│       ├── storage/           # [Module 3] Medallion Data Lake Engine
│       │   ├── __init__.py    # Storage exports
│       │   └── data_lake.py   # DataLake manager (Bronze -> Silver -> Gold promotion & validation)
│       └── processing/        # [Module 4] Data Cleaning & Transformation Engine
│           ├── __init__.py    # Processing exports
│           ├── cleaning.py    # Text, date, timestamp, and company entity normalization
│           ├── validation.py  # Financial integrity rules, fatal constraints vs non-fatal anomalies
│           ├── quarantine.py  # Rejected record quarantine manager and audit reports
│           ├── enrichment.py  # Return metrics, spreads, Z-score and IQR outlier detection
│           └── processing_pipeline.py # End-to-end cleaning, validation, and Silver generation
│
├── tests/
│   ├── __init__.py            # Test package root
│   ├── test_config.py         # Unit tests for settings, paths, and logging
│   ├── test_ingestion.py      # Unit tests for collectors, parsing, and deduplication
│   ├── test_storage.py        # Unit tests for Parquet transformations & validation
│   └── test_processing.py     # Unit tests for cleaning, rules, quarantine, and enrichment
│
├── data/
│   ├── raw/ (or bronze/)      # Raw Bronze landing area (unaltered JSON)
│   │   ├── market_data/       # Raw JSON payloads: market_data_<timestamp>_<id>.json
│   │   └── news/              # Raw JSON payloads: news_data_<timestamp>_<id>.json
│   ├── quarantine/            # Rejected records audit store
│   │   ├── market_data/       # Corrupt market payloads with violation reasons
│   │   └── news/              # Corrupt news payloads with violation reasons
│   ├── silver/                # Cleaned, strongly typed Parquet datasets
│   │   ├── stock_prices/      # Partitioned by year=YYYY/month=MM/
│   │   └── news_articles/     # Partitioned by year=YYYY/month=MM/
│   └── gold/                  # Analytics-ready Parquet datasets
│       ├── daily_returns/     # Daily pct return, log return, 5d volatility, volume MA
│       └── company_metrics/   # Aggregated company news volume & event distribution
│
├── docs/                      # Technical documentation and architecture designs
├── logs/                      # Application runtime logs (marketpulse.log)
├── .env.example               # Template environment configuration
├── .gitignore                 # Git ignore rules (secrets, venvs, data, logs)
├── README.md                  # Comprehensive project documentation
└── requirements.txt           # Project dependencies (requests, yfinance, feedparser, pyarrow)
```

---

## Getting Started

### 1. Prerequisites
- Python 3.11+ (Python 3.12 or 3.13 recommended)
- Git

### 2. Setup Virtual Environment
```bash
# Windows
python -m venv .venv
.\.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
# Windows PowerShell
Copy-Item .env.example .env

# Linux / macOS
cp .env.example .env
```

### 5. Check System Readiness
```bash
$env:PYTHONPATH="src"
python src/marketpulse/main.py
```

### 6. Run Automated Ingestion Pipelines (Module 2)
```bash
# Ingest both market prices and latest financial news into Bronze layer
$env:PYTHONPATH="src"
python src/marketpulse/main.py --ingest --period 5d
```

### 7. Run Data Cleaning, Validation & Enrichment (Module 4)
Executes the transformation pipeline: cleans text, enforces financial rules, routes corrupt records to quarantine, enriches returns/spreads, and updates Silver and Gold Parquet layers:
```bash
$env:PYTHONPATH="src"
python src/marketpulse/main.py --process
```

### 8. View Quarantine Audit Stats (Module 4)
Inspect records rejected by fatal validation rules:
```bash
$env:PYTHONPATH="src"
python src/marketpulse/main.py --quarantine-stats
```

### 9. Inspect & Validate Data Lake Health (Module 3)
Audit file counts, record counts, and partition structures across all tiers:
```bash
$env:PYTHONPATH="src"
python src/marketpulse/main.py --lake-validate
```

### 10. Run Automated Tests
Execute the complete test suite (23 unit tests):
```bash
$env:PYTHONPATH="src"
pytest -v
```
