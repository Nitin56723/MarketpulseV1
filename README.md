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
BRONZE LAYER (Raw JSON / Unaltered Landing Storage)
    │
    ▼
SILVER LAYER (Cleaned & Validated Parquet)
    │
    ▼
GOLD LAYER (Analytics-Ready Parquet)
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
│       ├── config.py          # Centralized configuration, RSS feeds, company mappings & logging
│       ├── main.py            # CLI entry point, system check & ingestion triggers
│       └── ingestion/         # [Module 2] Data Ingestion Engine
│           ├── __init__.py    # Ingestion exports
│           ├── base.py        # BaseCollector, CollectorResult envelope & Bronze writer
│           ├── market_data.py # OHLCV prices collector (live + deterministic fallback)
│           ├── news_data.py   # RSS news collector, SHA-256 deduplication & entity tagging
│           └── ingestion_runner.py # Pipeline coordinator & audit logging
│
├── tests/
│   ├── __init__.py            # Test package root
│   ├── test_config.py         # Unit tests for settings, paths, and logging
│   └── test_ingestion.py      # Unit tests for collectors, parsing, deduplication, and Bronze layer
│
├── data/
│   ├── raw/                   # Raw landing area (Bronze layer, ignored by Git)
│   │   ├── market_data/       # Raw JSON payloads: market_data_<timestamp>_<id>.json
│   │   └── news/              # Raw JSON payloads: news_data_<timestamp>_<id>.json
│   └── processed/             # Cleaned datasets (Silver/Gold layers)
│
├── docs/                      # Technical documentation and architecture designs
├── logs/                      # Application runtime logs (marketpulse.log)
├── .env.example               # Template environment configuration
├── .gitignore                 # Git ignore rules (secrets, venvs, data, logs)
├── README.md                  # Comprehensive project documentation
└── requirements.txt           # Project dependencies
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

### 6. Run Automated Ingestion Pipelines

Trigger the ingestion collectors directly via the CLI:

```bash
# Ingest both market data (last 5 trading days) and latest financial news
$env:PYTHONPATH="src"
python src/marketpulse/main.py --ingest --period 5d

# Ingest only news from RSS feeds
python src/marketpulse/main.py --ingest --source news

# Ingest only market data for the last month
python src/marketpulse/main.py --ingest --source market --period 1mo

# Ingest news matching ONLY tracked Indian IT stocks
python src/marketpulse/main.py --ingest --source news --only-tracked
```

All raw collected payloads are automatically archived into the **Bronze Layer** (`data/raw/market_data/` and `data/raw/news/`) with ISO 8601 timestamps and run IDs.

### 7. Run Automated Tests
```bash
$env:PYTHONPATH="src"
pytest -v
```
