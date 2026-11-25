# MarketPulse 📈

**Event-Driven Financial Data Platform for Indian IT Stocks**

MarketPulse is an end-to-end financial data engineering, analytics, and event-study platform focused on the Indian Information Technology (IT) sector. It automates financial market data and news ingestion, transforms raw data across Bronze/Silver/Gold data lake layers, loads an analytical PostgreSQL warehouse, conducts financial event studies, trains predictive machine learning models, and serves insights via FastAPI and an interactive Streamlit dashboard.

---

## Architecture Overview

```
DATA SOURCES (APIs & RSS Feeds)
    │
    ▼
DATA INGESTION
    │
    ▼
BRONZE LAYER (Raw JSON / Unaltered)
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

| Company | NSE Symbol |
|---|---|
| Infosys Limited | `INFY` |
| Tata Consultancy Services Limited | `TCS` |
| Wipro Limited | `WIPRO` |
| HCL Technologies Limited | `HCLTECH` |
| Tech Mahindra Limited | `TECHM` |
| LTIMindtree Limited | `LTIM` |
| Persistent Systems Limited | `PERSISTENT` |
| **Benchmark**: NIFTY IT Index | `^CNXIT` |

---

## Project Structure (Module 1 Foundation)

```text
marketpulse/
├── src/
│   └── marketpulse/
│       ├── __init__.py        # Package version and metadata
│       ├── config.py          # Centralized configuration, environment variables, and logging
│       └── main.py            # CLI entry point and bootstrap check
├── tests/
│   ├── __init__.py            # Test package root
│   └── test_config.py         # Unit tests for settings, paths, and logging
├── data/
│   ├── raw/                   # Raw data ingestion lake (Bronze layer)
│   └── processed/             # Cleaned datasets (Silver/Gold layers)
├── docs/                      # Technical documentation and architecture designs
├── logs/                      # Application runtime logs (marketpulse.log)
├── .env.example               # Template environment configuration
├── .gitignore                 # Git ignore rules (secrets, venvs, data, logs)
├── README.md                  # Project documentation
└── requirements.txt           # Core project dependencies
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

### 5. Run the Application
Execute the bootstrap check from the project root:
```bash
# Ensure PYTHONPATH includes src
$env:PYTHONPATH="src"
python src/marketpulse/main.py
```

### 6. Run Automated Tests
```bash
$env:PYTHONPATH="src"
pytest
```
