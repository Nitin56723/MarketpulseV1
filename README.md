# MarketPulse 📈
### Event-Driven Financial Intelligence & Quantitative Data Platform for Indian IT Stocks

[![CI/CD Pipeline](https://github.com/nithinjohn/marketnews_bot/actions/workflows/ci.yml/badge.svg)](https://github.com/nithinjohn/marketnews_bot/actions)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-Multi--stage-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![Pandera](https://img.shields.io/badge/Data%20Contracts-Pandera-orange.svg)](https://pandera.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**MarketPulse** is an enterprise-grade, end-to-end financial data engineering, quantitative analytics, and event-study platform purpose-built for the **NSE NIFTY IT Universe**. It continuously ingests market data and corporate news disclosures, processes them across a Medallion Lakehouse architecture, enforces Pandera contract integrity and Kolmogorov-Smirnov drift detection, executes financial event studies ($AR, CAR, \alpha, \beta$), trains ML return probability models, and exposes results via **FastAPI**, an **AI Agent Model Context Protocol (MCP)** tool server, and an **interactive Streamlit dashboard**.

---

## 🏛️ Platform Architecture

```mermaid
flowchart TD
    subgraph S1["1. INGESTION TIER"]
        M1["Yahoo Finance API<br>(Daily OHLCV)"]
        N1["Corporate RSS Feeds<br>(BSE / NSE / FinMedia)"]
        ING["Ingestion Coordinator<br>(SHA-256 Deduplication & Entity Tagging)"]
        M1 --> ING
        N1 --> ING
    end

    subgraph S2["2. MEDALLION DATA LAKEHOUSE"]
        B1["Bronze Raw Landing<br>(data/bronze/*.json)"]
        VAL["Data Cleaning & Validation<br>(Rule Engine & Quarantine Isolation)"]
        SIL["Silver Certified Tier<br>(data/silver/*.parquet partitioned YYYY/MM)"]
        GLD["Gold Analytics Tier<br>(data/gold/daily_returns.parquet)"]
        ING --> B1
        B1 --> VAL
        VAL --> SIL
        SIL --> GLD
    end

    subgraph S3["3. ANALYTICAL WAREHOUSE"]
        STAR["Star Schema Warehouse<br>(PostgreSQL 16 / SQLite)<br>dim_company • dim_date • dim_source<br>fact_stock_prices • fact_news_articles<br>fact_company_events • fact_event_reactions"]
        SIL --> STAR
        GLD --> STAR
    end

    subgraph S4["4. QUANTITATIVE & ML ENGINE"]
        OLS["Market Model Estimator<br>(CAPM Alpha & Beta vs ^CNXIT)"]
        EVT["Event Study Engine<br>(Abnormal Returns AR & CAR [-2,+2])"]
        ML["ML Return Predictor<br>(Logistic Regression, Random Forest, GBDT)"]
        STAR --> OLS
        STAR --> EVT
        EVT --> ML
    end

    subgraph S5["5. OBSERVABILITY & QUALITY"]
        PND["Pandera Schema Contracts"]
        SLA["Freshness SLA Monitors"]
        KS["KS Distribution Drift Detector"]
        MON["Quality Monitor & Health Score (0-100%)"]
        STAR --> PND
        STAR --> SLA
        GLD --> KS
        PND --> MON
        SLA --> MON
        KS --> MON
    end

    subgraph S6["6. SERVING & INTERACTION"]
        API["FastAPI REST Backend<br>(OpenAPI / Swagger / ReDoc)"]
        MCP["Model Context Protocol (MCP)<br>(AI Agent Tool Server)"]
        UI["Streamlit Interactive Dashboard<br>(Plotly OHLCV, CAR, Betas, Simulator)"]
        STAR --> API
        ML --> API
        MON --> API
        API --> MCP
        STAR --> UI
        ML --> UI
        MON --> UI
    end
```

---

## 📊 Tracked Indian IT Universe

MarketPulse tracks the top constituents of the **NIFTY IT Index** against the benchmark:

| Company Name | NSE Symbol | yfinance Ticker | Sector |
|---|---|---|---|
| **Infosys Limited** | `INFY` | `INFY.NS` | Information Technology |
| **Tata Consultancy Services Limited** | `TCS` | `TCS.NS` | Information Technology |
| **Wipro Limited** | `WIPRO` | `WIPRO.NS` | Information Technology |
| **HCL Technologies Limited** | `HCLTECH` | `HCLTECH.NS` | Information Technology |
| **Tech Mahindra Limited** | `TECHM` | `TECHM.NS` | Information Technology |
| **LTIMindtree Limited** | `LTIM` | `LTIM.NS` | Information Technology |
| **Persistent Systems Limited** | `PERSISTENT` | `PERSISTENT.NS` | Information Technology |
| **NIFTY IT Benchmark Index** | `^CNXIT` | `^CNXIT` | Sector Benchmark Index |

---

## 🧩 12 Core Architecture Modules

| Module | Name | Key Functionality |
|---|---|---|
| **Module 1** | **Foundation & Configuration** | Centralized `Settings`, path management, deterministic logging, and environment parsing. |
| **Module 2** | **Data Ingestion Engine** | Market OHLCV price ingestion and RSS news ingestion with SHA-256 deduplication and Bronze landing. |
| **Module 3** | **Medallion Data Lake** | Multi-tier Parquet lakehouse: Bronze (raw JSON), Silver (typed/partitioned), and Gold (returns/metrics). |
| **Module 4** | **Cleaning & Validation** | Financial integrity invariants ($High \ge Low$, positive prices), entity extraction, outlier detection, and quarantine routing. |
| **Module 5** | **Star Schema Warehouse** | PostgreSQL/SQLite star schema with surrogate dimension keys, idempotent upserts, and analytical queries. |
| **Module 6** | **DAG Pipeline Runner** | Fault-tolerant Directed Acyclic Graph orchestration, linear backoff retries, fail-fast mechanics, and DB execution audit. |
| **Module 7** | **Quantitative Event Studies** | OLS CAPM Market Model calibration ($\alpha, \beta, R^2$), abnormal returns ($AR_{it}$), two-tailed $t$-tests, and $[-2,+2]$ window $CAR$. |
| **Module 8** | **Machine Learning Engine** | Supervised post-event return classification (Logistic Regression, Random Forest, Gradient Boosting), walk-forward validation, and champion predictor. |
| **Module 9** | **Data Quality Monitor** | Pandera schema validation, Ingestion latency freshness SLAs, Kolmogorov-Smirnov distribution drift detection, and health scoring. |
| **Module 10** | **FastAPI & MCP Server** | Asynchronous REST API (OpenAPI 3.1 Swagger/ReDoc) and Model Context Protocol (MCP) server for Claude/Cursor/Agent integration. |
| **Module 11** | **Interactive Streamlit UI** | 6-page interactive financial dashboard featuring Plotly candlesticks, cumulative abnormal return curves, beta risk gauges, and ML what-if simulator. |
| **Module 12** | **Docker & CI/CD Deployment** | Multi-stage unprivileged Docker build, multi-service Docker Compose orchestration (PostgreSQL + API + UI), and GitHub Actions CI workflow. |

---

## 🚀 Quickstart & Installation

### Option A: Local Virtual Environment

```bash
# 1. Clone repository
git clone https://github.com/nithinjohn/marketnews_bot.git
cd marketnews_bot

# 2. Create and activate virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Bootstrap environment and verify configuration
python -m marketpulse.main
```

### Option B: Docker Compose (Production Stack)

Start PostgreSQL 16, the FastAPI backend, and the Streamlit dashboard with a single command:

```bash
docker compose up -d --build
```

- **Streamlit Interactive UI**: [http://localhost:8501](http://localhost:8501)
- **FastAPI Interactive Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **FastAPI Alternative Docs**: [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **PostgreSQL Warehouse**: `localhost:5432` (`marketpulse_dw`)

---

## 💻 CLI Commands Reference

MarketPulse provides a unified command-line interface via `python -m marketpulse.main`:

```bash
# System verification
python -m marketpulse.main

# Ingestion
python -m marketpulse.main --ingest --source all --period 1mo
python -m marketpulse.main --ingest --source market --period 5d
python -m marketpulse.main --ingest --source news --only-tracked

# Medallion Lakehouse Promotion & Validation
python -m marketpulse.main --lake-promote
python -m marketpulse.main --lake-validate

# Processing, Validation & Quarantine Diagnostics
python -m marketpulse.main --process
python -m marketpulse.main --quarantine-stats

# Relational Warehouse Management
python -m marketpulse.main --warehouse-init
python -m marketpulse.main --warehouse-load
python -m marketpulse.main --warehouse-stats

# End-to-End Orchestrated DAG Pipeline
python -m marketpulse.main --run-pipeline
python -m marketpulse.main --run-pipeline --pipeline-stages ingest process storage warehouse analytics audit

# Quantitative Finance & Event Studies
python -m marketpulse.main --company-betas
python -m marketpulse.main --run-analytics

# Machine Learning Training & Inference
python -m marketpulse.main --train-models --bootstrap-scenarios
python -m marketpulse.main --predict-event --event-symbol INFY --event-category CONTRACTS --event-headline "Infosys signs multi-billion cloud contract"

# Automated Data Quality & Pandera Contracts Audit
python -m marketpulse.main --quality-check

# Serving & User Interfaces
python -m marketpulse.main --api --api-host 127.0.0.1 --api-port 8000
python -m marketpulse.main --dashboard --dashboard-host localhost --dashboard-port 8501
python -m marketpulse.main --mcp
```

---

## 🌐 REST API & MCP Server Reference

### REST Endpoints Summary

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness check with database ping and uptime timestamp. |
| `GET` | `/companies` | Returns universe companies with tickers, exchanges, and tracking status. |
| `GET` | `/companies/{symbol}` | Returns specific corporate metadata. |
| `GET` | `/prices/{symbol}` | Returns historical OHLCV records with optional date filters. |
| `GET` | `/prices/summary` | Analytical cross-table metrics across all IT companies. |
| `GET` | `/news` | Returns curated news articles with source names and event classifications. |
| `GET` | `/analytics/betas` | Returns calibrated CAPM Alpha, Beta, $R^2$, and volatility. |
| `GET` | `/analytics/event-reactions` | Returns corporate announcement reactions with $AR_0$ and $CAR$. |
| `POST` | `/ml/predict` | Runs inference on a hypothetical headline to predict return probabilities. |
| `GET` | `/quality/report` | Returns latest Pandera contract audit, freshness SLAs, and drift results. |

### Model Context Protocol (MCP) AI Tools

MarketPulse implements an MCP tool server (`python -m marketpulse.main --mcp`) exposing standard tools to AI agents:

1. `get_tracked_companies()`: Returns active Indian IT tickers and metadata.
2. `get_stock_prices(symbol, start_date, end_date, limit)`: Returns OHLCV records.
3. `run_event_study(symbol, event_date, headline, event_category)`: Computes $AR_0$ and $CAR[-2, +2]$.
4. `predict_return_probability(symbol, event_category, headline, momentum, volatility)`: Predicts post-announcement reaction.
5. `audit_data_quality()`: Evaluates platform health score, freshness SLAs, and schema drift.

---

## 🧪 Testing & Validation

MarketPulse maintains a comprehensive unit, integration, and regression test suite:

```bash
# Run entire test suite
pytest -v

# Run with execution durations
pytest -v --durations=10
```

All 68 tests validate:
- Ingestion parsers, content deduplication, and fallback generation.
- Data lake promotion, schema validation, and Parquet partitioning.
- Strict financial invariants and quarantine routing.
- Star schema seeding, upsert idempotency, and analytical queries.
- Directed Acyclic Graph retry backoff, telemetry recording, and fail-fast mechanics.
- OLS regression beta/alpha estimation and event study CAR accumulation.
- Machine learning model candidate ranking and serialization.
- Pandera contract enforcement, freshness SLAs, and KS drift detection.
- FastAPI endpoint responses, HTTP error codes, and MCP tool execution.
- Plotly chart generators and Streamlit cached data retrieval.

---

## ⚠️ Financial Research Disclaimer

> **IMPORTANT REGULATORY & RESEARCH NOTICE**:
> MarketPulse, its quantitative models, event study engines, abnormal return calculations, and machine learning estimators are developed strictly for **quantitative research, technological demonstration, and educational purposes**.
> 
> Nothing contained in this codebase, API responses, MCP agent tools, or Streamlit dashboard constitutes financial, investment, legal, or tax advice. Market investments in securities are subject to market risks. Historical statistical relationships, CAPM alphas/betas, and predictive model probabilities do not guarantee future returns. Always consult an authorized financial advisor before making investment decisions.

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
