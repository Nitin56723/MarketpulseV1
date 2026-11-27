"""
Data retrieval service layer for the MarketPulse Streamlit dashboard.
Encapsulates SQL queries and analytics calls with caching.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, Dict, List, Optional
import pandas as pd
import streamlit as st

from marketpulse.analytics.service import AnalyticsService
from marketpulse.config import Settings
from marketpulse.ml.predictor import ReturnPredictor
from marketpulse.quality.monitor import DataQualityMonitor
from marketpulse.warehouse.database import DatabaseManager, get_database_manager
from marketpulse.warehouse.queries import WarehouseQueries

logger = logging.getLogger(__name__)


@st.cache_data(ttl=60)
def fetch_warehouse_kpis() -> Dict[str, Any]:
    """Fetches high-level summary KPIs for the platform overview."""
    db = get_database_manager()
    queries = WarehouseQueries(db)
    stats = queries.get_warehouse_stats()
    return stats


@st.cache_data(ttl=60)
def fetch_company_summary() -> pd.DataFrame:
    """Fetches cross-table performance summary across all tracked IT companies."""
    db = get_database_manager()
    queries = WarehouseQueries(db)
    return queries.get_company_performance_summary()


@st.cache_data(ttl=60)
def fetch_stock_history(symbol: str, limit: int = 365) -> pd.DataFrame:
    """Fetches historical OHLCV price history for a given ticker."""
    db = get_database_manager()
    queries = WarehouseQueries(db)
    return queries.get_stock_price_history(symbol=symbol, limit=limit)


@st.cache_data(ttl=60)
def fetch_recent_news(limit: int = 100) -> pd.DataFrame:
    """Fetches recent news articles with source names and event classifications."""
    db = get_database_manager()
    queries = WarehouseQueries(db)
    return queries.get_recent_news_with_events(limit=limit)


@st.cache_data(ttl=120)
def fetch_company_betas() -> pd.DataFrame:
    """Estimates or retrieves Alpha and Beta parameters relative to NIFTY IT."""
    service = AnalyticsService()
    betas = service.calculate_all_betas()
    records = [dataclasses.asdict(b) for b in betas]
    return pd.DataFrame(records)


@st.cache_data(ttl=60)
def fetch_event_reactions() -> pd.DataFrame:
    """Fetches corporate event reactions including abnormal returns and CAR."""
    service = AnalyticsService()
    return service.get_event_reactions_dataframe()


@st.cache_data(ttl=120)
def fetch_quality_report() -> Dict[str, Any]:
    """Executes or loads comprehensive data quality and SLA audit."""
    monitor = DataQualityMonitor()
    report = monitor.run_full_quality_audit()
    return report.to_dict()


def predict_event_probability(
    symbol: str,
    event_category: str,
    headline: str,
    pre_event_momentum: float = 0.0,
    pre_event_volatility: float = 0.015,
) -> Dict[str, Any]:
    """Runs ML inference on a hypothetical or new corporate announcement."""
    predictor = ReturnPredictor()
    return predictor.predict_probability(
        symbol=symbol,
        event_category=event_category,
        headline=headline,
        pre_event_momentum=pre_event_momentum,
        pre_event_volatility=pre_event_volatility,
    )
