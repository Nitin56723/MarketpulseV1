"""
Unit tests for Data Quality and Pipeline Monitoring (Module 9).
Tests Pandera schema enforcement, freshness SLA checks, drift detection, and full quality audits.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest

from marketpulse.quality.drift import DriftDetector
from marketpulse.quality.freshness import FreshnessMonitor
from marketpulse.quality.monitor import DataQualityMonitor
from marketpulse.quality.schemas import MarketDataSchema, NewsDataSchema
from marketpulse.warehouse.database import DatabaseManager
from marketpulse.warehouse.schema import Base, create_tables


def test_pandera_market_schema_valid() -> None:
    """Verifies that clean OHLCV financial data conforms to MarketDataSchema."""
    valid_df = pd.DataFrame({
        "symbol": ["INFY", "TCS"],
        "trading_date": ["2026-11-25", "2026-11-25"],
        "open": [1850.0, 4150.0],
        "high": [1865.0, 4180.0],
        "low": [1845.0, 4140.0],
        "close": [1860.0, 4175.0],
        "volume": [1200000, 850000],
    })
    validated = MarketDataSchema.validate(valid_df)
    assert not validated.empty


def test_pandera_market_schema_fatal_invariants() -> None:
    """Verifies that invalid financial records (e.g. High < Low or negative price) fail validation."""
    invalid_df = pd.DataFrame({
        "symbol": ["INFY"],
        "trading_date": ["2026-11-25"],
        "open": [1850.0],
        "high": [1800.0],  # Invalid: High < Low
        "low": [1845.0],
        "close": [1830.0],
        "volume": [-500],  # Invalid: negative volume
    })
    with pytest.raises(pa.errors.SchemaErrors):
        MarketDataSchema.validate(invalid_df, lazy=True)


def test_pandera_news_schema_valid_and_invalid() -> None:
    """Verifies NewsDataSchema rules on URLs and event categories."""
    valid_news = pd.DataFrame({
        "content_hash": ["a" * 32],
        "title": ["Infosys signs strategic multi-year cloud contract with Daimler"],
        "article_url": ["https://example.com/article/123"],
        "source": ["Economic Times"],
        "event_category": ["CONTRACTS"],
    })
    validated = NewsDataSchema.validate(valid_news)
    assert not validated.empty

    invalid_news = pd.DataFrame({
        "content_hash": ["short"],  # Too short
        "title": ["Hi"],             # Too short
        "article_url": ["not_a_url"], # Doesn't start with http
        "source": ["ET"],
        "event_category": ["UNSUPPORTED_CAT"],  # Not in allowed list
    })
    with pytest.raises(pa.errors.SchemaErrors):
        NewsDataSchema.validate(invalid_news, lazy=True)


def test_distribution_drift_ks_test() -> None:
    """Verifies Kolmogorov-Smirnov distribution drift detection."""
    detector = DriftDetector(significance_level=0.05)
    rng = np.random.RandomState(42)

    # Identical underlying distributions (No Drift)
    ref_data = rng.normal(0.001, 0.015, 200)
    curr_data_stable = rng.normal(0.001, 0.015, 200)

    res_stable = detector.detect_distribution_drift(ref_data, curr_data_stable)
    assert res_stable.is_drifted is False
    assert res_stable.p_value > 0.05

    # Drastically shifted distribution (Severe Drift)
    curr_data_shifted = rng.normal(0.08, 0.05, 200)
    res_drifted = detector.detect_distribution_drift(ref_data, curr_data_shifted)
    assert res_drifted.is_drifted is True
    assert res_drifted.p_value < 0.05


def test_schema_drift_detector() -> None:
    """Verifies schema drift detection for missing columns and type changes."""
    detector = DriftDetector()
    expected = {"symbol": "str", "close": "float", "volume": "int"}

    df_ok = pd.DataFrame({"symbol": ["INFY"], "close": [1850.5], "volume": [1000]})
    res_ok = detector.detect_schema_drift(df_ok, expected)
    assert res_ok.has_drift is False
    assert len(res_ok.missing_columns) == 0

    df_drift = pd.DataFrame({"symbol": ["INFY"], "volume": [1000]})  # Missing 'close'
    res_drift = detector.detect_schema_drift(df_drift, expected)
    assert res_drift.has_drift is True
    assert "close" in res_drift.missing_columns


def test_data_quality_monitor_end_to_end() -> None:
    """Verifies full execution of DataQualityMonitor and report file generation."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        db_path = tmp_path / "test_quality.db"
        test_db = DatabaseManager(database_url=f"sqlite:///{db_path}")
        create_tables(test_db.engine)

        reports_dir = tmp_path / "reports"
        monitor = DataQualityMonitor(db_manager=test_db, reports_dir=reports_dir)

        report = monitor.run_full_quality_audit()

        assert 0.0 <= report.quality_score <= 100.0
        assert report.overall_status in ["PASS", "WARNING", "FAIL"]
        assert (reports_dir / "latest_quality_report.json").exists()

        test_db.engine.dispose()
