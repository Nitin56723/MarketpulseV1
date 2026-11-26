"""
Unit tests for MarketPulse data cleaning, validation, quarantine, and enrichment.
"""

from pathlib import Path
import pandas as pd
import pytest

from marketpulse.processing.cleaning import (
    clean_text_field,
    normalize_date,
    normalize_timestamp_utc,
    normalize_company_name,
    deduplicate_records,
)
from marketpulse.processing.validation import (
    validate_market_record,
    validate_news_record,
    validate_market_batch,
    validate_news_batch,
)
from marketpulse.processing.quarantine import QuarantineManager
from marketpulse.processing.enrichment import enrich_market_data, enrich_news_data
from marketpulse.processing.processing_pipeline import ProcessingPipeline


def test_clean_text_field() -> None:
    """Verify HTML stripping, entity decoding, and whitespace normalization."""
    raw = "<p>Infosys &amp; TCS <b>announce</b> partnerships.\x00</p>"
    expected = "Infosys & TCS announce partnerships."
    assert clean_text_field(raw) == expected
    assert clean_text_field(None) == ""


def test_normalize_date() -> None:
    """Verify date formatting and error handling."""
    assert normalize_date("2026-11-25") == "2026-11-25"
    assert normalize_date("2026/11/25") == "2026-11-25"
    with pytest.raises(ValueError):
        normalize_date("invalid-date-format")
    with pytest.raises(ValueError):
        normalize_date(None)


def test_normalize_company_name() -> None:
    """Verify company and executive alias entity resolution."""
    assert normalize_company_name("Salil Parekh announced quarterly results.") == "INFY"
    assert normalize_company_name("Tata Consultancy Services wins deal.") == "TCS"
    assert normalize_company_name("Persistent Systems digital services.") == "PERSISTENT"
    assert normalize_company_name("Government of India infrastructure update.") is None


def test_market_validation_fatal_rules() -> None:
    """Verify that impossible financial values are caught as fatal violations."""
    # 1. Valid record
    valid = {
        "symbol": "INFY",
        "trading_date": "2026-11-25",
        "open": 1800.0,
        "high": 1850.0,
        "low": 1790.0,
        "close": 1820.0,
        "volume": 1000000,
        "exchange": "NSE",
    }
    violations = validate_market_record(valid)
    assert len([v for v in violations if v.is_fatal]) == 0

    # 2. Negative price
    bad_price = valid.copy()
    bad_price["close"] = -10.0
    v = validate_market_record(bad_price)
    assert any(vi.rule_name == "non_positive_close" and vi.is_fatal for vi in v)

    # 3. High below Low
    bad_high_low = valid.copy()
    bad_high_low["high"] = 1750.0
    bad_high_low["low"] = 1850.0
    v = validate_market_record(bad_high_low)
    assert any(vi.rule_name == "high_below_low" and vi.is_fatal for vi in v)

    # 4. Negative volume
    bad_vol = valid.copy()
    bad_vol["volume"] = -500
    v = validate_market_record(bad_vol)
    assert any(vi.rule_name == "negative_volume" and vi.is_fatal for vi in v)


def test_market_validation_anomalies() -> None:
    """Verify that unusual observations are flagged as anomalies without being discarded."""
    record = {
        "symbol": "INFY",
        "trading_date": "2026-11-25",
        "open": 1800.0,
        "high": 2400.0,  # ~33% swing
        "low": 1790.0,
        "close": 1820.0,
        "volume": 0,     # Zero volume on equity
        "exchange": "NSE",
    }
    violations = validate_market_record(record)
    fatal = [v for v in violations if v.is_fatal]
    anomalies = [v for v in violations if not v.is_fatal]

    assert len(fatal) == 0  # Not fatal!
    assert len(anomalies) >= 2  # Extreme swing and zero equity volume flagged
    rules = [a.rule_name for a in anomalies]
    assert "extreme_intraday_swing" in rules
    assert "zero_equity_volume" in rules


def test_news_validation_rules() -> None:
    """Verify news attribute consistency rules."""
    valid_news = {
        "title": "Infosys Reports Strong Q3 Revenue Growth",
        "article_url": "https://economictimes.indiatimes.com/tech/infy-q3",
        "content_hash": "a" * 64,
    }
    assert len(validate_news_record(valid_news)) == 0

    bad_title = valid_news.copy()
    bad_title["title"] = "Hi"
    assert any(v.rule_name == "empty_or_short_title" for v in validate_news_record(bad_title))

    bad_url = valid_news.copy()
    bad_url["article_url"] = "not_a_valid_url"
    assert any(v.rule_name == "malformed_url" for v in validate_news_record(bad_url))

    bad_hash = valid_news.copy()
    bad_hash["content_hash"] = "short-hash"
    assert any(v.rule_name == "invalid_content_hash" for v in validate_news_record(bad_hash))


def test_quarantine_routing_and_stats(tmp_path: Path) -> None:
    """Verify that rejected records route to quarantine storage and populate audit statistics."""
    qm = QuarantineManager(
        quarantine_market_dir=tmp_path / "quarantine" / "market_data",
        quarantine_news_dir=tmp_path / "quarantine" / "news",
    )

    batch = [
        {
            "symbol": "INFY",
            "trading_date": "2026-11-25",
            "open": 1800.0,
            "high": 1850.0,
            "low": 1790.0,
            "close": 1820.0,
            "volume": 1000000,
        },
        # Corrupt record with High < Low
        {
            "symbol": "TCS",
            "trading_date": "2026-11-25",
            "open": 4000.0,
            "high": 3900.0,  # Corrupt
            "low": 4100.0,
            "close": 4050.0,
            "volume": 500000,
        },
    ]

    val_res = validate_market_batch(batch)
    assert val_res.valid_count == 1
    assert val_res.quarantined_count == 1

    audit_path = qm.quarantine_records("market_data", val_res.quarantined_records, run_id="test-run")
    assert audit_path is not None
    assert audit_path.exists()

    stats = qm.get_quarantine_stats()
    assert stats["market_data"]["total_quarantined"] == 1
    assert "high_below_low" in stats["market_data"]["reasons"]


def test_enrichment_and_outlier_detection() -> None:
    """Verify financial feature enrichment and statistical outlier calculations."""
    df = pd.DataFrame({
        "symbol": ["INFY"] * 6,
        "trading_date": ["2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20", "2026-11-21", "2026-11-24"],
        "open": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        "high": [105.0, 104.0, 103.0, 102.0, 105.0, 160.0],  # Last day has massive spike
        "low": [98.0, 99.0, 99.0, 99.0, 98.0, 99.0],
        "close": [100.0, 101.0, 100.5, 101.2, 100.8, 150.0],  # +48% return spike
        "volume": [1000] * 6,
    })

    enriched = enrich_market_data(df)
    assert "day_of_week" in enriched.columns
    assert "intraday_return" in enriched.columns
    assert "price_spread" in enriched.columns
    assert "is_return_outlier" in enriched.columns

    # The 6th row (+48% spike) should trigger outlier detection
    last_row = enriched.iloc[-1]
    assert bool(last_row["is_return_outlier"]) is True
    assert bool(last_row["is_iqr_outlier"]) is True
