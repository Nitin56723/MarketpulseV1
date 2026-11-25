"""
Unit tests for MarketPulse data ingestion collectors and Bronze layer persistence.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import pandas as pd
import pytest

from marketpulse.ingestion.base import BaseCollector, CollectorResult
from marketpulse.ingestion.market_data import MarketDataCollector
from marketpulse.ingestion.news_data import NewsCollector


def test_yf_symbol_mapping() -> None:
    """Verify symbol translation to Yahoo Finance ticker representation."""
    assert MarketDataCollector.to_yf_symbol("INFY") == "INFY.NS"
    assert MarketDataCollector.to_yf_symbol("tcs") == "TCS.NS"
    assert MarketDataCollector.to_yf_symbol("^CNXIT") == "^CNXIT"
    assert MarketDataCollector.to_yf_symbol("WIPRO.NS") == "WIPRO.NS"
    assert MarketDataCollector.to_yf_symbol("500209.BO") == "500209.BO"


def test_clean_html() -> None:
    """Verify HTML stripping and entity unescaping."""
    raw = "<p>Infosys announced a <b>new digital platform</b> &amp; cloud services.</p>"
    expected = "Infosys announced a new digital platform & cloud services."
    assert NewsCollector.clean_html(raw) == expected

    with_scripts = "<script>alert('test')</script><div>Content here</div>"
    assert NewsCollector.clean_html(with_scripts) == "Content here"
    assert NewsCollector.clean_html(None) == ""


def test_generate_content_hash() -> None:
    """Verify deterministic hash generation for deduplication."""
    title = "TCS Bags Mega $1B Deal"
    url = "https://economictimes.indiatimes.com/tech/tcs-deal"

    hash1 = NewsCollector.generate_content_hash(title, url)
    hash2 = NewsCollector.generate_content_hash("  tcs bags mega $1b deal  ", url)
    assert len(hash1) == 64
    assert hash1 == hash2  # Case & whitespace invariant

    diff_hash = NewsCollector.generate_content_hash(title, "https://different.com/news")
    assert hash1 != diff_hash


def test_associate_companies() -> None:
    """Verify accurate association of article text with tracked IT stocks."""
    collector = NewsCollector()

    text1 = "Infosys and Salil Parekh unveil generative AI roadmap."
    assert collector.associate_companies(text1) == ["INFY"]

    text2 = "TCS and Wipro witness strong demand in European banking sector."
    assert collector.associate_companies(text2) == ["TCS", "WIPRO"]

    text3 = "Persistent Systems signs multi-year digital engineering agreement."
    assert collector.associate_companies(text3) == ["PERSISTENT"]

    text4 = "Reserve Bank of India maintains benchmark repo rate at 6.5%."
    assert collector.associate_companies(text4) == []


def test_classify_event() -> None:
    """Verify rule-based event classification for financial announcements."""
    collector = NewsCollector()

    assert collector.classify_event("Infosys reports Q3 net profit jump of 10%") == "EARNINGS"
    assert collector.classify_event("TCS bags $500 million contract from UK retailer") == "CONTRACTS"
    assert collector.classify_event("HCLTech completes acquisition of German engineering firm") == "M_AND_A"
    assert collector.classify_event("Wipro board approves interim dividend of Rs 5") == "DIVIDENDS_BUYBACKS"
    assert collector.classify_event("Tech Mahindra appoints new CEO and managing director") == "MANAGEMENT"
    assert collector.classify_event("Indian IT stocks trade flat in morning session") == "GENERAL"


def test_save_bronze_layer(tmp_path: Path) -> None:
    """Verify raw JSON file creation in the Bronze data lake layer."""
    result = CollectorResult(
        collector_name="test_collector",
        status="SUCCESS",
        records_count=2,
        data=[
            {"symbol": "INFY", "close": 1850.5},
            {"symbol": "TCS", "close": 4120.0},
        ],
        metadata={"source": "unit_test"},
    )
    result.mark_completed()

    collector = MarketDataCollector()
    saved_path = collector.save_bronze(result=result, target_dir=tmp_path)

    assert saved_path.exists()
    assert saved_path.suffix == ".json"

    # Validate JSON payload integrity
    content = json.loads(saved_path.read_text(encoding="utf-8"))
    assert content["collector_name"] == "test_collector"
    assert content["status"] == "SUCCESS"
    assert content["records_count"] == 2
    assert len(content["data"]) == 2
    assert content["data"][0]["symbol"] == "INFY"


@patch("marketpulse.ingestion.market_data.yf.Ticker")
def test_market_collector_mocked(mock_ticker_cls: MagicMock) -> None:
    """Verify MarketDataCollector parsing logic using mocked yfinance data."""
    mock_ticker = MagicMock()
    # Mock history dataframe
    sample_data = {
        "Open": [1800.0],
        "High": [1820.0],
        "Low": [1795.0],
        "Close": [1815.0],
        "Adj Close": [1810.0],
        "Volume": [2500000],
    }
    index = pd.to_datetime(["2026-03-01"])
    mock_df = pd.DataFrame(sample_data, index=index)
    mock_ticker.history.return_value = mock_df
    mock_ticker_cls.return_value = mock_ticker

    collector = MarketDataCollector(symbols=["INFY"], benchmark_symbol="^CNXIT")
    result = collector.collect(period="5d", include_benchmark=False)

    assert result.status == "SUCCESS"
    assert result.records_count == 1
    record = result.data[0]
    assert record["symbol"] == "INFY"
    assert record["exchange"] == "NSE"
    assert record["close"] == 1815.0
    assert record["adjusted_close"] == 1810.0
    assert record["volume"] == 2500000


def test_market_collector_fallback() -> None:
    """Verify MarketDataCollector synthetic fallback behavior when external API fails."""
    collector = MarketDataCollector(
        symbols=["INFY"],
        benchmark_symbol="^CNXIT",
        max_retries=1,
        fallback_to_synthetic=True,
    )
    # With invalid ticker, it will trigger the synthetic fallback
    with patch.object(collector, "_fetch_ticker_history", side_effect=Exception("Connection refused")):
        result = collector.collect(period="5d", include_benchmark=False)

    assert result.status in ("PARTIAL", "SUCCESS")
    assert result.records_count == 5
    assert result.data[0]["symbol"] == "INFY"
    assert result.data[0]["is_synthetic"] is True
    assert result.data[0]["source"] == "synthetic_fallback"
