"""
Unit tests for MarketPulse Medallion Data Lake storage and Parquet transformations.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import pandas as pd
import pytest

from marketpulse.storage.data_lake import DataLake


@pytest.fixture
def isolated_lake(tmp_path: Path) -> DataLake:
    """Creates a DataLake instance isolated in a temporary directory."""
    return DataLake(
        bronze_market_dir=tmp_path / "bronze" / "market_data",
        bronze_news_dir=tmp_path / "bronze" / "news",
        silver_market_dir=tmp_path / "silver" / "stock_prices",
        silver_news_dir=tmp_path / "silver" / "news_articles",
        gold_returns_dir=tmp_path / "gold" / "daily_returns",
        gold_metrics_dir=tmp_path / "gold" / "company_metrics",
    )


def test_market_promotion_and_partitioning(isolated_lake: DataLake) -> None:
    """Verify Bronze market JSON promotion to Silver partitioned Parquet."""
    lake = isolated_lake

    # Create sample Bronze market file
    raw_data = {
        "collector_name": "market_data",
        "status": "SUCCESS",
        "run_id": "test-run-123",
        "data": [
            {
                "symbol": "INFY",
                "trading_date": "2026-11-20",
                "open": 1800.0,
                "high": 1820.0,
                "low": 1790.0,
                "close": 1810.0,
                "adjusted_close": 1810.0,
                "volume": 2000000,
                "is_synthetic": True,
            },
            {
                "symbol": "INFY",
                "trading_date": "2026-11-21",
                "open": 1810.0,
                "high": 1835.0,
                "low": 1805.0,
                "close": 1830.0,
                "adjusted_close": 1830.0,
                "volume": 2200000,
                "is_synthetic": True,
            },
            # Duplicate record (same symbol & date, should be deduplicated)
            {
                "symbol": "INFY",
                "trading_date": "2026-11-21",
                "open": 1810.0,
                "high": 1835.0,
                "low": 1805.0,
                "close": 1832.0,  # Newer updated close
                "adjusted_close": 1832.0,
                "volume": 2250000,
                "is_synthetic": True,
            },
        ],
    }
    bronze_file = lake.bronze_market_dir / "market_data_test.json"
    bronze_file.write_text(json.dumps(raw_data), encoding="utf-8")

    written = lake.promote_bronze_to_silver_market()
    assert written == 2  # 3 records minus 1 duplicate = 2 clean records

    # Verify Parquet dataset structure with year/month partitions
    partition_dirs = list(lake.silver_market_dir.glob("year=2026/month=11"))
    assert len(partition_dirs) == 1

    # Read back through DataLake reader
    df = lake.read_silver_market(symbol="INFY")
    assert len(df) == 2
    assert "close" in df.columns
    # Check that latest duplicate was preserved
    nov21_record = df[df["trading_date"] == "2026-11-21"].iloc[0]
    assert nov21_record["close"] == 1832.0


def test_news_promotion_and_deduplication(isolated_lake: DataLake) -> None:
    """Verify Bronze news JSON promotion to Silver partitioned Parquet."""
    lake = isolated_lake

    raw_news = {
        "collector_name": "news_data",
        "status": "SUCCESS",
        "data": [
            {
                "content_hash": "hash-abc-1",
                "title": "Infosys Signs Cloud Deal",
                "description": "Infosys inks major cloud migration contract.",
                "article_url": "https://news.com/infy-deal",
                "source": "ET Tech",
                "source_domain": "economictimes.indiatimes.com",
                "published_at": "2026-11-20T10:00:00+00:00",
                "associated_companies": ["INFY"],
                "event_category": "CONTRACTS",
            },
            # Duplicate article with same hash
            {
                "content_hash": "hash-abc-1",
                "title": "Infosys Signs Cloud Deal",
                "description": "Duplicate description.",
                "article_url": "https://news.com/infy-deal",
                "source": "Livemint",
                "source_domain": "livemint.com",
                "published_at": "2026-11-20T10:00:00+00:00",
                "associated_companies": ["INFY"],
                "event_category": "CONTRACTS",
            },
            {
                "content_hash": "hash-def-2",
                "title": "TCS Q3 Results Announced",
                "description": "TCS beats street estimates.",
                "article_url": "https://news.com/tcs-q3",
                "source": "ET Markets",
                "source_domain": "economictimes.indiatimes.com",
                "published_at": "2026-11-21T09:30:00+00:00",
                "associated_companies": ["TCS"],
                "event_category": "EARNINGS",
            },
        ],
    }
    bronze_file = lake.bronze_news_dir / "news_data_test.json"
    bronze_file.write_text(json.dumps(raw_news), encoding="utf-8")

    written = lake.promote_bronze_to_silver_news()
    assert written == 2  # Deduplicated from 3 down to 2

    df = lake.read_silver_news(company_symbol="INFY")
    assert len(df) == 1
    assert df.iloc[0]["event_category"] == "CONTRACTS"

    tcs_df = lake.read_silver_news(event_category="EARNINGS")
    assert len(tcs_df) == 1
    assert tcs_df.iloc[0]["title"] == "TCS Q3 Results Announced"


def test_gold_tier_generation(isolated_lake: DataLake) -> None:
    """Verify Gold analytics-ready return and company metric calculations."""
    lake = isolated_lake

    # Populate Silver market data directly
    market_df = pd.DataFrame({
        "symbol": ["INFY"] * 5,
        "trading_date": ["2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20", "2026-11-21"],
        "open": [100.0, 102.0, 101.0, 105.0, 107.0],
        "high": [103.0, 104.0, 106.0, 108.0, 110.0],
        "low": [99.0, 101.0, 100.0, 104.0, 106.0],
        "close": [102.0, 101.0, 105.0, 106.0, 109.0],
        "adjusted_close": [102.0, 101.0, 105.0, 106.0, 109.0],
        "volume": [1000, 1100, 1200, 1300, 1400],
        "is_synthetic": True,
        "year": [2026] * 5,
        "month": [11] * 5,
    })
    market_df.to_parquet(lake.silver_market_dir / "prices.parquet", index=False)

    # Populate Silver news data directly
    news_df = pd.DataFrame({
        "content_hash": ["h1"],
        "title": ["Infosys Wins Deal"],
        "article_url": ["https://test.com/1"],
        "source": ["ET Tech"],
        "associated_companies": ["INFY"],
        "event_category": ["CONTRACTS"],
        "year": [2026],
        "month": [11],
    })
    news_df.to_parquet(lake.silver_news_dir / "articles.parquet", index=False)

    # 1. Build Gold Returns
    ret_count = lake.build_gold_daily_returns()
    assert ret_count == 5

    gold_returns = lake.read_gold_returns(symbol="INFY")
    assert "daily_return" in gold_returns.columns
    assert "log_return" in gold_returns.columns
    assert "volatility_5d" in gold_returns.columns
    assert "volume_ma_5d" in gold_returns.columns
    # First row pct_change is NaN
    assert pd.isna(gold_returns.iloc[0]["daily_return"])
    # Second row return: (101 - 102) / 102 = -0.009804
    assert round(gold_returns.iloc[1]["daily_return"], 4) == -0.0098

    # 2. Build Gold Company Metrics
    metric_count = lake.build_gold_company_metrics()
    assert metric_count == 7  # All 7 tracked companies

    gold_metrics = lake.read_gold_company_metrics()
    infy_metric = gold_metrics[gold_metrics["symbol"] == "INFY"].iloc[0]
    assert infy_metric["latest_close"] == 109.0
    assert infy_metric["total_news_mentions"] == 1
    assert infy_metric["contract_events"] == 1


def test_data_lake_validation(isolated_lake: DataLake) -> None:
    """Verify LakeValidationReport accurately reports health and statistics."""
    lake = isolated_lake

    # Empty lake validation
    report = lake.validate_lake()
    assert report.is_healthy is True
    assert report.bronze_market_files == 0
    assert report.silver_market_records == 0
