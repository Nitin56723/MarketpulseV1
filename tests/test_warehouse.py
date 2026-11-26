"""
Unit tests for MarketPulse Star Schema Data Warehouse, loaders, and queries.
"""

from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import pytest

from marketpulse.warehouse.database import DatabaseManager
from marketpulse.warehouse.schema import (
    create_tables,
    drop_tables,
    DimCompany,
    DimDate,
    DimSource,
    FactStockPrices,
    FactNewsArticles,
    FactCompanyEvents,
)
from marketpulse.warehouse.loaders import WarehouseLoader
from marketpulse.warehouse.queries import WarehouseQueries


@pytest.fixture
def test_db(tmp_path: Path) -> DatabaseManager:
    """Provides an isolated SQLite database manager for unit testing."""
    db_file = tmp_path / "test_warehouse.db"
    db_manager = DatabaseManager(database_url=f"sqlite:///{db_file}")
    create_tables(db_manager.engine)
    yield db_manager
    drop_tables(db_manager.engine)


def test_database_connection(test_db: DatabaseManager) -> None:
    """Verify database connection health check."""
    assert test_db.check_connection() is True


def test_dimension_seeding_and_idempotency(test_db: DatabaseManager) -> None:
    """Verify that dimension seeding populates tables and is safe to rerun."""
    loader = WarehouseLoader(test_db)

    # 1. First run
    counts1 = loader.seed_dimensions()
    assert counts1["companies"] >= 8  # 7 IT companies + 1 benchmark index
    assert counts1["sources"] >= 5
    assert counts1["dates"] > 1000   # Calendar from 2024 to 2027

    # 2. Second run (Idempotency test)
    counts2 = loader.seed_dimensions()
    assert counts2["companies"] == 0  # No duplicate insertions
    assert counts2["sources"] == 0
    assert counts2["dates"] == 0


def test_stock_prices_idempotent_upsert(test_db: DatabaseManager) -> None:
    """Verify loading and idempotent update of stock prices into fact_stock_prices."""
    loader = WarehouseLoader(test_db)
    loader.seed_dimensions()
    queries = WarehouseQueries(test_db)

    sample_market_df = pd.DataFrame({
        "symbol": ["INFY", "INFY"],
        "trading_date": ["2026-11-20", "2026-11-21"],
        "open": [1800.0, 1810.0],
        "high": [1825.0, 1835.0],
        "low": [1795.0, 1805.0],
        "close": [1820.0, 1830.0],
        "adjusted_close": [1820.0, 1830.0],
        "volume": [2000000, 2100000],
        "is_synthetic": True,
    })

    # Initial load: 2 records
    loaded_1 = loader.load_stock_prices(sample_market_df, run_id="run-1")
    assert loaded_1 == 2

    stats1 = queries.get_warehouse_stats()
    assert stats1["fact_stock_prices"] == 2

    # Query loaded history
    infy_history = queries.get_stock_price_history("INFY")
    assert len(infy_history) == 2
    assert infy_history.iloc[0]["symbol"] == "INFY"
    assert infy_history.iloc[0]["close_price"] == 1820.0
    assert "Friday" in infy_history.iloc[0]["day_name"]

    # Reload with updated close for 2026-11-21 (Upsert test)
    updated_market_df = pd.DataFrame({
        "symbol": ["INFY"],
        "trading_date": ["2026-11-21"],
        "open": [1810.0],
        "high": [1840.0],
        "low": [1805.0],
        "close": [1838.0],  # Updated price
        "adjusted_close": [1838.0],
        "volume": [2200000],
        "is_synthetic": True,
    })

    loaded_2 = loader.load_stock_prices(updated_market_df, run_id="run-2")
    assert loaded_2 == 1

    # Total row count should STILL be 2 (no duplicate row created)
    stats2 = queries.get_warehouse_stats()
    assert stats2["fact_stock_prices"] == 2

    updated_history = queries.get_stock_price_history("INFY")
    nov21_rec = updated_history[updated_history["trading_date"] == "2026-11-21"].iloc[0]
    assert nov21_rec["close_price"] == 1838.0


def test_news_articles_and_events_load(test_db: DatabaseManager) -> None:
    """Verify loading news articles and deriving corporate events."""
    loader = WarehouseLoader(test_db)
    loader.seed_dimensions()
    queries = WarehouseQueries(test_db)

    sample_news_df = pd.DataFrame({
        "content_hash": ["hash-aaa-111", "hash-bbb-222"],
        "title": [
            "Infosys Wins $300M Deal with European Bank",
            "Indian Stock Market Morning Update",
        ],
        "description": ["Contract win details.", "Market broad update."],
        "article_url": ["https://news.com/1", "https://news.com/2"],
        "source": ["Economic Times - Tech", "Livemint - Technology"],
        "published_at": ["2026-11-20 10:00:00", "2026-11-21 08:30:00"],
        "associated_companies": ["INFY", ""],
        "event_category": ["CONTRACTS", "GENERAL"],
    })

    # Load news articles
    news_loaded = loader.load_news_articles(sample_news_df, run_id="run-news")
    assert news_loaded == 2

    stats = queries.get_warehouse_stats()
    assert stats["fact_news_articles"] == 2

    # Derive corporate events
    events_derived = loader.load_company_events()
    assert events_derived == 1  # Only the CONTRACTS article for INFY is a material corporate event

    stats_events = queries.get_warehouse_stats()
    assert stats_events["fact_company_events"] == 1

    # Check query output
    news_report = queries.get_recent_news_with_events(limit=10)
    assert len(news_report) == 2
    assert "Infosys Wins $300M Deal with European Bank" in news_report["title"].values


def test_company_performance_summary_query(test_db: DatabaseManager) -> None:
    """Verify analytical summary aggregation query."""
    loader = WarehouseLoader(test_db)
    loader.seed_dimensions()
    queries = WarehouseQueries(test_db)

    summary_df = queries.get_company_performance_summary()
    assert not summary_df.empty
    assert len(summary_df) >= 8  # 7 companies + 1 benchmark index
    assert "avg_close_price" in summary_df.columns
    assert "corporate_event_count" in summary_df.columns
