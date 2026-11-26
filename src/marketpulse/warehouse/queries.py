"""
Analytical SQL queries and warehouse reporting for MarketPulse.
"""

from typing import Any, Dict, Optional
import pandas as pd
from sqlalchemy import text

from marketpulse.warehouse.database import DatabaseManager


class WarehouseQueries:
    """Provides high-performance analytical queries against Star Schema tables."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    def get_stock_price_history(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: int = 250,
    ) -> pd.DataFrame:
        """
        Retrieves historical daily stock prices for a specific symbol by joining
        fact_stock_prices, dim_company, and dim_date.
        """
        query = """
            SELECT 
                c.symbol,
                c.company_name,
                d.full_date AS trading_date,
                d.day_name,
                f.open_price,
                f.high_price,
                f.low_price,
                f.close_price,
                f.adjusted_close,
                f.volume,
                f.is_synthetic
            FROM fact_stock_prices f
            JOIN dim_company c ON f.company_key = c.company_key
            JOIN dim_date d ON f.date_key = d.date_key
            WHERE c.symbol = :symbol
        """
        params: Dict[str, Any] = {"symbol": symbol.upper(), "limit": limit}

        if start_date:
            query += " AND d.full_date >= :start_date"
            params["start_date"] = start_date
        if end_date:
            query += " AND d.full_date <= :end_date"
            params["end_date"] = end_date

        query += " ORDER BY d.full_date ASC LIMIT :limit"

        with self.db.engine.connect() as conn:
            df = pd.read_sql(text(query), conn, params=params)
        return df

    def get_company_performance_summary(self) -> pd.DataFrame:
        """
        Produces an analytical cross-table summary: latest close price,
        trading volume average, and total associated news/events.
        """
        query = """
            SELECT 
                c.symbol,
                c.company_name,
                c.exchange,
                COUNT(f.price_key) AS total_trading_days,
                ROUND(AVG(f.close_price), 2) AS avg_close_price,
                ROUND(MIN(f.low_price), 2) AS period_min_low,
                ROUND(MAX(f.high_price), 2) AS period_max_high,
                ROUND(AVG(f.volume), 0) AS avg_daily_volume,
                COALESCE(e.event_count, 0) AS corporate_event_count
            FROM dim_company c
            LEFT JOIN fact_stock_prices f ON c.company_key = f.company_key
            LEFT JOIN (
                SELECT company_key, COUNT(*) AS event_count
                FROM fact_company_events
                GROUP BY company_key
            ) e ON c.company_key = e.company_key
            GROUP BY c.company_key, c.symbol, c.company_name, c.exchange, e.event_count
            ORDER BY c.symbol ASC
        """
        with self.db.engine.connect() as conn:
            df = pd.read_sql(text(query), conn)
        return df

    def get_recent_news_with_events(self, limit: int = 50) -> pd.DataFrame:
        """
        Retrieves recent news articles enriched with source names and event classifications.
        """
        query = """
            SELECT 
                n.published_at,
                c.symbol AS primary_company,
                s.source_name,
                n.event_category,
                n.title,
                n.article_url
            FROM fact_news_articles n
            LEFT JOIN dim_company c ON n.company_key = c.company_key
            JOIN dim_source s ON n.source_key = s.source_key
            ORDER BY n.published_at DESC
            LIMIT :limit
        """
        with self.db.engine.connect() as conn:
            df = pd.read_sql(text(query), conn, params={"limit": limit})
        return df

    def get_warehouse_stats(self) -> Dict[str, Any]:
        """
        Audits row counts across all Star Schema dimension and fact tables.
        """
        tables = [
            "dim_company",
            "dim_date",
            "dim_source",
            "fact_stock_prices",
            "fact_news_articles",
            "fact_company_events",
            "fact_event_reactions",
            "fact_pipeline_runs",
        ]
        stats: Dict[str, int] = {}
        with self.db.engine.connect() as conn:
            for t in tables:
                try:
                    res = conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar()
                    stats[t] = res or 0
                except Exception:
                    stats[t] = 0

        return stats
