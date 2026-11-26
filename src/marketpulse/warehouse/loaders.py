"""
Data warehouse ETL loading engine for MarketPulse.

Implements idempotent upsert operations, dimension seeding,
and event derivation from news articles into Star Schema tables.
"""

from datetime import datetime, date, timedelta, timezone
import logging
from typing import Any, Dict, List, Optional
import pandas as pd
from sqlalchemy import select, and_
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from marketpulse.config import settings
from marketpulse.warehouse.database import DatabaseManager
from marketpulse.warehouse.schema import (
    DimCompany,
    DimDate,
    DimSource,
    FactStockPrices,
    FactNewsArticles,
    FactCompanyEvents,
    FactPipelineRuns,
)

logger = logging.getLogger("marketpulse.warehouse.loader")


class WarehouseLoader:
    """Manages idempotent data ingestion into the relational Data Warehouse."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    def create_tables(self) -> None:
        """Creates all Star Schema tables if they do not exist."""
        from marketpulse.warehouse.schema import create_tables
        create_tables(self.db.engine)

    def seed_all_dimensions(self) -> Dict[str, int]:
        """Convenience alias for seed_dimensions."""
        return self.seed_dimensions()

    # =========================================================================
    # DIMENSION SEEDING
    # =========================================================================

    def seed_dimensions(self) -> Dict[str, int]:
        """
        Seeds canonical company profiles, data sources, and the date calendar.
        Safe to execute repeatedly (idempotent).
        """
        logger.info("Seeding data warehouse dimensions...")
        counts = {"companies": 0, "sources": 0, "dates": 0}

        with self.db.get_session() as session:
            # 1. Seed Companies & Benchmark Index
            all_assets = dict(settings.companies)
            all_assets[settings.benchmark_symbol] = "NIFTY IT Index"

            for sym, name in all_assets.items():
                existing = session.execute(
                    select(DimCompany).where(DimCompany.symbol == sym)
                ).scalar_one_or_none()

                if not existing:
                    is_index = sym.startswith("^")
                    comp = DimCompany(
                        symbol=sym,
                        company_name=name,
                        sector="Information Technology",
                        exchange="INDEX" if is_index else "NSE",
                        is_active=True,
                    )
                    session.add(comp)
                    counts["companies"] += 1

            # 2. Seed Sources
            seed_sources = [
                ("Economic Times - Tech", "RSS_FEED", "economictimes.indiatimes.com"),
                ("Economic Times - Markets", "RSS_FEED", "economictimes.indiatimes.com"),
                ("Livemint - Companies", "RSS_FEED", "livemint.com"),
                ("Livemint - Technology", "RSS_FEED", "livemint.com"),
                ("yfinance", "API", "finance.yahoo.com"),
                ("synthetic_fallback", "FALLBACK", "internal.marketpulse"),
            ]

            for s_name, s_type, domain in seed_sources:
                existing = session.execute(
                    select(DimSource).where(DimSource.source_name == s_name)
                ).scalar_one_or_none()

                if not existing:
                    src = DimSource(
                        source_name=s_name,
                        source_type=s_type,
                        domain=domain,
                    )
                    session.add(src)
                    counts["sources"] += 1

            # 3. Seed Calendar Dates (2024-01-01 to 2027-12-31)
            start_dt = date(2024, 1, 1)
            end_dt = date(2027, 12, 31)
            cur = start_dt

            # Check if dates already exist to prevent redundant iterations
            existing_count = session.execute(select(DimDate.date_key)).scalars().first()
            if not existing_count:
                date_objs: List[DimDate] = []
                while cur <= end_dt:
                    date_key = int(cur.strftime("%Y%m%d"))
                    date_objs.append(
                        DimDate(
                            date_key=date_key,
                            full_date=cur.strftime("%Y-%m-%d"),
                            day_of_week=cur.weekday(),
                            day_name=cur.strftime("%A"),
                            month=cur.month,
                            month_name=cur.strftime("%B"),
                            quarter=(cur.month - 1) // 3 + 1,
                            year=cur.year,
                            is_weekend=cur.weekday() >= 5,
                        )
                    )
                    cur += timedelta(days=1)

                session.bulk_save_objects(date_objs)
                counts["dates"] = len(date_objs)

        logger.info(
            f"Dimension seeding completed: {counts['companies']} companies, "
            f"{counts['sources']} sources, {counts['dates']} dates seeded."
        )
        return counts

    # =========================================================================
    # FACT LOADING (IDEMPOTENT UPSERTS)
    # =========================================================================

    def load_stock_prices(
        self,
        silver_df: pd.DataFrame,
        run_id: Optional[str] = None,
    ) -> int:
        """
        Idempotently loads cleaned stock price records into fact_stock_prices.
        Matches (company_key, date_key); updates existing records or inserts new ones.

        Returns:
            Number of stock price records loaded or updated.
        """
        if silver_df.empty:
            return 0

        # Ensure batch is internally deduplicated on (symbol, trading_date)
        clean_df = silver_df.drop_duplicates(subset=["symbol", "trading_date"], keep="last")

        loaded_count = 0
        with self.db.get_session() as session:
            # Build cache for company_key lookups
            comp_map = {
                c.symbol: c.company_key
                for c in session.execute(select(DimCompany)).scalars().all()
            }

            for _, row in clean_df.iterrows():
                symbol = row["symbol"]
                comp_key = comp_map.get(symbol)
                if not comp_key:
                    continue

                raw_date = str(row["trading_date"])[:10].replace("-", "")
                try:
                    date_key = int(raw_date)
                except ValueError:
                    continue

                open_p = float(row["open"])
                high_p = float(row["high"])
                low_p = float(row["low"])
                close_p = float(row["close"])
                adj_close = float(row.get("adjusted_close", close_p))
                volume = int(row.get("volume", 0))
                is_synth = bool(row.get("is_synthetic", False))
                collected_at = datetime.now(timezone.utc)

                # Check existing record for idempotent upsert
                existing = session.execute(
                    select(FactStockPrices).where(
                        and_(
                            FactStockPrices.company_key == comp_key,
                            FactStockPrices.date_key == date_key,
                        )
                    )
                ).scalar_one_or_none()

                if existing:
                    # Update fields
                    existing.open_price = open_p
                    existing.high_price = high_p
                    existing.low_price = low_p
                    existing.close_price = close_p
                    existing.adjusted_close = adj_close
                    existing.volume = volume
                    existing.is_synthetic = is_synth
                    existing.run_id = run_id
                else:
                    # Insert new record
                    new_price = FactStockPrices(
                        company_key=comp_key,
                        date_key=date_key,
                        open_price=open_p,
                        high_price=high_p,
                        low_price=low_p,
                        close_price=close_p,
                        adjusted_close=adj_close,
                        volume=volume,
                        is_synthetic=is_synth,
                        collected_at=collected_at,
                        run_id=run_id,
                    )
                    session.add(new_price)

                loaded_count += 1

        logger.info(f"Loaded {loaded_count} stock price records into fact_stock_prices.")
        return loaded_count

    def load_news_articles(
        self,
        silver_df: pd.DataFrame,
        run_id: Optional[str] = None,
    ) -> int:
        """
        Idempotently loads cleaned news articles into fact_news_articles.
        Deduplicates on unique content_hash.

        Returns:
            Number of news articles loaded or updated.
        """
        if silver_df.empty:
            return 0

        # Ensure batch is internally deduplicated on content_hash
        clean_df = silver_df.drop_duplicates(subset=["content_hash"], keep="last")

        loaded_count = 0
        with self.db.get_session() as session:
            # Build source_key lookup cache
            source_map = {
                s.source_name: s.source_key
                for s in session.execute(select(DimSource)).scalars().all()
            }
            default_source_key = next(iter(source_map.values()), 1)

            # Build company_key lookup cache
            comp_map = {
                c.symbol: c.company_key
                for c in session.execute(select(DimCompany)).scalars().all()
            }

            for _, row in clean_df.iterrows():
                content_hash = str(row["content_hash"])
                src_key = source_map.get(row.get("source"), default_source_key)

                # Parse date_key from publication timestamp
                pub_raw = str(row.get("published_at", ""))
                try:
                    dt = pd.to_datetime(pub_raw, utc=True)
                    date_key = int(dt.strftime("%Y%m%d"))
                    pub_dt = dt.to_pydatetime()
                except Exception:
                    date_key = int(datetime.now(timezone.utc).strftime("%Y%m%d"))
                    pub_dt = datetime.now(timezone.utc)

                # Primary company key association
                associated = str(row.get("associated_companies", ""))
                primary_comp_key = None
                if associated:
                    first_symbol = associated.split(",")[0].strip().upper()
                    primary_comp_key = comp_map.get(first_symbol)

                title = str(row.get("title", ""))[:500]
                description = str(row.get("description", ""))
                url = str(row.get("article_url", ""))[:1000]
                event_cat = str(row.get("event_category", "GENERAL"))

                # Idempotent upsert on content_hash
                existing = session.execute(
                    select(FactNewsArticles).where(
                        FactNewsArticles.content_hash == content_hash
                    )
                ).scalar_one_or_none()

                if existing:
                    existing.title = title
                    existing.description = description
                    existing.event_category = event_cat
                    existing.associated_companies = associated
                    existing.company_key = primary_comp_key
                    existing.run_id = run_id
                else:
                    new_art = FactNewsArticles(
                        company_key=primary_comp_key,
                        source_key=src_key,
                        published_date_key=date_key,
                        published_at=pub_dt,
                        collected_at=datetime.now(timezone.utc),
                        title=title,
                        description=description,
                        article_url=url,
                        content_hash=content_hash,
                        associated_companies=associated,
                        event_category=event_cat,
                        run_id=run_id,
                    )
                    session.add(new_art)

                loaded_count += 1

        logger.info(f"Loaded {loaded_count} news articles into fact_news_articles.")
        return loaded_count

    def load_company_events(self) -> int:
        """
        Derives material corporate events from fact_news_articles where
        event_category != 'GENERAL' and company_key is associated.

        Returns:
            Number of corporate event facts generated.
        """
        events_created = 0
        with self.db.get_session() as session:
            # Select articles with corporate events
            articles = session.execute(
                select(FactNewsArticles).where(
                    and_(
                        FactNewsArticles.company_key.isnot(None),
                        FactNewsArticles.event_category != "GENERAL",
                    )
                )
            ).scalars().all()

            for art in articles:
                # Check if event fact already created for this article
                existing_event = session.execute(
                    select(FactCompanyEvents).where(
                        FactCompanyEvents.article_key == art.article_key
                    )
                ).scalar_one_or_none()

                if not existing_event:
                    event = FactCompanyEvents(
                        company_key=art.company_key,
                        article_key=art.article_key,
                        event_date_key=art.published_date_key or int(datetime.now(timezone.utc).strftime("%Y%m%d")),
                        event_category=art.event_category,
                        headline=art.title,
                        classification_method="RULE_BASED",
                    )
                    session.add(event)
                    events_created += 1

        logger.info(f"Derived {events_created} material corporate events into fact_company_events.")
        return events_created

    def record_pipeline_run(
        self,
        run_id: str,
        pipeline_name: str,
        started_at: datetime,
        completed_at: datetime,
        status: str,
        records_processed: int,
        error_message: Optional[str] = None,
    ) -> None:
        """Audits pipeline execution status in fact_pipeline_runs."""
        with self.db.get_session() as session:
            run_fact = FactPipelineRuns(
                run_id=run_id,
                pipeline_name=pipeline_name,
                started_at=started_at,
                completed_at=completed_at,
                status=status,
                records_processed=records_processed,
                error_message=error_message,
            )
            session.merge(run_fact)
