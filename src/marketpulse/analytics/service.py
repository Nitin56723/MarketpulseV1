"""
High-level service interface for quantitative analytics and event studies.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
import pandas as pd
from sqlalchemy import select

from marketpulse.analytics.event_study import EventStudyEngine
from marketpulse.analytics.market_models import MarketModelEstimator
from marketpulse.analytics.models import CompanyBetaAlpha, EventStudyConfig, EventStudyResult
from marketpulse.analytics.persistence import EventReactionPersister
from marketpulse.config import Settings
from marketpulse.warehouse.database import DatabaseManager, get_database_manager
from marketpulse.warehouse.schema import DimCompany, DimDate, FactStockPrices

logger = logging.getLogger(__name__)


class AnalyticsService:
    """
    Coordinating service for MarketPulse quantitative analytics:
      - Beta and Alpha calibration against NIFTY IT
      - Event study execution across corporate announcements
      - Persistence of abnormal return findings into warehouse
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        db_manager: Optional[DatabaseManager] = None,
        config: Optional[EventStudyConfig] = None,
    ) -> None:
        self.settings = settings or Settings()
        self.db = db_manager or get_database_manager()
        self.config = config or EventStudyConfig()
        self.estimator = MarketModelEstimator()
        self.engine = EventStudyEngine(db_manager=self.db, config=self.config)
        self.persister = EventReactionPersister(db_manager=self.db)

    def calculate_all_betas(self) -> List[CompanyBetaAlpha]:
        """
        Calculates Alpha, Beta, R^2, and volatility for all active IT stocks
        relative to the benchmark index (^CNXIT).
        """
        bench_df = self.engine._fetch_benchmark_series()
        if bench_df.empty:
            logger.warning("Benchmark price series is empty; cannot calculate betas.")
            return []

        with self.db.get_session() as session:
            companies = session.execute(
                select(DimCompany).where(
                    DimCompany.symbol != self.config.benchmark_symbol,
                    DimCompany.is_active == True,  # noqa: E712
                )
            ).scalars().all()

        results: List[CompanyBetaAlpha] = []
        for comp in companies:
            stock_df = self.engine._fetch_stock_series(comp.company_key)
            beta_res = self.estimator.estimate_company_beta(
                stock_df=stock_df,
                benchmark_df=bench_df,
                symbol=comp.symbol,
                company_name=comp.company_name,
                benchmark_symbol=self.config.benchmark_symbol,
            )
            results.append(beta_res)

        return results

    def run_event_studies(self, persist: bool = True) -> List[EventStudyResult]:
        """
        Executes event studies for all corporate events and persists findings.
        """
        results = self.engine.run_all_events()
        if persist and results:
            self.persister.persist_results(results)
        return results

    def get_event_reactions_dataframe(self) -> pd.DataFrame:
        """
        Returns a DataFrame of all event reactions joined with company and event details.
        """
        query = """
            SELECT 
                c.symbol,
                c.company_name,
                e.event_category,
                e.headline,
                r.event_date,
                r.abnormal_return AS abnormal_return_t0,
                r.return_1d AS return_next_day,
                r.return_3d AS car_post_event,
                r.cumulative_abnormal_return AS car_full_window
            FROM fact_event_reactions r
            JOIN fact_company_events e ON r.event_key = e.event_key
            JOIN dim_company c ON r.company_key = c.company_key
            ORDER BY r.event_date DESC
        """
        with self.db.engine.connect() as conn:
            from sqlalchemy import text
            df = pd.read_sql(text(query), conn)
        return df
