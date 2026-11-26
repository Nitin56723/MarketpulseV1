"""
Event study methodology engine for financial corporate announcements.
Computes Abnormal Returns (AR) and Cumulative Abnormal Returns (CAR).
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sqlalchemy import select

from marketpulse.analytics.market_models import MarketModelEstimator
from marketpulse.analytics.models import EventStudyConfig, EventStudyResult
from marketpulse.warehouse.database import DatabaseManager
from marketpulse.warehouse.schema import (
    DimCompany,
    DimDate,
    FactCompanyEvents,
    FactNewsArticles,
    FactStockPrices,
)

logger = logging.getLogger(__name__)


class EventStudyEngine:
    """
    Executes financial event studies to measure abnormal stock returns
    surrounding material corporate announcements (earnings, contracts, M&A).
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        config: Optional[EventStudyConfig] = None,
    ) -> None:
        self.db = db_manager
        self.config = config or EventStudyConfig()
        self.estimator = MarketModelEstimator()

    @staticmethod
    def calculate_two_tailed_p_value(t_stat: float) -> float:
        """Computes two-tailed p-value from t-statistic using normal distribution CDF (erf)."""
        if math.isnan(t_stat) or math.isinf(t_stat):
            return 1.0
        # P(|Z| > |t|) = 2 * (1 - Phi(|t|)) = erfc(|t| / sqrt(2))
        return float(math.erfc(abs(t_stat) / math.sqrt(2.0)))

    def _fetch_stock_series(self, company_key: int) -> pd.DataFrame:
        """Fetches chronological stock prices for a specific company."""
        with self.db.get_session() as session:
            rows = session.execute(
                select(
                    FactStockPrices.date_key,
                    DimDate.full_date,
                    FactStockPrices.close_price,
                    FactStockPrices.volume,
                )
                .join(DimDate, FactStockPrices.date_key == DimDate.date_key)
                .where(FactStockPrices.company_key == company_key)
                .order_by(DimDate.full_date.asc())
            ).all()

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows, columns=["date_key", "trading_date", "close_price", "volume"])
        return self.estimator.calculate_returns(df)

    def _fetch_benchmark_series(self) -> pd.DataFrame:
        """Fetches chronological prices for the benchmark index (^CNXIT)."""
        with self.db.get_session() as session:
            rows = session.execute(
                select(
                    FactStockPrices.date_key,
                    DimDate.full_date,
                    FactStockPrices.close_price,
                )
                .join(DimDate, FactStockPrices.date_key == DimDate.date_key)
                .join(DimCompany, FactStockPrices.company_key == DimCompany.company_key)
                .where(DimCompany.symbol == self.config.benchmark_symbol)
                .order_by(DimDate.full_date.asc())
            ).all()

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows, columns=["date_key", "trading_date", "close_price"])
        return self.estimator.calculate_returns(df)

    def analyze_event(
        self,
        event_key: int,
        company_key: int,
        symbol: str,
        event_date_str: str,
        event_category: str,
        headline: str,
        stock_df: pd.DataFrame,
        bench_df: pd.DataFrame,
    ) -> EventStudyResult:
        """
        Executes event study calculations for a single corporate announcement.
        """
        result = EventStudyResult(
            event_key=event_key,
            company_key=company_key,
            symbol=symbol,
            event_date=event_date_str,
            event_category=event_category,
            headline=headline,
            alpha=0.0,
            beta=1.0,
        )

        if stock_df.empty or bench_df.empty:
            result.notes = "Insufficient price data"
            return result

        if "daily_return" not in stock_df.columns:
            stock_df = self.estimator.calculate_returns(stock_df)
        if "daily_return" not in bench_df.columns:
            bench_df = self.estimator.calculate_returns(bench_df)

        # Merge stock and benchmark on trading_date
        merged = pd.merge(
            stock_df[["trading_date", "close_price", "daily_return"]],
            bench_df[["trading_date", "close_price", "daily_return"]],
            on="trading_date",
            suffixes=("_stock", "_bench"),
        ).sort_values("trading_date").reset_index(drop=True)

        merged["trading_date_str"] = pd.to_datetime(merged["trading_date"]).dt.strftime("%Y-%m-%d")

        # Locate event date index in trading dates
        event_indices = merged.index[merged["trading_date_str"] == event_date_str].tolist()
        if not event_indices:
            # Fallback to nearest trading date if event happened on weekend/holiday
            sub_indices = merged.index[merged["trading_date_str"] >= event_date_str].tolist()
            if not sub_indices:
                result.notes = f"Event date {event_date_str} exceeds price history"
                return result
            event_idx = sub_indices[0]
        else:
            event_idx = event_indices[0]

        total_days = len(merged)

        # ---------------------------------------------------------------------
        # 1. Estimation Window Selection
        # ---------------------------------------------------------------------
        est_start = max(0, event_idx - self.config.estimation_window_pre)
        est_end = max(0, event_idx - self.config.estimation_window_post)

        est_slice = merged.iloc[est_start:est_end].dropna(subset=["daily_return_stock", "daily_return_bench"])

        # If historical estimation slice is too short, use full available history outside [-2, +2] window
        if len(est_slice) < 5:
            ev_pre = max(0, event_idx - self.config.event_window_pre)
            ev_post = min(total_days, event_idx + self.config.event_window_post + 1)
            outside_window = pd.concat([merged.iloc[:ev_pre], merged.iloc[ev_post:]]).dropna(
                subset=["daily_return_stock", "daily_return_bench"]
            )
            est_slice = outside_window if len(outside_window) >= 3 else merged.dropna(
                subset=["daily_return_stock", "daily_return_bench"]
            )

        if len(est_slice) >= 3:
            alpha, beta, r_sq, res_std = self.estimator.estimate_ols(
                est_slice["daily_return_stock"].values,
                est_slice["daily_return_bench"].values,
            )
        else:
            alpha, beta, res_std = 0.0, 1.0, 0.02

        result.alpha = round(alpha, 6)
        result.beta = round(beta, 4)

        # ---------------------------------------------------------------------
        # 2. Event Window Calculations (T_-2 to T_+2)
        # ---------------------------------------------------------------------
        w_start = max(0, event_idx - self.config.event_window_pre)
        w_end = min(total_days, event_idx + self.config.event_window_post + 1)
        event_slice = merged.iloc[w_start:w_end].copy()

        # Expected Return: E(R_i) = alpha + beta * R_bench
        event_slice["expected_return"] = alpha + beta * event_slice["daily_return_bench"]
        # Abnormal Return: AR_i = Actual - Expected
        event_slice["abnormal_return"] = event_slice["daily_return_stock"] - event_slice["expected_return"]

        # Relative day offsets (-2, -1, 0, 1, 2)
        rel_offsets = list(range(w_start - event_idx, w_end - event_idx))
        event_slice["rel_day"] = rel_offsets

        # Day 0 metrics
        day_0_rows = event_slice[event_slice["rel_day"] == 0]
        if not day_0_rows.empty:
            result.return_t_0 = round(float(day_0_rows["daily_return_stock"].iloc[0]), 6)
            result.abnormal_return_t_0 = round(float(day_0_rows["abnormal_return"].iloc[0]), 6)

        # Day -1 return
        day_minus_1 = event_slice[event_slice["rel_day"] == -1]
        if not day_minus_1.empty:
            result.return_t_minus_1 = round(float(day_minus_1["daily_return_stock"].iloc[0]), 6)

        # Day +1 return
        day_plus_1 = event_slice[event_slice["rel_day"] == 1]
        if not day_plus_1.empty:
            result.return_t_plus_1 = round(float(day_plus_1["daily_return_stock"].iloc[0]), 6)

        # CAR Pre-Event [-2, -1]
        pre_rows = event_slice[event_slice["rel_day"].isin([-2, -1])]
        if not pre_rows.empty:
            result.car_pre_event = round(float(pre_rows["abnormal_return"].sum()), 6)

        # CAR Post-Event [+1, +2]
        post_rows = event_slice[event_slice["rel_day"].isin([1, 2])]
        if not post_rows.empty:
            result.car_post_event = round(float(post_rows["abnormal_return"].sum()), 6)

        # Full Window CAR [-2, +2]
        result.car_full_window = round(float(event_slice["abnormal_return"].sum()), 6)

        # ---------------------------------------------------------------------
        # 3. Statistical Significance Testing
        # ---------------------------------------------------------------------
        effective_std = res_std if res_std > 1e-6 else 0.005
        if len(event_slice) > 0:
            window_len = len(event_slice)
            var_car = window_len * (effective_std**2)
            t_stat = result.car_full_window / math.sqrt(var_car)
            p_val = self.calculate_two_tailed_p_value(t_stat)

            result.t_statistic = round(t_stat, 3)
            result.p_value = round(p_val, 4)
            result.is_statistically_significant = bool(p_val < 0.05)

        return result

    def run_all_events(self) -> List[EventStudyResult]:
        """
        Discovers all corporate events from the relational data warehouse,
        executes event study calculations, and returns comprehensive results.
        """
        logger.info("Executing Financial Event Study across warehouse events...")
        bench_df = self._fetch_benchmark_series()

        with self.db.get_session() as session:
            events = session.execute(
                select(
                    FactCompanyEvents.event_key,
                    FactCompanyEvents.company_key,
                    DimCompany.symbol,
                    DimDate.full_date,
                    FactCompanyEvents.event_category,
                    FactCompanyEvents.headline,
                )
                .join(DimCompany, FactCompanyEvents.company_key == DimCompany.company_key)
                .join(DimDate, FactCompanyEvents.event_date_key == DimDate.date_key)
                .order_by(FactCompanyEvents.event_key.asc())
            ).all()

        if not events:
            logger.info("No corporate events found in fact_company_events to analyze.")
            return []

        results: List[EventStudyResult] = []
        cached_stock_dfs: Dict[int, pd.DataFrame] = {}

        for ev in events:
            c_key = ev.company_key
            if c_key not in cached_stock_dfs:
                cached_stock_dfs[c_key] = self._fetch_stock_series(c_key)

            stock_df = cached_stock_dfs[c_key]
            date_str = ev.full_date if isinstance(ev.full_date, str) else ev.full_date.strftime("%Y-%m-%d")
            event_res = self.analyze_event(
                event_key=ev.event_key,
                company_key=ev.company_key,
                symbol=ev.symbol,
                event_date_str=date_str,
                event_category=ev.event_category,
                headline=ev.headline or "",
                stock_df=stock_df,
                bench_df=bench_df,
            )
            results.append(event_res)

        logger.info(f"Completed event study analysis for {len(results)} corporate events.")
        return results
