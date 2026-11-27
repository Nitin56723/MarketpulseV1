"""
Freshness and SLA monitoring for market data and financial news streams.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import logging
from typing import Any, Dict, List, Optional
import pandas as pd
from sqlalchemy import text

from marketpulse.warehouse.database import DatabaseManager

logger = logging.getLogger(__name__)


@dataclass
class FreshnessMetric:
    """Freshness status for a specific data asset."""
    asset_name: str
    latest_record_time: Optional[str]
    lag_hours: float
    sla_hours: float
    is_fresh: bool
    status: str  # FRESH, STALE, CRITICAL
    message: str


@dataclass
class FreshnessReport:
    """Consolidated freshness audit across market prices and news feeds."""
    evaluated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    is_all_fresh: bool = True
    metrics: List[FreshnessMetric] = field(default_factory=list)
    alerts: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evaluated_at": self.evaluated_at,
            "is_all_fresh": self.is_all_fresh,
            "metrics": [m.__dict__ for m in self.metrics],
            "alerts": self.alerts,
        }


class FreshnessMonitor:
    """
    Evaluates data recency against Service Level Agreements (SLAs).
    Default SLAs:
      - Stock market data: 72 hours (accounts for weekends/holidays)
      - News feeds: 24 hours
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        market_sla_hours: float = 72.0,
        news_sla_hours: float = 24.0,
    ) -> None:
        self.db = db_manager
        self.market_sla_hours = market_sla_hours
        self.news_sla_hours = news_sla_hours

    def check_market_data_freshness(self) -> FreshnessMetric:
        """Audits recency of the latest trading day in fact_stock_prices."""
        query = """
            SELECT MAX(d.full_date) AS latest_date
            FROM fact_stock_prices f
            JOIN dim_date d ON f.date_key = d.date_key
        """
        with self.db.engine.connect() as conn:
            latest_date_val = conn.execute(text(query)).scalar()

        if not latest_date_val:
            return FreshnessMetric(
                asset_name="fact_stock_prices",
                latest_record_time=None,
                lag_hours=999.0,
                sla_hours=self.market_sla_hours,
                is_fresh=False,
                status="CRITICAL",
                message="No stock price records found in warehouse.",
            )

        latest_date_str = str(latest_date_val)
        latest_dt = datetime.strptime(latest_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        now_dt = datetime.now(timezone.utc)
        lag_hours = (now_dt - latest_dt).total_seconds() / 3600.0

        is_fresh = lag_hours <= self.market_sla_hours
        status = "FRESH" if is_fresh else ("STALE" if lag_hours <= self.market_sla_hours * 2 else "CRITICAL")
        msg = f"Latest trading date is {latest_date_str} ({lag_hours:.1f}h lag, SLA: {self.market_sla_hours}h)"

        return FreshnessMetric(
            asset_name="fact_stock_prices",
            latest_record_time=latest_date_str,
            lag_hours=round(lag_hours, 1),
            sla_hours=self.market_sla_hours,
            is_fresh=is_fresh,
            status=status,
            message=msg,
        )

    def check_news_data_freshness(self) -> FreshnessMetric:
        """Audits recency of the latest publication timestamp in fact_news_articles."""
        query = "SELECT MAX(published_at) AS latest_news FROM fact_news_articles"
        with self.db.engine.connect() as conn:
            latest_news_val = conn.execute(text(query)).scalar()

        if not latest_news_val:
            return FreshnessMetric(
                asset_name="fact_news_articles",
                latest_record_time=None,
                lag_hours=999.0,
                sla_hours=self.news_sla_hours,
                is_fresh=False,
                status="CRITICAL",
                message="No news records found in warehouse.",
            )

        latest_news_str = str(latest_news_val)
        try:
            # Parse ISO or standard SQL timestamp format
            latest_dt = pd.to_datetime(latest_news_str, utc=True).to_pydatetime()
            now_dt = datetime.now(timezone.utc)
            lag_hours = (now_dt - latest_dt).total_seconds() / 3600.0
        except Exception:
            lag_hours = 0.0

        is_fresh = lag_hours <= self.news_sla_hours
        status = "FRESH" if is_fresh else ("STALE" if lag_hours <= self.news_sla_hours * 2 else "CRITICAL")
        msg = f"Latest news article from {latest_news_str} ({lag_hours:.1f}h lag, SLA: {self.news_sla_hours}h)"

        return FreshnessMetric(
            asset_name="fact_news_articles",
            latest_record_time=latest_news_str,
            lag_hours=round(lag_hours, 1),
            sla_hours=self.news_sla_hours,
            is_fresh=is_fresh,
            status=status,
            message=msg,
        )

    def run_freshness_audit(self) -> FreshnessReport:
        """Executes full freshness audit across all data assets."""
        report = FreshnessReport()
        m_metric = self.check_market_data_freshness()
        n_metric = self.check_news_data_freshness()

        report.metrics.extend([m_metric, n_metric])

        for m in report.metrics:
            if not m.is_fresh:
                report.is_all_fresh = False
                report.alerts.append(f"[{m.status}] {m.asset_name}: {m.message}")

        return report
