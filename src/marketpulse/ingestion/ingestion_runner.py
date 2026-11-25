"""
Ingestion orchestrator for MarketPulse.

Coordinates stock-market data and financial news collectors, saving unaltered
raw payloads into the Bronze storage layer with execution audit tracking.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from marketpulse.config import settings
from marketpulse.ingestion.base import CollectorResult
from marketpulse.ingestion.market_data import MarketDataCollector
from marketpulse.ingestion.news_data import NewsCollector

logger = logging.getLogger("marketpulse.ingestion.runner")


@dataclass
class IngestionSummary:
    """Consolidated summary of an ingestion pipeline run."""

    run_timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    overall_status: str = "PENDING"
    market_records: int = 0
    market_file: Optional[str] = None
    market_status: str = "SKIPPED"
    news_records: int = 0
    news_file: Optional[str] = None
    news_status: str = "SKIPPED"
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_timestamp": self.run_timestamp,
            "overall_status": self.overall_status,
            "market_data": {
                "records": self.market_records,
                "file": self.market_file,
                "status": self.market_status,
            },
            "news_data": {
                "records": self.news_records,
                "file": self.news_file,
                "status": self.news_status,
            },
            "errors": self.errors,
        }


class IngestionRunner:
    """Executes MarketPulse collectors and manages Bronze raw landing files."""

    def __init__(
        self,
        market_collector: Optional[MarketDataCollector] = None,
        news_collector: Optional[NewsCollector] = None,
    ) -> None:
        self.market_collector = market_collector or MarketDataCollector()
        self.news_collector = news_collector or NewsCollector()
        settings.ensure_directories()

    def run_market_data(
        self,
        period: str = "1mo",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> tuple[CollectorResult, Path]:
        """Runs market data collection and writes Bronze raw JSON."""
        logger.info(f"Running Market Data Ingestion (period={period})...")
        result = self.market_collector.collect(
            period=period, start_date=start_date, end_date=end_date
        )
        saved_path = self.market_collector.save_bronze(
            result=result, target_dir=settings.raw_market_dir
        )
        return result, saved_path

    def run_news(
        self,
        only_tracked_companies: bool = False,
    ) -> tuple[CollectorResult, Path]:
        """Runs news collection and writes Bronze raw JSON."""
        logger.info("Running News Ingestion...")
        result = self.news_collector.collect(
            only_tracked_companies=only_tracked_companies
        )
        saved_path = self.news_collector.save_bronze(
            result=result, target_dir=settings.raw_news_dir
        )
        return result, saved_path

    def run_all(
        self,
        market_period: str = "5d",
        only_tracked_companies: bool = False,
    ) -> IngestionSummary:
        """
        Executes complete ingestion for both market prices and news.

        Args:
            market_period: Lookback window for market data.
            only_tracked_companies: News filtering flag.

        Returns:
            IngestionSummary containing overall metrics and file references.
        """
        summary = IngestionSummary()
        logger.info("=" * 60)
        logger.info("MARKETPULSE: Starting Full Ingestion Pipeline Run")
        logger.info("=" * 60)

        # 1. Market Data Ingestion
        try:
            m_result, m_path = self.run_market_data(period=market_period)
            summary.market_records = m_result.records_count
            summary.market_file = str(m_path)
            summary.market_status = m_result.status
            if m_result.errors:
                summary.errors.extend(m_result.errors)
        except Exception as e:
            err = f"Fatal error during market data ingestion: {e}"
            logger.error(err)
            summary.market_status = "FAILED"
            summary.errors.append(err)

        # 2. News Ingestion
        try:
            n_result, n_path = self.run_news(
                only_tracked_companies=only_tracked_companies
            )
            summary.news_records = n_result.records_count
            summary.news_file = str(n_path)
            summary.news_status = n_result.status
            if n_result.errors:
                summary.errors.extend(n_result.errors)
        except Exception as e:
            err = f"Fatal error during news ingestion: {e}"
            logger.error(err)
            summary.news_status = "FAILED"
            summary.errors.append(err)

        # Determine overall status
        if summary.market_status == "SUCCESS" and summary.news_status == "SUCCESS":
            summary.overall_status = "SUCCESS"
        elif summary.market_status in ("SUCCESS", "PARTIAL") or summary.news_status in ("SUCCESS", "PARTIAL"):
            summary.overall_status = "PARTIAL"
        else:
            summary.overall_status = "FAILED"

        logger.info("=" * 60)
        logger.info(f"Ingestion Completed. Status: {summary.overall_status}")
        logger.info(f"  Market Records: {summary.market_records} (Status: {summary.market_status})")
        logger.info(f"  News Records:   {summary.news_records} (Status: {summary.news_status})")
        logger.info("=" * 60)

        return summary
