"""
Data ingestion module for MarketPulse.

Provides separate collectors for stock market prices, financial news,
and corporate announcements, with raw Bronze layer persistence.
"""

from marketpulse.ingestion.base import BaseCollector, CollectorResult
from marketpulse.ingestion.market_data import MarketDataCollector
from marketpulse.ingestion.news_data import NewsCollector
from marketpulse.ingestion.ingestion_runner import IngestionRunner

__all__ = [
    "BaseCollector",
    "CollectorResult",
    "MarketDataCollector",
    "NewsCollector",
    "IngestionRunner",
]
