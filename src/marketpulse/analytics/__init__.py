"""
MarketPulse Analytics Package: Quantitative Finance and Event Studies.
"""

from marketpulse.analytics.event_study import EventStudyEngine
from marketpulse.analytics.market_models import MarketModelEstimator
from marketpulse.analytics.models import CompanyBetaAlpha, EventStudyConfig, EventStudyResult
from marketpulse.analytics.persistence import EventReactionPersister
from marketpulse.analytics.service import AnalyticsService

__all__ = [
    "EventStudyConfig",
    "CompanyBetaAlpha",
    "EventStudyResult",
    "MarketModelEstimator",
    "EventStudyEngine",
    "EventReactionPersister",
    "AnalyticsService",
]
