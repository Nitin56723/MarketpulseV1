"""
Pydantic response and request models for MarketPulse REST API.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# =============================================================================
# SYSTEM & HEALTH SCHEMAS
# =============================================================================

class HealthResponse(BaseModel):
    """System operational readiness and connection status."""
    status: str = Field(..., json_schema_extra={"example": "HEALTHY"})
    environment: str = Field(..., json_schema_extra={"example": "development"})
    timestamp: str = Field(..., json_schema_extra={"example": "2026-11-27T16:50:00Z"})
    database_connected: bool = Field(..., json_schema_extra={"example": True})
    database_dialect: str = Field(..., json_schema_extra={"example": "sqlite"})
    version: str = Field("1.0.0", json_schema_extra={"example": "1.0.0"})


class QualityMetricsResponse(BaseModel):
    """Data platform quality health and SLA audit status."""
    overall_status: str = Field(..., json_schema_extra={"example": "PASS"})
    quality_score: float = Field(..., json_schema_extra={"example": 95.0})
    evaluated_at: str = Field(..., json_schema_extra={"example": "2026-11-27T16:50:00Z"})
    alerts: List[str] = Field(default_factory=list)
    freshness: Optional[Dict[str, Any]] = None
    completeness: Optional[Dict[str, Any]] = None


# =============================================================================
# COMPANY & MARKET DATA SCHEMAS
# =============================================================================

class CompanyResponse(BaseModel):
    """Tracked Indian IT company profile."""
    company_key: int
    symbol: str
    company_name: str
    sector: str
    exchange: str
    is_active: bool


class StockPriceResponse(BaseModel):
    """Daily OHLCV stock price fact."""
    symbol: str
    trading_date: str
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    adjusted_close: float
    volume: int
    is_synthetic: bool = False


# =============================================================================
# NEWS & CORPORATE EVENT SCHEMAS
# =============================================================================

class NewsArticleResponse(BaseModel):
    """Ingested financial news article."""
    article_key: int
    title: str
    article_url: str
    source_name: str
    event_category: str
    published_at: Optional[str] = None
    associated_companies: Optional[str] = None


class EventReactionResponse(BaseModel):
    """Corporate announcement and subsequent abnormal stock return."""
    symbol: str
    company_name: str
    event_category: str
    headline: str
    event_date: str
    abnormal_return_t0: Optional[float] = None
    return_next_day: Optional[float] = None
    car_post_event: Optional[float] = None
    car_full_window: Optional[float] = None


# =============================================================================
# QUANTITATIVE ANALYTICS & ML SCHEMAS
# =============================================================================

class CompanyBetaResponse(BaseModel):
    """Calibrated CAPM market model parameters against NIFTY IT (^CNXIT)."""
    symbol: str
    company_name: str
    benchmark_symbol: str
    alpha: float
    beta: float
    r_squared: float
    annualized_volatility: float


class PredictionRequest(BaseModel):
    """Incoming corporate announcement parameters for return probability estimation."""
    symbol: str = Field(..., json_schema_extra={"example": "INFY"})
    event_category: str = Field(..., json_schema_extra={"example": "CONTRACTS"})
    headline: str = Field(
        ...,
        json_schema_extra={
            "example": "Infosys signs landmark $1.5 billion cloud and AI transformation deal with Daimler"
        },
    )
    pre_event_momentum: float = Field(0.0, json_schema_extra={"example": 0.015})
    pre_event_volatility: float = Field(0.015, json_schema_extra={"example": 0.018})


class PredictionResponse(BaseModel):
    """Predicted probability of positive abnormal return following an event."""
    status: str
    symbol: str
    event_category: str
    headline: str
    sentiment_score: float
    predicted_positive_reaction: bool
    probability_positive_return: float
    confidence: float
    disclaimer: str
