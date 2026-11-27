"""
Financial quantitative analytics, market model sensitivities, and event study endpoints.
"""

from __future__ import annotations

from typing import List
from fastapi import APIRouter
from sqlalchemy import text

from marketpulse.analytics.service import AnalyticsService
from marketpulse.api.schemas import CompanyBetaResponse, EventReactionResponse
from marketpulse.config import settings
from marketpulse.warehouse.database import get_database_manager

router = APIRouter(prefix="/analytics", tags=["Financial Analytics & Event Studies"])


@router.get("/betas", response_model=List[CompanyBetaResponse])
def get_company_betas() -> List[CompanyBetaResponse]:
    """Retrieves CAPM Market Model Betas, Alphas, and Volatility against NIFTY IT (^CNXIT)."""
    service = AnalyticsService(settings=settings)
    betas = service.calculate_all_betas()

    return [
        CompanyBetaResponse(
            symbol=b.symbol,
            company_name=b.company_name,
            benchmark_symbol=b.benchmark_symbol,
            alpha=b.alpha,
            beta=b.beta,
            r_squared=b.r_squared,
            annualized_volatility=b.annualized_volatility,
        )
        for b in betas
    ]


@router.get("/reactions", response_model=List[EventReactionResponse])
def get_event_reactions() -> List[EventReactionResponse]:
    """Retrieves corporate events with abnormal returns (AR) and cumulative AR (CAR)."""
    service = AnalyticsService(settings=settings)
    df = service.get_event_reactions_dataframe()

    if df.empty:
        return []

    return [
        EventReactionResponse(
            symbol=row["symbol"],
            company_name=row["company_name"],
            event_category=row["event_category"],
            headline=row["headline"],
            event_date=str(row["event_date"]),
            abnormal_return_t0=row["abnormal_return_t0"],
            return_next_day=row["return_next_day"],
            car_post_event=row["car_post_event"],
            car_full_window=row["car_full_window"],
        )
        for _, row in df.iterrows()
    ]
