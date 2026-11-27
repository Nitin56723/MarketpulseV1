"""
Machine Learning inference endpoints for event return probability estimation.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from marketpulse.api.schemas import PredictionRequest, PredictionResponse
from marketpulse.config import settings
from marketpulse.ml.predictor import ReturnPredictor

router = APIRouter(prefix="/predict", tags=["Machine Learning Inference"])


@router.post("", response_model=PredictionResponse)
def predict_event_reaction(request: PredictionRequest) -> PredictionResponse:
    """
    Estimates the probability of positive abnormal return following a corporate announcement.
    """
    predictor = ReturnPredictor(settings=settings)
    result = predictor.predict_probability(
        symbol=request.symbol,
        event_category=request.event_category,
        headline=request.headline,
        pre_event_momentum=request.pre_event_momentum,
        pre_event_volatility=request.pre_event_volatility,
    )

    if result.get("status") != "SUCCESS":
        raise HTTPException(
            status_code=503,
            detail=result.get("error", "Prediction model is currently unavailable."),
        )

    return PredictionResponse(
        status=result["status"],
        symbol=result["symbol"],
        event_category=result["event_category"],
        headline=result["headline"],
        sentiment_score=result["sentiment_score"],
        predicted_positive_reaction=result["predicted_positive_reaction"],
        probability_positive_return=result["probability_positive_return"],
        confidence=result["confidence"],
        disclaimer=result["disclaimer"],
    )
