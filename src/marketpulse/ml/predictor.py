"""
Inference engine for estimating return probabilities from new corporate announcements.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional
import joblib
import pandas as pd

from marketpulse.config import Settings
from marketpulse.ml.dataset import score_text_sentiment

logger = logging.getLogger(__name__)


class ReturnPredictor:
    """
    Serves probability estimates for new or hypothetical corporate events.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or Settings()
        default_model = self.settings.project_root / "models" / "champion_model.joblib"
        self.model_path = model_path or default_model
        self.pipeline: Optional[Any] = None
        self._load_model()

    def _load_model(self) -> None:
        """Loads serialized model pipeline from disk if available."""
        if self.model_path.exists():
            try:
                self.pipeline = joblib.load(self.model_path)
                logger.info(f"Loaded return prediction model from: {self.model_path}")
            except Exception as e:
                logger.error(f"Failed to load model from {self.model_path}: {e}")
        else:
            logger.warning(f"No trained model artifact found at: {self.model_path}")

    def predict_probability(
        self,
        symbol: str,
        event_category: str,
        headline: str,
        pre_event_momentum: float = 0.0,
        pre_event_volatility: float = 0.015,
    ) -> Dict[str, Any]:
        """
        Estimates the probability of positive abnormal stock return following an event.

        Returns:
            Dict containing predicted_class, probability_positive, and disclaimer.
        """
        if self.pipeline is None:
            return {
                "status": "MODEL_UNAVAILABLE",
                "error": "No trained model artifact found. Run training first.",
            }

        sentiment = score_text_sentiment(headline)
        word_count = len(headline.split())

        input_df = pd.DataFrame(
            [
                {
                    "sentiment_score": sentiment,
                    "headline_word_count": word_count,
                    "pre_event_momentum": pre_event_momentum,
                    "pre_event_volatility": pre_event_volatility,
                    "symbol": symbol.upper(),
                    "event_category": event_category.upper(),
                }
            ]
        )

        pred_class = int(self.pipeline.predict(input_df)[0])
        prob_positive = float(self.pipeline.predict_proba(input_df)[0][1])

        return {
            "status": "SUCCESS",
            "symbol": symbol.upper(),
            "event_category": event_category.upper(),
            "headline": headline,
            "sentiment_score": round(sentiment, 3),
            "predicted_positive_reaction": bool(pred_class == 1),
            "probability_positive_return": round(prob_positive, 4),
            "confidence": round(abs(prob_positive - 0.5) * 2, 4),
            "disclaimer": (
                "Research estimation only. Not investment recommendations or guaranteed returns."
            ),
        }
