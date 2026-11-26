"""
MarketPulse Machine Learning Package.
Models probability of positive abnormal returns following corporate news events.
"""

from marketpulse.ml.dataset import DatasetBuilder, score_text_sentiment
from marketpulse.ml.evaluator import ModelEvaluationMetrics, evaluate_model
from marketpulse.ml.models import get_model_candidates
from marketpulse.ml.predictor import ReturnPredictor
from marketpulse.ml.trainer import ModelTrainer

__all__ = [
    "DatasetBuilder",
    "score_text_sentiment",
    "ModelEvaluationMetrics",
    "evaluate_model",
    "get_model_candidates",
    "ModelTrainer",
    "ReturnPredictor",
]
