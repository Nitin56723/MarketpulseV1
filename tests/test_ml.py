"""
Unit tests for Machine Learning models and return probability estimation (Module 8).
Tests sentiment extraction, feature preprocessing, model training, evaluation, and inference.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from marketpulse.ml.dataset import DatasetBuilder, score_text_sentiment
from marketpulse.ml.evaluator import evaluate_model
from marketpulse.ml.models import get_model_candidates
from marketpulse.ml.predictor import ReturnPredictor
from marketpulse.ml.trainer import ModelTrainer


def test_sentiment_scoring_lexicon() -> None:
    """Verifies rule-based financial sentiment scoring for positive, negative, and neutral text."""
    pos_headline = "Infosys wins major $1.5B digital contract with strong profit growth"
    neg_headline = "Wipro CEO resigns amid quarterly loss and guidance slump"
    neutral_headline = "Tata Consultancy Services schedules board meeting on Monday"

    pos_score = score_text_sentiment(pos_headline)
    neg_score = score_text_sentiment(neg_headline)
    neutral_score = score_text_sentiment(neutral_headline)

    assert pos_score > 0.3
    assert neg_score < -0.3
    assert neutral_score == 0.0


def test_model_candidates_fitting() -> None:
    """Verifies that all candidate pipelines fit and output valid class probabilities."""
    numeric_cols = ["sentiment_score", "headline_word_count", "pre_event_momentum", "pre_event_volatility"]
    categorical_cols = ["symbol", "event_category"]

    # Construct synthetic training data
    n_samples = 40
    rng = np.random.RandomState(42)

    df = pd.DataFrame({
        "sentiment_score": rng.uniform(-1, 1, n_samples),
        "headline_word_count": rng.randint(5, 20, n_samples),
        "pre_event_momentum": rng.normal(0, 0.02, n_samples),
        "pre_event_volatility": rng.uniform(0.01, 0.04, n_samples),
        "symbol": rng.choice(["INFY", "TCS", "WIPRO"], n_samples),
        "event_category": rng.choice(["EARNINGS", "CONTRACTS", "MANAGEMENT"], n_samples),
        "target": rng.choice([0, 1], n_samples),
    })

    candidates = get_model_candidates(numeric_cols, categorical_cols)
    x = df[numeric_cols + categorical_cols]
    y = df["target"].values

    for name, pipeline in candidates.items():
        pipeline.fit(x, y)
        preds = pipeline.predict(x)
        probs = pipeline.predict_proba(x)

        assert len(preds) == n_samples
        assert probs.shape == (n_samples, 2)
        assert np.all(probs >= 0.0) and np.all(probs <= 1.0)


def test_trainer_and_predictor_flow() -> None:
    """Verifies end-to-end model training, evaluation metrics, artifact saving, and inference."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        models_dir = Path(tmp_dir) / "models"
        models_dir.mkdir(parents=True, exist_ok=True)

        n_samples = 30
        rng = np.random.RandomState(42)

        df = pd.DataFrame({
            "event_date": pd.date_range("2026-01-01", periods=n_samples, freq="D").strftime("%Y-%m-%d"),
            "sentiment_score": rng.uniform(-1, 1, n_samples),
            "headline_word_count": rng.randint(6, 18, n_samples),
            "pre_event_momentum": rng.normal(0.005, 0.02, n_samples),
            "pre_event_volatility": rng.uniform(0.01, 0.03, n_samples),
            "symbol": rng.choice(["INFY", "TCS", "WIPRO", "HCLTECH"], n_samples),
            "event_category": rng.choice(["EARNINGS", "CONTRACTS", "M_AND_A"], n_samples),
            "target": rng.choice([0, 1], n_samples),
        })

        trainer = ModelTrainer(models_dir=models_dir)
        summary = trainer.train_and_evaluate(df=df, test_ratio=0.25)

        assert summary["status"] == "SUCCESS"
        assert summary["champion_model"] in ["logistic_regression", "random_forest", "gradient_boosting"]
        assert Path(summary["model_path"]).exists()
        assert Path(summary["metadata_path"]).exists()

        # Test inference via ReturnPredictor
        predictor = ReturnPredictor(model_path=Path(summary["model_path"]))
        pred = predictor.predict_probability(
            symbol="INFY",
            event_category="CONTRACTS",
            headline="Infosys secures multi-million dollar cloud migration deal",
            pre_event_momentum=0.012,
            pre_event_volatility=0.018,
        )

        assert pred["status"] == "SUCCESS"
        assert 0.0 <= pred["probability_positive_return"] <= 1.0
        assert "disclaimer" in pred
        assert "Research estimation only" in pred["disclaimer"]
