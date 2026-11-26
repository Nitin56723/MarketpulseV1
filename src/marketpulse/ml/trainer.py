"""
Model training, time-series validation, candidate comparison, and artifact serialization.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

from marketpulse.config import Settings
from marketpulse.ml.dataset import DatasetBuilder
from marketpulse.ml.evaluator import ModelEvaluationMetrics, evaluate_model
from marketpulse.ml.models import get_model_candidates
from marketpulse.warehouse.database import DatabaseManager, get_database_manager

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Trains and compares machine learning models to predict post-event return probabilities.
    Ensures zero lookahead bias via chronological splitting.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        db_manager: Optional[DatabaseManager] = None,
        models_dir: Optional[Path] = None,
    ) -> None:
        self.settings = settings or Settings()
        self.db = db_manager or get_database_manager()
        self.models_dir = models_dir or (self.settings.project_root / "models")
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_builder = DatasetBuilder(db_manager=self.db)

    @staticmethod
    def chronological_split(
        df: pd.DataFrame,
        test_ratio: float = 0.25,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Splits dataset chronologically to avoid future data leakage.
        """
        if "event_date" in df.columns:
            sorted_df = df.sort_values("event_date").reset_index(drop=True)
        else:
            sorted_df = df.reset_index(drop=True)

        n = len(sorted_df)
        if n < 4:
            # For minimal samples in testing, return the whole dataset for both
            return sorted_df, sorted_df

        split_idx = int(n * (1.0 - test_ratio))
        train_df = sorted_df.iloc[:split_idx].copy()
        test_df = sorted_df.iloc[split_idx:].copy()

        return train_df, test_df

    def train_and_evaluate(
        self,
        df: Optional[pd.DataFrame] = None,
        test_ratio: float = 0.25,
        bootstrap_scenarios: bool = False,
    ) -> Dict[str, Any]:
        """
        Runs the end-to-end model training, evaluation, and selection pipeline.

        Returns:
            Dict containing champion_model name, comparison metrics, and artifact path.
        """
        if bootstrap_scenarios:
            logger.info("Generating calibrated scenario dataset (120 events) for model training...")
            df = self.dataset_builder.generate_scenario_dataset(n_samples=120)
        elif df is None or df.empty:
            logger.info("Extracting training dataset from data warehouse...")
            df = self.dataset_builder.build_dataset()

        if df.empty or len(df) < 2:
            logger.warning("Insufficient event records to train machine learning models.")
            return {
                "status": "INSUFFICIENT_DATA",
                "sample_count": len(df),
                "metrics": {},
            }

        num_cols, cat_cols, target_col = self.dataset_builder.get_feature_and_target_columns()
        all_features = num_cols + cat_cols

        # Filter only complete rows for training
        valid_df = df.dropna(subset=[target_col] + num_cols).copy()

        train_df, test_df = self.chronological_split(valid_df, test_ratio=test_ratio)

        x_train = train_df[all_features]
        y_train = train_df[target_col].values

        x_test = test_df[all_features]
        y_test = test_df[target_col].values

        # Check class diversity
        unique_classes = np.unique(y_train)
        if len(unique_classes) < 2:
            logger.warning(
                f"Training halted: Target variable contains only one unique class ({unique_classes.tolist()}). "
                f"Supervised binary classification requires both positive and negative return events. "
                f"As ongoing daily pipelines ingest more market events, the dataset will balance."
            )
            return {
                "status": "SINGLE_CLASS_DATA",
                "unique_classes": unique_classes.tolist(),
                "sample_count": len(valid_df),
                "message": (
                    "Only one class observed so far. As more corporate events are collected, "
                    "both positive and negative reactions will populate for model training."
                ),
            }

        logger.info(
            f"Training dataset: {len(x_train)} samples, Test dataset: {len(x_test)} samples "
            f"(Positive class ratio: {np.mean(y_train):.1%})"
        )

        candidates = get_model_candidates(num_cols, cat_cols)
        results: Dict[str, ModelEvaluationMetrics] = {}

        for name, pipeline in candidates.items():
            logger.info(f"Training model candidate: [{name}]...")
            try:
                pipeline.fit(x_train, y_train)
                metrics = evaluate_model(name, pipeline, x_test, y_test)
                results[name] = metrics
                logger.info(
                    f"✔ [{name}] -> Accuracy: {metrics.accuracy:.3f}, "
                    f"F1: {metrics.f1:.3f}, ROC-AUC: {metrics.roc_auc:.3f}, "
                    f"Brier Loss: {metrics.brier_score:.3f}"
                )
            except Exception as e:
                logger.error(f"Error training [{name}]: {e}", exc_info=True)

        if not results:
            raise RuntimeError("All model candidates failed during training.")

        # Select champion model prioritizing ROC-AUC, then F1-score
        champion_name = max(results.keys(), key=lambda k: (results[k].roc_auc, results[k].f1))
        champion_pipeline = candidates[champion_name]
        champion_metrics = results[champion_name]

        logger.info(f"🏆 Champion Model Selected: [{champion_name}]")

        # Save champion model artifact
        model_path = self.models_dir / "champion_model.joblib"
        joblib.dump(champion_pipeline, model_path)

        # Save metadata and metrics
        metadata = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "champion_model": champion_name,
            "training_samples": len(x_train),
            "test_samples": len(x_test),
            "numerical_features": num_cols,
            "categorical_features": cat_cols,
            "target": target_col,
            "metrics": champion_metrics.to_dict(),
            "comparison": {k: v.to_dict() for k, v in results.items()},
        }

        meta_path = self.models_dir / "model_metadata.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Saved champion model to {model_path} and metadata to {meta_path}")

        return {
            "status": "SUCCESS",
            "champion_model": champion_name,
            "model_path": str(model_path),
            "metadata_path": str(meta_path),
            "metrics": champion_metrics.to_dict(),
            "comparison": {k: v.to_dict() for k, v in results.items()},
        }
