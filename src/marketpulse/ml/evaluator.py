"""
Evaluation metrics, confusion matrices, and feature importance analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


@dataclass
class ModelEvaluationMetrics:
    """Detailed performance metrics for a trained classification model."""
    model_name: str
    sample_count: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    brier_score: float
    confusion_matrix: List[List[int]] = field(default_factory=list)
    feature_importances: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "sample_count": self.sample_count,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "roc_auc": self.roc_auc,
            "brier_score": self.brier_score,
            "confusion_matrix": self.confusion_matrix,
            "feature_importances": self.feature_importances,
        }


def extract_feature_names(pipeline: Pipeline) -> List[str]:
    """Retrieves feature names from the fitted preprocessor ColumnTransformer."""
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return []


def evaluate_model(
    model_name: str,
    pipeline: Pipeline,
    x_test: Any,
    y_test: np.ndarray,
) -> ModelEvaluationMetrics:
    """
    Evaluates predictions and probability outputs against ground truth labels.
    """
    y_pred = pipeline.predict(x_test)

    # Predicted probabilities for positive class (1)
    if hasattr(pipeline, "predict_proba"):
        prob_matrix = pipeline.predict_proba(x_test)
        if prob_matrix.shape[1] > 1:
            y_prob = prob_matrix[:, 1]
        else:
            y_prob = prob_matrix[:, 0]
    else:
        y_prob = y_pred.astype(float)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))

    try:
        roc = float(roc_auc_score(y_test, y_prob)) if len(np.unique(y_test)) > 1 else 0.5
    except Exception:
        roc = 0.5

    brier = float(brier_score_loss(y_test, y_prob))
    c_matrix = confusion_matrix(y_test, y_pred).tolist()

    # Extract feature importances if tree-based or coefficients if linear
    feature_names = extract_feature_names(pipeline)
    importances: Dict[str, float] = {}

    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "feature_importances_") and feature_names:
        raw_imp = clf.feature_importances_
        sorted_pairs = sorted(zip(feature_names, raw_imp), key=lambda x: abs(x[1]), reverse=True)
        importances = {name: round(float(val), 4) for name, val in sorted_pairs[:10]}
    elif hasattr(clf, "coef_") and feature_names:
        raw_coef = clf.coef_[0]
        sorted_pairs = sorted(zip(feature_names, raw_coef), key=lambda x: abs(x[1]), reverse=True)
        importances = {name: round(float(val), 4) for name, val in sorted_pairs[:10]}

    return ModelEvaluationMetrics(
        model_name=model_name,
        sample_count=len(y_test),
        accuracy=round(acc, 4),
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        roc_auc=round(roc, 4),
        brier_score=round(brier, 4),
        confusion_matrix=c_matrix,
        feature_importances=importances,
    )
