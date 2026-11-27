"""
Distribution and schema drift detection for financial market data.
Uses Kolmogorov-Smirnov (KS) statistical tests and schema comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

logger = logging.getLogger(__name__)


@dataclass
class DistributionDriftResult:
    """Findings from a two-sample Kolmogorov-Smirnov distribution test."""
    feature_name: str
    ks_statistic: float
    p_value: float
    is_drifted: bool
    reference_mean: float
    current_mean: float
    reference_std: float
    current_std: float
    message: str


@dataclass
class SchemaDriftResult:
    """Findings comparing incoming DataFrame schema against target baseline."""
    expected_columns: List[str]
    actual_columns: List[str]
    missing_columns: List[str]
    unexpected_columns: List[str]
    dtype_mismatches: Dict[str, Tuple[str, str]]  # col -> (expected_dtype, actual_dtype)
    has_drift: bool


class DriftDetector:
    """
    Detects statistical distribution drift and structural schema modifications.
    """

    def __init__(self, significance_level: float = 0.05) -> None:
        self.significance_level = significance_level

    def detect_distribution_drift(
        self,
        reference_series: np.ndarray,
        current_series: np.ndarray,
        feature_name: str = "daily_return",
    ) -> DistributionDriftResult:
        """
        Runs a two-sample Kolmogorov-Smirnov (KS) test comparing empirical cumulative
        distributions between historical baseline data and the latest incoming batch.
        """
        ref_clean = reference_series[np.isfinite(reference_series)]
        curr_clean = current_series[np.isfinite(current_series)]

        if len(ref_clean) < 5 or len(curr_clean) < 5:
            return DistributionDriftResult(
                feature_name=feature_name,
                ks_statistic=0.0,
                p_value=1.0,
                is_drifted=False,
                reference_mean=float(np.mean(ref_clean)) if len(ref_clean) > 0 else 0.0,
                current_mean=float(np.mean(curr_clean)) if len(curr_clean) > 0 else 0.0,
                reference_std=float(np.std(ref_clean)) if len(ref_clean) > 0 else 0.0,
                current_std=float(np.std(curr_clean)) if len(curr_clean) > 0 else 0.0,
                message=f"Insufficient sample points for KS test (ref: {len(ref_clean)}, curr: {len(curr_clean)}).",
            )

        ks_stat, p_val = ks_2samp(ref_clean, curr_clean)
        is_drifted = bool(p_val < self.significance_level)

        ref_mean = float(np.mean(ref_clean))
        curr_mean = float(np.mean(curr_clean))
        ref_std = float(np.std(ref_clean))
        curr_std = float(np.std(curr_clean))

        status_text = "DRIFT DETECTED" if is_drifted else "STABLE"
        msg = (
            f"[{status_text}] {feature_name}: KS-stat={ks_stat:.4f}, p-val={p_val:.4f} "
            f"(Ref mean={ref_mean:.4f}, Curr mean={curr_mean:.4f})"
        )

        return DistributionDriftResult(
            feature_name=feature_name,
            ks_statistic=round(float(ks_stat), 4),
            p_value=round(float(p_val), 4),
            is_drifted=is_drifted,
            reference_mean=round(ref_mean, 6),
            current_mean=round(curr_mean, 6),
            reference_std=round(ref_std, 6),
            current_std=round(curr_std, 6),
            message=msg,
        )

    def detect_schema_drift(
        self,
        df: pd.DataFrame,
        expected_schema: Dict[str, str],
    ) -> SchemaDriftResult:
        """
        Validates column names and compatible types against expected contract.
        """
        actual_cols = list(df.columns)
        expected_cols = list(expected_schema.keys())

        missing = [c for c in expected_cols if c not in actual_cols]
        unexpected = [c for c in actual_cols if c not in expected_cols]

        mismatches: Dict[str, Tuple[str, str]] = {}
        for col, expected_type in expected_schema.items():
            if col in df.columns:
                actual_type = str(df[col].dtype)
                # Check broad family match (e.g. float vs float64, int vs int64)
                if not actual_type.startswith(expected_type.split("[")[0]):
                    mismatches[col] = (expected_type, actual_type)

        has_drift = len(missing) > 0 or len(mismatches) > 0

        return SchemaDriftResult(
            expected_columns=expected_cols,
            actual_columns=actual_cols,
            missing_columns=missing,
            unexpected_columns=unexpected,
            dtype_mismatches=mismatches,
            has_drift=has_drift,
        )
