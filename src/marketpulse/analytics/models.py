"""
Data models and configuration structures for quantitative analytics and event studies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional


@dataclass
class EventStudyConfig:
    """Configurable window parameters for financial event study estimation."""
    estimation_window_pre: int = 30   # Trading days prior to event to begin estimation
    estimation_window_post: int = 6   # Trading days prior to event to end estimation
    event_window_pre: int = 2         # Trading days prior to event date (T_-2)
    event_window_post: int = 2        # Trading days following event date (T_+2)
    benchmark_symbol: str = "^CNXIT"  # Reference index (NIFTY IT)
    min_estimation_days: int = 15     # Minimum trading days required for valid OLS calibration


@dataclass
class CompanyBetaAlpha:
    """Market model parameters calibrated via OLS regression against benchmark."""
    symbol: str
    company_name: str
    benchmark_symbol: str
    alpha: float
    beta: float
    r_squared: float
    residual_std_error: float
    observation_count: int
    annualized_volatility: float


@dataclass
class EventStudyResult:
    """Quantitative outcome of an event study for a single corporate announcement."""
    event_key: int
    company_key: int
    symbol: str
    event_date: str
    event_category: str
    headline: str
    alpha: float
    beta: float
    return_t_minus_1: Optional[float] = None
    return_t_0: Optional[float] = None
    return_t_plus_1: Optional[float] = None
    abnormal_return_t_0: Optional[float] = None
    car_pre_event: Optional[float] = None   # CAR [-2, -1]
    car_post_event: Optional[float] = None  # CAR [+1, +2]
    car_full_window: Optional[float] = None # CAR [-2, +2]
    t_statistic: Optional[float] = None
    p_value: Optional[float] = None
    is_statistically_significant: bool = False
    notes: Optional[str] = None
