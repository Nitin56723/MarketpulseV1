"""
Quantitative financial modeling: Market Model (OLS), Alpha, Beta, and Volatility.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from marketpulse.analytics.models import CompanyBetaAlpha

logger = logging.getLogger(__name__)


class MarketModelEstimator:
    """
    Estimates Market Model parameters (Alpha, Beta, R^2, Volatility)
    by running Ordinary Least Squares (OLS) regression against benchmark returns.
    """

    @staticmethod
    def calculate_returns(prices_df: pd.DataFrame, price_col: str = "close_price") -> pd.DataFrame:
        """
        Computes day-over-day simple percentage return and log return.
        Expects a DataFrame with 'trading_date' and price_col sorted chronologically.
        """
        df = prices_df.copy()
        if "trading_date" in df.columns:
            df["trading_date"] = pd.to_datetime(df["trading_date"])
            df = df.sort_values("trading_date").reset_index(drop=True)

        # Simple return: (P_t - P_{t-1}) / P_{t-1}
        df["daily_return"] = df[price_col].pct_change().round(6)

        # Log return: ln(P_t / P_{t-1})
        df["log_return"] = np.log(df[price_col] / df[price_col].shift(1)).round(6)

        return df

    @staticmethod
    def estimate_ols(
        stock_returns: np.ndarray,
        benchmark_returns: np.ndarray,
    ) -> Tuple[float, float, float, float]:
        """
        Calibrates Ordinary Least Squares (OLS) regression:
            R_i = alpha + beta * R_m + epsilon

        Returns:
            Tuple of (alpha, beta, r_squared, residual_std_error)
        """
        # Filter out NaN or Infinite values
        valid_mask = np.isfinite(stock_returns) & np.isfinite(benchmark_returns)
        y = stock_returns[valid_mask]
        x = benchmark_returns[valid_mask]

        n = len(y)
        if n < 3:
            raise ValueError(f"Insufficient observations for OLS: {n} (minimum required: 3)")

        var_x = np.var(x, ddof=1)
        if var_x < 1e-12:
            # Benchmark has zero variance, beta defaults to 1.0, alpha is diff of means
            return float(np.mean(y) - np.mean(x)), 1.0, 0.0, 0.0

        cov_xy = np.cov(x, y)[0, 1]
        beta = float(cov_xy / var_x)
        alpha = float(np.mean(y) - beta * np.mean(x))

        # Residuals: e_t = y_t - (alpha + beta * x_t)
        predicted = alpha + beta * x
        residuals = y - predicted
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((y - np.mean(y))**2)

        r_squared = float(1.0 - (ss_res / ss_tot)) if ss_tot > 1e-12 else 0.0
        r_squared = max(0.0, min(1.0, r_squared))  # Bound between 0 and 1

        dof = max(1, n - 2)
        residual_std_error = float(np.sqrt(ss_res / dof))

        return alpha, beta, r_squared, residual_std_error

    def estimate_company_beta(
        self,
        stock_df: pd.DataFrame,
        benchmark_df: pd.DataFrame,
        symbol: str,
        company_name: str = "",
        benchmark_symbol: str = "^CNXIT",
    ) -> CompanyBetaAlpha:
        """
        Aligns historical price series on 'trading_date' and computes Market Model parameters.
        """
        # Ensure return columns exist
        s_df = self.calculate_returns(stock_df)
        b_df = self.calculate_returns(benchmark_df)

        # Merge on trading_date
        merged = pd.merge(
            s_df[["trading_date", "daily_return"]].dropna(),
            b_df[["trading_date", "daily_return"]].dropna(),
            on="trading_date",
            suffixes=("_stock", "_bench"),
        )

        if len(merged) < 3:
            logger.warning(f"Only {len(merged)} overlapping trading days for {symbol} vs {benchmark_symbol}")
            # Fallback default values
            return CompanyBetaAlpha(
                symbol=symbol,
                company_name=company_name,
                benchmark_symbol=benchmark_symbol,
                alpha=0.0,
                beta=1.0,
                r_squared=0.0,
                residual_std_error=0.0,
                observation_count=len(merged),
                annualized_volatility=0.0,
            )

        alpha, beta, r_sq, res_std = self.estimate_ols(
            merged["daily_return_stock"].values,
            merged["daily_return_bench"].values,
        )

        # Annualized volatility = daily_std * sqrt(252)
        daily_vol = float(np.std(merged["daily_return_stock"].values, ddof=1))
        annualized_vol = round(daily_vol * np.sqrt(252), 4)

        return CompanyBetaAlpha(
            symbol=symbol,
            company_name=company_name,
            benchmark_symbol=benchmark_symbol,
            alpha=round(alpha, 6),
            beta=round(beta, 4),
            r_squared=round(r_sq, 4),
            residual_std_error=round(res_std, 6),
            observation_count=len(merged),
            annualized_volatility=annualized_vol,
        )
