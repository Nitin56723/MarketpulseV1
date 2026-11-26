"""
Feature enrichment and statistical anomaly detection for MarketPulse datasets.
"""

from typing import Optional
import numpy as np
import pandas as pd


def enrich_market_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enriches market stock prices with financial metrics, calendar attributes,
    and statistical return outlier flags (Z-score and IQR).
    """
    if df.empty:
        return df

    enriched = df.copy()

    # 1. Calendar attributes
    dates = pd.to_datetime(enriched["trading_date"])
    enriched["day_of_week"] = dates.dt.day_name()
    enriched["is_weekend"] = dates.dt.day_of_week >= 5

    # 2. Intraday price metrics
    enriched["open"] = pd.to_numeric(enriched["open"], errors="coerce")
    enriched["high"] = pd.to_numeric(enriched["high"], errors="coerce")
    enriched["low"] = pd.to_numeric(enriched["low"], errors="coerce")
    enriched["close"] = pd.to_numeric(enriched["close"], errors="coerce")

    # Intraday return: (Close - Open) / Open
    enriched["intraday_return"] = (
        (enriched["close"] - enriched["open"]) / enriched["open"]
    ).round(6)

    # Intraday spread: High - Low
    enriched["price_spread"] = (enriched["high"] - enriched["low"]).round(4)
    enriched["price_spread_pct"] = (
        (enriched["high"] - enriched["low"]) / enriched["close"]
    ).round(6)

    # 3. Statistical Return Outlier Detection (per symbol)
    enriched["daily_return"] = (
        enriched.groupby("symbol")["close"].pct_change().round(6)
    )

    enriched["is_return_outlier"] = False
    enriched["is_iqr_outlier"] = False

    outlier_dfs = []
    for symbol, group in enriched.groupby("symbol"):
        g = group.copy()
        returns = g["daily_return"].dropna()

        if len(returns) >= 3:
            # Robust Outlier Detection using IQR (Interquartile Range Rule: Q3 + 1.5*IQR)
            q1 = returns.quantile(0.25)
            q3 = returns.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                g["is_iqr_outlier"] = (g["daily_return"] < lower_bound) | (g["daily_return"] > upper_bound)

            # Robust Modified Z-Score using Median Absolute Deviation (MAD)
            median = returns.median()
            mad = (returns - median).abs().median()
            if mad > 0:
                modified_z = 0.6745 * (g["daily_return"] - median).abs() / mad
                g["is_return_outlier"] = (modified_z > 3.0).astype(bool)
            else:
                std = returns.std()
                if std > 0:
                    z = (g["daily_return"] - returns.mean()).abs() / std
                    g["is_return_outlier"] = (z > 2.5).astype(bool)

        outlier_dfs.append(g)

    if outlier_dfs:
        enriched = pd.concat(outlier_dfs, ignore_index=True)

    return enriched


def enrich_news_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enriches financial news articles with textual metrics and company presence flags.
    """
    if df.empty:
        return df

    enriched = df.copy()

    # Text statistics
    enriched["title_length"] = enriched["title"].astype(str).str.len()
    enriched["title_word_count"] = enriched["title"].astype(str).str.split().str.len()

    # Company association flag
    if "associated_companies" in enriched.columns:
        enriched["has_target_company"] = enriched["associated_companies"].apply(
            lambda x: bool(x and str(x).strip())
        )
    else:
        enriched["has_target_company"] = False

    # Breaking news flag (non-capturing group to avoid pandas regex group warning)
    breaking_pattern = r"\b(?:breaking|alert|flash|urgent)\b"
    enriched["is_breaking"] = (
        enriched["title"].astype(str).str.contains(breaking_pattern, case=False, regex=True)
    )

    return enriched
