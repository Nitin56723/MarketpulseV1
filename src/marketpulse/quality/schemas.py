"""
Pandera DataFrame schemas for strict financial data validation.
Enforces runtime data contracts, column typing, and financial invariants.
"""

from __future__ import annotations

import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

# =============================================================================
# MARKET DATA PANDERA SCHEMA
# =============================================================================

MarketDataSchema = DataFrameSchema(
    columns={
        "symbol": Column(
            pa.String,
            Check.str_length(min_value=2, max_value=20),
            nullable=False,
            description="Canonical stock ticker or benchmark identifier",
        ),
        "trading_date": Column(
            pa.String,
            Check.str_matches(r"^\d{4}-\d{2}-\d{2}$"),
            nullable=False,
            description="Trading date in ISO format YYYY-MM-DD",
        ),
        "open": Column(
            pa.Float,
            Check.greater_than(0.0),
            nullable=False,
            coerce=True,
            description="Opening price must be strictly positive",
        ),
        "high": Column(
            pa.Float,
            Check.greater_than(0.0),
            nullable=False,
            coerce=True,
            description="Highest price during the trading session",
        ),
        "low": Column(
            pa.Float,
            Check.greater_than(0.0),
            nullable=False,
            coerce=True,
            description="Lowest price during the trading session",
        ),
        "close": Column(
            pa.Float,
            Check.greater_than(0.0),
            nullable=False,
            coerce=True,
            description="Closing price must be strictly positive",
        ),
        "volume": Column(
            pa.Int64,
            Check.greater_than_or_equal_to(0),
            nullable=False,
            coerce=True,
            description="Traded volume must be non-negative",
        ),
    },
    checks=[
        # High must be greater than or equal to Low
        Check(
            lambda df: df["high"] >= df["low"],
            name="high_gte_low",
            error="High price must be greater than or equal to Low price.",
        ),
        # High must be greater than or equal to Open and Close
        Check(
            lambda df: (df["high"] >= df["open"] * 0.999) & (df["high"] >= df["close"] * 0.999),
            name="high_gte_open_close",
            error="High price must be greater than or equal to Open and Close.",
        ),
        # Low must be less than or equal to Open and Close
        Check(
            lambda df: (df["low"] <= df["open"] * 1.001) & (df["low"] <= df["close"] * 1.001),
            name="low_lte_open_close",
            error="Low price must be less than or equal to Open and Close.",
        ),
    ],
    strict=False,  # Allow extra metadata columns (e.g. source, is_synthetic)
    coerce=True,
)

# =============================================================================
# NEWS DATA PANDERA SCHEMA
# =============================================================================

NewsDataSchema = DataFrameSchema(
    columns={
        "content_hash": Column(
            pa.String,
            Check.str_length(min_value=16, max_value=64),
            nullable=False,
            description="Unique SHA-256 content fingerprint for deduplication",
        ),
        "title": Column(
            pa.String,
            Check.str_length(min_value=5),
            nullable=False,
            description="Article or announcement title",
        ),
        "article_url": Column(
            pa.String,
            Check.str_startswith("http"),
            nullable=False,
            description="Canonical web link to article",
        ),
        "source": Column(
            pa.String,
            Check.str_length(min_value=2),
            nullable=False,
            description="Publisher or RSS feed name",
        ),
        "event_category": Column(
            pa.String,
            Check.isin([
                "EARNINGS", "CONTRACTS", "M_AND_A", "MANAGEMENT",
                "DIVIDENDS", "BUYBACK", "GENERAL",
            ]),
            nullable=False,
            description="Categorical event classification",
        ),
    },
    strict=False,
    coerce=True,
)
