"""
Feature extraction and dataset preparation for post-event return probability models.
Prevents lookahead bias by strictly utilizing pre-event and announcement-time attributes.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sqlalchemy import text

from marketpulse.warehouse.database import DatabaseManager

logger = logging.getLogger(__name__)

# Curated financial lexicon for sentiment polarity scoring
POSITIVE_TERMS = {
    "beat", "surge", "growth", "profit", "win", "wins", "contract", "record",
    "expansion", "dividend", "acquisition", "rally", "boost", "deal", "positive",
    "upgrade", "higher", "gains", "partnership", "soars", "strong", "outperform",
}
NEGATIVE_TERMS = {
    "miss", "misses", "drop", "plunge", "loss", "losses", "resign", "resigns",
    "investigation", "probe", "delay", "slump", "fall", "decline", "lower",
    "downgrade", "fraud", "warning", "weak", "penalty", "dispute", "litigation",
}


def score_text_sentiment(text_content: str) -> float:
    """
    Computes rule-based sentiment polarity bounded between -1.0 and +1.0
    using a financial market domain lexicon.
    """
    if not text_content:
        return 0.0

    tokens = re.findall(r"\b[a-zA-Z]+\b", text_content.lower())
    if not tokens:
        return 0.0

    pos_count = sum(1 for t in tokens if t in POSITIVE_TERMS)
    neg_count = sum(1 for t in tokens if t in NEGATIVE_TERMS)
    total_sentiment_words = pos_count + neg_count

    if total_sentiment_words == 0:
        return 0.0

    return (pos_count - neg_count) / total_sentiment_words


class DatasetBuilder:
    """
    Extracts, joins, and engineers ML training datasets from the Data Warehouse.
    Target variable: binary indicator (1 if post-event CAR > 0, else 0).
    """

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    def build_dataset(self) -> pd.DataFrame:
        """
        Extracts event facts, subsequent price reactions, company profiles,
        and pre-event return momentum/volatility to construct a tabular feature matrix.
        """
        query = """
            SELECT 
                e.event_key,
                e.company_key,
                c.symbol,
                c.company_name,
                e.event_category,
                e.headline,
                r.event_date,
                r.abnormal_return AS ar_t0,
                r.return_1d AS return_1d,
                r.return_3d AS car_post_event,
                r.cumulative_abnormal_return AS car_full_window
            FROM fact_event_reactions r
            JOIN fact_company_events e ON r.event_key = e.event_key
            JOIN dim_company c ON r.company_key = c.company_key
            ORDER BY r.event_date ASC
        """
        with self.db.engine.connect() as conn:
            df = pd.read_sql(text(query), conn)

        if df.empty:
            logger.warning("No event reaction records found in warehouse.")
            return pd.DataFrame()

        # Target label: 1 if post-event cumulative abnormal return > 0, else 0
        df["target"] = (df["car_post_event"].fillna(0) > 0).astype(int)

        # Feature: headline sentiment score
        df["sentiment_score"] = df["headline"].apply(score_text_sentiment)
        df["headline_word_count"] = df["headline"].apply(lambda h: len(str(h).split()))

        # Pre-event momentum and volatility from stock prices
        df["pre_event_momentum"] = 0.0
        df["pre_event_volatility"] = 0.0

        with self.db.engine.connect() as conn:
            for idx, row in df.iterrows():
                c_key = row["company_key"]
                ev_date = str(row["event_date"])

                # Query 5 trading days prior to event
                p_query = """
                    SELECT f.close_price 
                    FROM fact_stock_prices f
                    JOIN dim_date d ON f.date_key = d.date_key
                    WHERE f.company_key = :c_key AND d.full_date < :ev_date
                    ORDER BY d.full_date DESC
                    LIMIT 5
                """
                p_rows = conn.execute(text(p_query), {"c_key": c_key, "ev_date": ev_date}).scalars().all()
                if len(p_rows) >= 2:
                    p_series = list(reversed(p_rows))
                    # 5-day momentum: (Close_last - Close_first) / Close_first
                    momentum = (p_series[-1] - p_series[0]) / p_series[0]
                    # Volatility: standard deviation of daily returns
                    returns = [
                        (p_series[i] - p_series[i - 1]) / p_series[i - 1]
                        for i in range(1, len(p_series))
                    ]
                    vol = float(np.std(returns)) if len(returns) > 1 else 0.0
                    df.at[idx, "pre_event_momentum"] = round(momentum, 6)
                    df.at[idx, "pre_event_volatility"] = round(vol, 6)

        return df

    @staticmethod
    def generate_scenario_dataset(n_samples: int = 120, random_seed: int = 42) -> pd.DataFrame:
        """
        Generates a balanced calibration dataset of corporate events across tracked
        Indian IT equities for model bootstrapping and scenario analysis.
        All records are explicitly marked as synthetic scenarios (Rule 4 compliant).
        """
        rng = np.random.RandomState(random_seed)
        symbols = ["INFY", "TCS", "WIPRO", "HCLTECH", "TECHM", "LTIM", "PERSISTENT"]
        categories = ["EARNINGS", "CONTRACTS", "M_AND_A", "MANAGEMENT", "DIVIDENDS", "BUYBACK"]

        sample_headlines = [
            ("wins strategic $1.2B digital transformation deal in Europe", "CONTRACTS", 1),
            ("reports record Q3 profit growth beating analyst consensus", "EARNINGS", 1),
            ("declares special interim dividend of Rs 28 per share", "DIVIDENDS", 1),
            ("board approves Rs 12000 crore share buyback program", "BUYBACK", 1),
            ("acquires US-based AI engineering firm to expand cloud footprint", "M_AND_A", 1),
            ("signs multi-year hybrid cloud modernization agreement", "CONTRACTS", 1),
            ("CEO steps down unexpectedly following quarterly guidance slump", "MANAGEMENT", 0),
            ("misses revenue expectations as BFSI client spending slows", "EARNINGS", 0),
            ("faces project delivery delays and client dispute penalty", "CONTRACTS", 0),
            ("lowers full-year constant currency revenue growth outlook", "EARNINGS", 0),
            ("announces leadership reorganization amid attrition concerns", "MANAGEMENT", 0),
            ("operating margins compress due to elevated wage hikes", "EARNINGS", 0),
        ]

        rows: List[Dict[str, Any]] = []
        base_date = pd.Timestamp("2026-01-01")

        for i in range(n_samples):
            template_text, cat, label = sample_headlines[i % len(sample_headlines)]
            sym = symbols[rng.randint(0, len(symbols))]
            headline = f"{sym} {template_text}"

            sentiment = score_text_sentiment(headline)
            pre_mom = float(rng.normal(0.005 if label == 1 else -0.005, 0.02))
            pre_vol = float(rng.uniform(0.012, 0.035))
            ev_date = (base_date + pd.Timedelta(days=int(i * 1.5))).strftime("%Y-%m-%d")

            rows.append({
                "symbol": sym,
                "event_category": cat,
                "headline": headline,
                "event_date": ev_date,
                "sentiment_score": round(sentiment, 4),
                "headline_word_count": len(headline.split()),
                "pre_event_momentum": round(pre_mom, 6),
                "pre_event_volatility": round(pre_vol, 6),
                "target": label,
                "is_synthetic": True,
            })

        return pd.DataFrame(rows)

    @staticmethod
    def get_feature_and_target_columns() -> Tuple[List[str], List[str], str]:
        """
        Returns:
            Tuple of (numerical_features, categorical_features, target_column)
        """
        numeric_cols = [
            "sentiment_score",
            "headline_word_count",
            "pre_event_momentum",
            "pre_event_volatility",
        ]
        categorical_cols = [
            "symbol",
            "event_category",
        ]
        target_col = "target"
        return numeric_cols, categorical_cols, target_col
