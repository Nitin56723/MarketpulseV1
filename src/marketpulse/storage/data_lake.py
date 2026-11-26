"""
Medallion Data Lake management for MarketPulse.

Coordinates Bronze (raw JSON), Silver (cleaned partitioned Parquet),
and Gold (analytics-ready Parquet) storage layers with integrity validation.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from marketpulse.config import settings

logger = logging.getLogger("marketpulse.storage.lake")


@dataclass
class LakeValidationReport:
    """Audit report detailing health, schema consistency, and record counts across data lake tiers."""

    checked_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    bronze_market_files: int = 0
    bronze_news_files: int = 0
    silver_market_records: int = 0
    silver_news_records: int = 0
    gold_returns_records: int = 0
    gold_metrics_records: int = 0
    is_healthy: bool = True
    errors: List[str] = field(default_factory=list)
    partitions: Dict[str, List[str]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "checked_at": self.checked_at,
            "bronze_files": {
                "market_data": self.bronze_market_files,
                "news": self.bronze_news_files,
            },
            "silver_records": {
                "stock_prices": self.silver_market_records,
                "news_articles": self.silver_news_records,
            },
            "gold_records": {
                "daily_returns": self.gold_returns_records,
                "company_metrics": self.gold_metrics_records,
            },
            "is_healthy": self.is_healthy,
            "errors": self.errors,
            "partitions": self.partitions,
        }


class DataLake:
    """
    Manages the MarketPulse Medallion Data Lake:
      - Bronze: Raw JSON landing storage (source of truth)
      - Silver: Cleaned, deduplicated, strongly typed, partitioned Parquet datasets
      - Gold: Analytical, aggregated Parquet datasets ready for modeling and dashboards
    """

    def __init__(
        self,
        bronze_market_dir: Optional[Path] = None,
        bronze_news_dir: Optional[Path] = None,
        silver_market_dir: Optional[Path] = None,
        silver_news_dir: Optional[Path] = None,
        gold_returns_dir: Optional[Path] = None,
        gold_metrics_dir: Optional[Path] = None,
    ) -> None:
        # Resolve directories with backwards compatibility for data/raw/
        self.bronze_market_dir = bronze_market_dir or settings.raw_market_dir
        self.bronze_news_dir = bronze_news_dir or settings.raw_news_dir
        self.silver_market_dir = silver_market_dir or settings.silver_market_dir
        self.silver_news_dir = silver_news_dir or settings.silver_news_dir
        self.gold_returns_dir = gold_returns_dir or settings.gold_returns_dir
        self.gold_metrics_dir = gold_metrics_dir or settings.gold_metrics_dir

        self.ensure_lake_directories()

    def ensure_lake_directories(self) -> None:
        """Creates all storage tier directories if not existing."""
        for d in (
            self.bronze_market_dir,
            self.bronze_news_dir,
            self.silver_market_dir,
            self.silver_news_dir,
            self.gold_returns_dir,
            self.gold_metrics_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # BRONZE -> SILVER PROMOTION
    # =========================================================================

    def promote_bronze_to_silver_market(self) -> int:
        """
        Reads raw Bronze market JSON payloads, normalizes types, deduplicates records
        by (symbol, trading_date), creates partition columns (year, month),
        and writes an optimized Apache Parquet dataset to the Silver layer.

        Returns:
            Number of clean records written to Silver.
        """
        logger.info(f"Scanning Bronze market files in: {self.bronze_market_dir}")
        raw_files = sorted(self.bronze_market_dir.glob("*.json"))

        if not raw_files:
            # Also check fallback data/bronze/market_data
            alt_dir = settings.bronze_market_dir
            if alt_dir.exists():
                raw_files = sorted(alt_dir.glob("*.json"))

        if not raw_files:
            logger.warning("No Bronze market data files found to promote.")
            return 0

        all_records: List[Dict[str, Any]] = []
        for file_path in raw_files:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = json.load(f)
                records = content.get("data", [])
                all_records.extend(records)
            except Exception as e:
                logger.error(f"Error reading Bronze file {file_path.name}: {e}")

        if not all_records:
            logger.warning("No market records found inside Bronze files.")
            return 0

        df = pd.DataFrame(all_records)

        # Standardize and clean types
        df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.strftime("%Y-%m-%d")
        df["open"] = pd.to_numeric(df["open"], errors="coerce")
        df["high"] = pd.to_numeric(df["high"], errors="coerce")
        df["low"] = pd.to_numeric(df["low"], errors="coerce")
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df["adjusted_close"] = pd.to_numeric(df["adjusted_close"], errors="coerce")
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0).astype("int64")
        df["is_synthetic"] = df.get("is_synthetic", False).astype(bool)

        # Drop any incomplete rows
        df = df.dropna(subset=["symbol", "trading_date", "close"])

        # Deduplicate by (symbol, trading_date), keeping the latest record
        df = df.drop_duplicates(subset=["symbol", "trading_date"], keep="last")

        # Sort chronologically by symbol and date
        df = df.sort_values(by=["symbol", "trading_date"]).reset_index(drop=True)

        # Derive partition columns
        dates = pd.to_datetime(df["trading_date"])
        df["year"] = dates.dt.year.astype(int)
        df["month"] = dates.dt.month.astype(int)

        # Write partitioned Parquet dataset
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_to_dataset(
            table=table,
            root_path=str(self.silver_market_dir),
            partition_cols=["year", "month"],
            compression="snappy",
            existing_data_behavior="overwrite_or_ignore",
        )

        logger.info(
            f"Promoted {len(df)} market records to Silver Parquet layer at: {self.silver_market_dir}"
        )
        return len(df)

    def promote_bronze_to_silver_news(self) -> int:
        """
        Reads raw Bronze news JSON payloads, deduplicates by content_hash,
        normalizes published timestamps, standardizes company entities,
        and writes partitioned Parquet dataset to the Silver layer.

        Returns:
            Number of clean records written to Silver.
        """
        logger.info(f"Scanning Bronze news files in: {self.bronze_news_dir}")
        raw_files = sorted(self.bronze_news_dir.glob("*.json"))

        if not raw_files:
            alt_dir = settings.bronze_news_dir
            if alt_dir.exists():
                raw_files = sorted(alt_dir.glob("*.json"))

        if not raw_files:
            logger.warning("No Bronze news files found to promote.")
            return 0

        all_records: List[Dict[str, Any]] = []
        for file_path in raw_files:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = json.load(f)
                records = content.get("data", [])
                all_records.extend(records)
            except Exception as e:
                logger.error(f"Error reading Bronze news file {file_path.name}: {e}")

        if not all_records:
            logger.warning("No news records found inside Bronze files.")
            return 0

        df = pd.DataFrame(all_records)

        # Deduplicate by content_hash
        df = df.drop_duplicates(subset=["content_hash"], keep="last")

        # Standardize publication timestamp
        pub_dt = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
        # Fallback missing dates to current UTC
        pub_dt = pub_dt.fillna(pd.Timestamp.now(tz=timezone.utc))
        df["published_at"] = pub_dt.dt.strftime("%Y-%m-%d %H:%M:%S")

        # Ensure associated_companies is a clean string for Parquet compatibility
        if "associated_companies" in df.columns:
            df["associated_companies"] = df["associated_companies"].apply(
                lambda x: ",".join(x) if isinstance(x, list) else (str(x) if x else "")
            )

        # Derive partition columns
        df["year"] = pub_dt.dt.year.astype(int)
        df["month"] = pub_dt.dt.month.astype(int)

        # Ensure text fields are string
        for col in ["title", "description", "article_url", "source", "source_domain", "event_category"]:
            if col in df.columns:
                df[col] = df[col].fillna("").astype(str)

        # Write partitioned Parquet dataset
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_to_dataset(
            table=table,
            root_path=str(self.silver_news_dir),
            partition_cols=["year", "month"],
            compression="snappy",
            existing_data_behavior="overwrite_or_ignore",
        )

        logger.info(
            f"Promoted {len(df)} news articles to Silver Parquet layer at: {self.silver_news_dir}"
        )
        return len(df)

    # =========================================================================
    # SILVER -> GOLD TRANSFORMATION (ANALYTICS-READY)
    # =========================================================================

    def build_gold_daily_returns(self) -> int:
        """
        Generates analytics-ready daily returns and rolling metrics from Silver stock prices.
        Computes day-over-day return, log return, 5-day rolling volatility, and 5-day volume MA.

        Returns:
            Number of analytics records written to Gold.
        """
        silver_df = self.read_silver_market()
        if silver_df.empty:
            logger.warning("Cannot build Gold daily returns: Silver stock prices dataset is empty.")
            return 0

        # Group by symbol and calculate metrics chronologically
        computed_dfs: List[pd.DataFrame] = []
        for symbol, group in silver_df.groupby("symbol"):
            g = group.sort_values("trading_date").copy()
            # Daily percentage return: (Close_t - Close_{t-1}) / Close_{t-1}
            g["daily_return"] = g["close"].pct_change().round(6)
            # Daily log return: ln(Close_t / Close_{t-1})
            g["log_return"] = np.log(g["close"] / g["close"].shift(1)).round(6)
            # 5-day rolling volatility (annualized approx * sqrt(252))
            g["volatility_5d"] = (g["daily_return"].rolling(window=5, min_periods=1).std() * np.sqrt(252)).round(6)
            # 5-day moving average volume
            g["volume_ma_5d"] = g["volume"].rolling(window=5, min_periods=1).mean().round(0)
            # Daily intra-day spread
            g["price_spread"] = (g["high"] - g["low"]).round(4)
            g["price_spread_pct"] = ((g["high"] - g["low"]) / g["close"]).round(6)
            computed_dfs.append(g)

        gold_df = pd.concat(computed_dfs, ignore_index=True)

        # Write to Gold Parquet storage
        target_path = self.gold_returns_dir / "daily_returns.parquet"
        gold_df.to_parquet(target_path, index=False, compression="snappy")

        logger.info(
            f"Built Gold daily returns dataset ({len(gold_df)} records) -> {target_path}"
        )
        return len(gold_df)

    def build_gold_company_metrics(self) -> int:
        """
        Builds aggregated company metrics by cross-joining stock prices and news analytics.
        Produces company-level summary: latest close price, price range, article count,
        and primary corporate event distribution.

        Returns:
            Number of company metric records written to Gold.
        """
        silver_market = self.read_silver_market()
        silver_news = self.read_silver_news()

        metrics: List[Dict[str, Any]] = []

        for symbol, name in settings.companies.items():
            comp_prices = silver_market[silver_market["symbol"] == symbol] if not silver_market.empty else pd.DataFrame()
            latest_price = None
            avg_volume = None
            if not comp_prices.empty:
                latest_record = comp_prices.sort_values("trading_date").iloc[-1]
                latest_price = float(latest_record["close"])
                avg_volume = float(comp_prices["volume"].mean())

            # Count news mentioning this company
            article_count = 0
            event_counts: Dict[str, int] = {}
            if not silver_news.empty and "associated_companies" in silver_news.columns:
                matched_articles = silver_news[
                    silver_news["associated_companies"].str.contains(rf"\b{symbol}\b", case=False, na=False)
                ]
                article_count = len(matched_articles)
                if article_count > 0 and "event_category" in matched_articles.columns:
                    event_counts = matched_articles["event_category"].value_counts().to_dict()

            metrics.append({
                "symbol": symbol,
                "company_name": name,
                "latest_close": latest_price,
                "avg_volume": round(avg_volume, 0) if avg_volume is not None else None,
                "total_news_mentions": article_count,
                "earnings_events": event_counts.get("EARNINGS", 0),
                "contract_events": event_counts.get("CONTRACTS", 0),
                "m_and_a_events": event_counts.get("M_AND_A", 0),
                "dividend_events": event_counts.get("DIVIDENDS_BUYBACKS", 0),
                "management_events": event_counts.get("MANAGEMENT", 0),
                "computed_at": datetime.now(timezone.utc).isoformat(),
            })

        gold_metrics_df = pd.DataFrame(metrics)
        target_path = self.gold_metrics_dir / "company_metrics.parquet"
        gold_metrics_df.to_parquet(target_path, index=False, compression="snappy")

        logger.info(
            f"Built Gold company metrics dataset ({len(gold_metrics_df)} companies) -> {target_path}"
        )
        return len(gold_metrics_df)

    # =========================================================================
    # HIGH-PERFORMANCE READERS
    # =========================================================================

    def read_silver_market(
        self,
        symbol: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Reads Silver stock prices Parquet dataset with optional symbol and date filtering.
        """
        if not self.silver_market_dir.exists():
            return pd.DataFrame()

        parquet_files = list(self.silver_market_dir.glob("**/*.parquet"))
        if not parquet_files:
            return pd.DataFrame()

        try:
            df = pd.read_parquet(self.silver_market_dir)
            if symbol and not df.empty:
                df = df[df["symbol"] == symbol.upper()]
            if start_date and not df.empty:
                df = df[df["trading_date"] >= start_date]
            if end_date and not df.empty:
                df = df[df["trading_date"] <= end_date]
            return df
        except Exception as e:
            logger.error(f"Error reading Silver market Parquet: {e}")
            return pd.DataFrame()

    def read_silver_news(
        self,
        company_symbol: Optional[str] = None,
        event_category: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Reads Silver news articles Parquet dataset with optional filtering.
        """
        if not self.silver_news_dir.exists():
            return pd.DataFrame()

        parquet_files = list(self.silver_news_dir.glob("**/*.parquet"))
        if not parquet_files:
            return pd.DataFrame()

        try:
            df = pd.read_parquet(self.silver_news_dir)
            if company_symbol and not df.empty and "associated_companies" in df.columns:
                df = df[df["associated_companies"].str.contains(rf"\b{company_symbol}\b", case=False, na=False)]
            if event_category and not df.empty and "event_category" in df.columns:
                df = df[df["event_category"] == event_category.upper()]
            return df
        except Exception as e:
            logger.error(f"Error reading Silver news Parquet: {e}")
            return pd.DataFrame()

    def read_gold_returns(self, symbol: Optional[str] = None) -> pd.DataFrame:
        """Reads Gold daily returns dataset."""
        file_path = self.gold_returns_dir / "daily_returns.parquet"
        if not file_path.exists():
            return pd.DataFrame()
        df = pd.read_parquet(file_path)
        if symbol and not df.empty:
            df = df[df["symbol"] == symbol.upper()]
        return df

    def read_gold_company_metrics(self) -> pd.DataFrame:
        """Reads Gold company summary metrics dataset."""
        file_path = self.gold_metrics_dir / "company_metrics.parquet"
        if not file_path.exists():
            return pd.DataFrame()
        return pd.read_parquet(file_path)

    # =========================================================================
    # LAKE VALIDATION & MONITORING
    # =========================================================================

    def validate_lake(self) -> LakeValidationReport:
        """
        Inspects the entire local Medallion Data Lake for health, file counts,
        record counts, and schema integrity.
        """
        report = LakeValidationReport()

        # Check Bronze files
        bronze_m = list(self.bronze_market_dir.glob("*.json"))
        bronze_n = list(self.bronze_news_dir.glob("*.json"))
        report.bronze_market_files = len(bronze_m)
        report.bronze_news_files = len(bronze_n)

        # Check Silver Market
        silver_m_df = self.read_silver_market()
        report.silver_market_records = len(silver_m_df)
        if not silver_m_df.empty:
            required_cols = {"symbol", "trading_date", "open", "high", "low", "close", "volume"}
            missing = required_cols - set(silver_m_df.columns)
            if missing:
                report.errors.append(f"Silver market data missing required columns: {missing}")
                report.is_healthy = False

        # Check Silver News
        silver_n_df = self.read_silver_news()
        report.silver_news_records = len(silver_n_df)
        if not silver_n_df.empty:
            required_news_cols = {"content_hash", "title", "article_url", "source"}
            missing_news = required_news_cols - set(silver_n_df.columns)
            if missing_news:
                report.errors.append(f"Silver news missing required columns: {missing_news}")
                report.is_healthy = False

        # Check Gold Datasets
        gold_ret_df = self.read_gold_returns()
        report.gold_returns_records = len(gold_ret_df)

        gold_met_df = self.read_gold_company_metrics()
        report.gold_metrics_records = len(gold_met_df)

        # Discover partitions
        report.partitions = {
            "silver_market": [p.name for p in self.silver_market_dir.glob("*") if p.is_dir()],
            "silver_news": [p.name for p in self.silver_news_dir.glob("*") if p.is_dir()],
        }

        return report
