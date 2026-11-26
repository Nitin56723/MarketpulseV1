"""
End-to-end data processing and transformation pipeline for MarketPulse.

Orchestrates cleaning, validation, quarantine of rejected records,
feature enrichment, and preparation of certified Silver datasets.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from marketpulse.config import settings
from marketpulse.processing.cleaning import (
    clean_text_field,
    normalize_date,
    normalize_timestamp_utc,
    deduplicate_records,
)
from marketpulse.processing.validation import (
    validate_market_batch,
    validate_news_batch,
    ValidationResult,
)
from marketpulse.processing.quarantine import QuarantineManager
from marketpulse.processing.enrichment import enrich_market_data, enrich_news_data
from marketpulse.storage.data_lake import DataLake

logger = logging.getLogger("marketpulse.processing.pipeline")


@dataclass
class ProcessingSummary:
    """Summary metrics of a processing and transformation pipeline execution."""

    executed_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    market_input_records: int = 0
    market_valid_records: int = 0
    market_quarantined_records: int = 0
    market_anomalies_flagged: int = 0

    news_input_records: int = 0
    news_valid_records: int = 0
    news_quarantined_records: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "executed_at": self.executed_at,
            "market_data": {
                "input_records": self.market_input_records,
                "valid_records": self.market_valid_records,
                "quarantined_records": self.market_quarantined_records,
                "anomalies_flagged": self.market_anomalies_flagged,
            },
            "news_data": {
                "input_records": self.news_input_records,
                "valid_records": self.news_valid_records,
                "quarantined_records": self.news_quarantined_records,
            },
        }


class ProcessingPipeline:
    """Executes data cleaning, validation, quarantine, and enrichment."""

    def __init__(
        self,
        quarantine_manager: Optional[QuarantineManager] = None,
        data_lake: Optional[DataLake] = None,
    ) -> None:
        self.quarantine_manager = quarantine_manager or QuarantineManager()
        self.lake = data_lake or DataLake()

    def process_market_records(
        self,
        raw_records: List[Dict[str, Any]],
        run_id: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, int, int]:
        """
        Cleans, deduplicates, validates, quarantines, and enriches market records.

        Returns:
            Tuple of (enriched_clean_dataframe, quarantined_count, anomalies_count)
        """
        if not raw_records:
            return pd.DataFrame(), 0, 0

        # 1. Clean individual records
        cleaned_records: List[Dict[str, Any]] = []
        for r in raw_records:
            item = r.copy()
            item["symbol"] = str(item.get("symbol", "")).strip().upper()
            try:
                item["trading_date"] = normalize_date(item.get("trading_date"))
            except Exception:
                pass  # Validation step will catch unparseable dates
            cleaned_records.append(item)

        # 2. Deduplicate on (symbol, trading_date)
        deduped = deduplicate_records(cleaned_records, key_fields=["symbol", "trading_date"])

        # 3. Validate batch
        val_result: ValidationResult = validate_market_batch(deduped)

        # 4. Route rejected records to quarantine
        quarantined_count = len(val_result.quarantined_records)
        if quarantined_count > 0:
            self.quarantine_manager.quarantine_records(
                dataset_type="market_data",
                rejected_records=val_result.quarantined_records,
                run_id=run_id,
            )

        # 5. Enrich valid records
        valid_df = pd.DataFrame(val_result.valid_records)
        if not valid_df.empty:
            enriched_df = enrich_market_data(valid_df)
        else:
            enriched_df = pd.DataFrame()

        return enriched_df, quarantined_count, val_result.anomaly_count

    def process_news_records(
        self,
        raw_records: List[Dict[str, Any]],
        run_id: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, int]:
        """
        Cleans text, deduplicates, validates, quarantines, and enriches news articles.

        Returns:
            Tuple of (enriched_clean_dataframe, quarantined_count)
        """
        if not raw_records:
            return pd.DataFrame(), 0

        # 1. Clean textual attributes
        cleaned_records: List[Dict[str, Any]] = []
        for r in raw_records:
            item = r.copy()
            item["title"] = clean_text_field(item.get("title"))
            item["description"] = clean_text_field(item.get("description"))
            item["published_at"] = normalize_timestamp_utc(item.get("published_at"))
            cleaned_records.append(item)

        # 2. Deduplicate on content_hash
        deduped = deduplicate_records(cleaned_records, key_fields=["content_hash"])

        # 3. Validate batch
        val_result: ValidationResult = validate_news_batch(deduped)

        # 4. Route rejected records to quarantine
        quarantined_count = len(val_result.quarantined_records)
        if quarantined_count > 0:
            self.quarantine_manager.quarantine_records(
                dataset_type="news",
                rejected_records=val_result.quarantined_records,
                run_id=run_id,
            )

        # 5. Enrich valid records
        valid_df = pd.DataFrame(val_result.valid_records)
        if not valid_df.empty:
            enriched_df = enrich_news_data(valid_df)
        else:
            enriched_df = pd.DataFrame()

        return enriched_df, quarantined_count

    def run_on_bronze_lake(self) -> ProcessingSummary:
        """
        Executes complete cleaning, validation, quarantine, and enrichment on all
        landing Bronze payloads, writing certified Parquet datasets into the Silver tier.
        """
        summary = ProcessingSummary()
        logger.info("Executing ProcessingPipeline across Bronze storage layer...")

        # 1. Process Market Data
        raw_market_files = sorted(self.lake.bronze_market_dir.glob("*.json"))
        raw_market_records: List[Dict[str, Any]] = []
        for mf in raw_market_files:
            try:
                with open(mf, "r", encoding="utf-8") as f:
                    content = json.load(f)
                raw_market_records.extend(content.get("data", []))
            except Exception as e:
                logger.error(f"Error loading {mf.name}: {e}")

        summary.market_input_records = len(raw_market_records)
        clean_market_df, m_quarantine, m_anomalies = self.process_market_records(
            raw_market_records
        )
        summary.market_valid_records = len(clean_market_df)
        summary.market_quarantined_records = m_quarantine
        summary.market_anomalies_flagged = m_anomalies

        if not clean_market_df.empty:
            # Write to Silver Parquet partitioned by year/month
            dates = pd.to_datetime(clean_market_df["trading_date"])
            clean_market_df["year"] = dates.dt.year.astype(int)
            clean_market_df["month"] = dates.dt.month.astype(int)

            table = pa.Table.from_pandas(clean_market_df, preserve_index=False)
            pq.write_to_dataset(
                table=table,
                root_path=str(self.lake.silver_market_dir),
                partition_cols=["year", "month"],
                compression="snappy",
                existing_data_behavior="overwrite_or_ignore",
            )

        # 2. Process News Data
        raw_news_files = sorted(self.lake.bronze_news_dir.glob("*.json"))
        raw_news_records: List[Dict[str, Any]] = []
        for nf in raw_news_files:
            try:
                with open(nf, "r", encoding="utf-8") as f:
                    content = json.load(f)
                raw_news_records.extend(content.get("data", []))
            except Exception as e:
                logger.error(f"Error loading {nf.name}: {e}")

        summary.news_input_records = len(raw_news_records)
        clean_news_df, n_quarantine = self.process_news_records(raw_news_records)
        summary.news_valid_records = len(clean_news_df)
        summary.news_quarantined_records = n_quarantine

        if not clean_news_df.empty:
            dates = pd.to_datetime(clean_news_df["published_at"], utc=True)
            clean_news_df["year"] = dates.dt.year.astype(int)
            clean_news_df["month"] = dates.dt.month.astype(int)

            # Ensure list columns converted to string for Parquet
            if "associated_companies" in clean_news_df.columns:
                clean_news_df["associated_companies"] = clean_news_df["associated_companies"].apply(
                    lambda x: ",".join(x) if isinstance(x, list) else (str(x) if x else "")
                )

            table = pa.Table.from_pandas(clean_news_df, preserve_index=False)
            pq.write_to_dataset(
                table=table,
                root_path=str(self.lake.silver_news_dir),
                partition_cols=["year", "month"],
                compression="snappy",
                existing_data_behavior="overwrite_or_ignore",
            )

        # 3. Update Gold Layer Analytics
        self.lake.build_gold_daily_returns()
        self.lake.build_gold_company_metrics()

        logger.info(
            f"ProcessingPipeline finished: {summary.market_valid_records} market records, "
            f"{summary.news_valid_records} news records, "
            f"{summary.market_quarantined_records + summary.news_quarantined_records} quarantined."
        )
        return summary
