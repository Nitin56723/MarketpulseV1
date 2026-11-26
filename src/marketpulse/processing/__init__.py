"""
Data cleaning, validation, enrichment, and quarantine module for MarketPulse.
"""

from marketpulse.processing.cleaning import (
    clean_text_field,
    normalize_date,
    normalize_timestamp_utc,
    normalize_company_name,
    deduplicate_records,
)
from marketpulse.processing.validation import (
    ValidationViolation,
    ValidationResult,
    validate_market_record,
    validate_news_record,
    validate_market_batch,
    validate_news_batch,
)
from marketpulse.processing.quarantine import QuarantineManager
from marketpulse.processing.enrichment import enrich_market_data, enrich_news_data
from marketpulse.processing.processing_pipeline import ProcessingPipeline, ProcessingSummary

__all__ = [
    "clean_text_field",
    "normalize_date",
    "normalize_timestamp_utc",
    "normalize_company_name",
    "deduplicate_records",
    "ValidationViolation",
    "ValidationResult",
    "validate_market_record",
    "validate_news_record",
    "validate_market_batch",
    "validate_news_batch",
    "QuarantineManager",
    "enrich_market_data",
    "enrich_news_data",
    "ProcessingPipeline",
    "ProcessingSummary",
]
