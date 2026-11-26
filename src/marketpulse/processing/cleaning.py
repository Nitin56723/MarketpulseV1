"""
Data cleaning and normalization functions for MarketPulse.
"""

from datetime import datetime, timezone
import html
import re
from typing import Any, Dict, List, Optional
import pandas as pd

from marketpulse.config import settings


def clean_text_field(text: Optional[str]) -> str:
    """
    Cleans raw text by stripping HTML tags, unescaping HTML entities,
    removing non-printable control characters, and normalizing whitespace.
    """
    if not text:
        return ""
    # Strip script and style blocks
    cleaned = re.sub(r"<(script|style).*?</\1>", "", str(text), flags=re.DOTALL | re.IGNORECASE)
    # Strip HTML tags
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    # Unescape HTML entities
    cleaned = html.unescape(cleaned)
    # Remove control characters except standard whitespace
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)
    # Collapse multiple whitespaces
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def normalize_date(date_val: Any) -> str:
    """
    Normalizes a date input (string, date, datetime) to standard YYYY-MM-DD string.

    Raises:
        ValueError: If input cannot be parsed as a valid calendar date.
    """
    if date_val is None:
        raise ValueError("Cannot normalize None date")

    if isinstance(date_val, str):
        date_str = date_val.strip()
        # Direct regex match for fast YYYY-MM-DD validation
        if re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
            # Validate calendar validity (e.g. leap year, valid month)
            parsed = datetime.strptime(date_str, "%Y-%m-%d")
            return parsed.strftime("%Y-%m-%d")

    # Generic parsing with pandas/datetime
    try:
        ts = pd.to_datetime(date_val)
        if pd.isna(ts):
            raise ValueError(f"Unparseable date value: {date_val}")
        return ts.strftime("%Y-%m-%d")
    except Exception as e:
        raise ValueError(f"Failed to normalize date '{date_val}': {e}") from e


def normalize_timestamp_utc(ts_val: Any) -> str:
    """
    Normalizes a timestamp to ISO 8601 UTC string: YYYY-MM-DDTHH:MM:SS+00:00.
    """
    if ts_val is None:
        return datetime.now(timezone.utc).isoformat()

    try:
        dt = pd.to_datetime(ts_val, utc=True)
        if pd.isna(dt):
            return datetime.now(timezone.utc).isoformat()
        return dt.isoformat()
    except Exception:
        return datetime.now(timezone.utc).isoformat()


def normalize_company_name(text: str) -> Optional[str]:
    """
    Matches text against company names and executive aliases to identify canonical symbol.
    Returns canonical ticker symbol (e.g. 'INFY') or None if no match found.
    """
    if not text:
        return None

    text_lower = text.lower()
    for symbol, aliases in settings.company_aliases.items():
        for alias in aliases:
            pattern = rf"\b{re.escape(alias.lower())}\b"
            if re.search(pattern, text_lower):
                return symbol
    return None


def deduplicate_records(
    records: List[Dict[str, Any]],
    key_fields: List[str],
) -> List[Dict[str, Any]]:
    """
    Deduplicates a list of dictionaries based on specified composite key fields.
    Preserves the latest occurrence when duplicate keys are encountered.
    """
    seen: Dict[tuple, Dict[str, Any]] = {}
    for r in records:
        key = tuple(r.get(k) for k in key_fields)
        seen[key] = r
    return list(seen.values())
