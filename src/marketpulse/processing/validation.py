"""
Data validation rules and schema enforcement for MarketPulse.

Enforces financial integrity constraints, separates fatal violations
from unusual/anomalous observations, and supports batch validation.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import urllib.parse
from marketpulse.processing.cleaning import normalize_date


@dataclass
class ValidationViolation:
    """Represents a rule breach during validation."""

    rule_name: str
    message: str
    is_fatal: bool = True  # Fatal breaches result in quarantine; non-fatal are anomalies


@dataclass
class ValidationResult:
    """Container for batch validation outcomes."""

    valid_records: List[Dict[str, Any]] = field(default_factory=list)
    quarantined_records: List[Dict[str, Any]] = field(default_factory=list)
    anomalous_records: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def total_count(self) -> int:
        return len(self.valid_records) + len(self.quarantined_records)

    @property
    def valid_count(self) -> int:
        return len(self.valid_records)

    @property
    def quarantined_count(self) -> int:
        return len(self.quarantined_records)

    @property
    def anomaly_count(self) -> int:
        return len(self.anomalous_records)


def validate_market_record(record: Dict[str, Any]) -> List[ValidationViolation]:
    """
    Validates a single market OHLCV record against financial consistency rules.

    Distinguishes between:
      - Fatal violations: mathematically impossible data (e.g. High < Low, Negative prices)
      - Non-fatal anomalies: unusual market behavior (e.g. 0 volume on equities, extreme spread)
    """
    violations: List[ValidationViolation] = []

    # 1. Symbol validation (Fatal)
    symbol = record.get("symbol")
    if not symbol or not isinstance(symbol, str) or not symbol.strip():
        violations.append(
            ValidationViolation(
                rule_name="missing_symbol",
                message="Record missing valid symbol ticker identifier.",
                is_fatal=True,
            )
        )

    # 2. Date validation (Fatal)
    raw_date = record.get("trading_date")
    try:
        normalize_date(raw_date)
    except Exception as e:
        violations.append(
            ValidationViolation(
                rule_name="invalid_date",
                message=f"Invalid trading date format '{raw_date}': {e}",
                is_fatal=True,
            )
        )

    # 3. Numeric price checks (Fatal)
    price_fields = ["open", "high", "low", "close"]
    prices: Dict[str, float] = {}

    for pf in price_fields:
        val = record.get(pf)
        try:
            num = float(val)
            if num <= 0 or not (num == num):  # Check positive and not NaN
                violations.append(
                    ValidationViolation(
                        rule_name=f"non_positive_{pf}",
                        message=f"Field '{pf}' must be strictly positive, got {val}.",
                        is_fatal=True,
                    )
                )
            else:
                prices[pf] = num
        except (TypeError, ValueError):
            violations.append(
                ValidationViolation(
                    rule_name=f"unparseable_{pf}",
                    message=f"Field '{pf}' must be a numeric value, got {val}.",
                    is_fatal=True,
                )
            )

    # 4. OHLC structural integrity (Fatal)
    if len(prices) == 4:
        o, h, l, c = prices["open"], prices["high"], prices["low"], prices["close"]

        if h < l:
            violations.append(
                ValidationViolation(
                    rule_name="high_below_low",
                    message=f"High price ({h}) cannot be lower than Low price ({l}).",
                    is_fatal=True,
                )
            )

        if h < o or h < c:
            violations.append(
                ValidationViolation(
                    rule_name="high_not_maximum",
                    message=f"High price ({h}) must be >= Open ({o}) and Close ({c}).",
                    is_fatal=True,
                )
            )

        if l > o or l > c:
            violations.append(
                ValidationViolation(
                    rule_name="low_not_minimum",
                    message=f"Low price ({l}) must be <= Open ({o}) and Close ({c}).",
                    is_fatal=True,
                )
            )

        # 5. Anomaly check: Extreme intraday price spread (Non-fatal warning)
        spread_ratio = (h - l) / c
        if spread_ratio > 0.25:  # Intraday swing > 25%
            violations.append(
                ValidationViolation(
                    rule_name="extreme_intraday_swing",
                    message=f"Unusual intraday spread ratio {round(spread_ratio * 100, 2)}% (>25%).",
                    is_fatal=False,
                )
            )

    # 6. Volume validation
    vol = record.get("volume")
    try:
        vol_num = int(vol)
        if vol_num < 0:
            violations.append(
                ValidationViolation(
                    rule_name="negative_volume",
                    message=f"Trading volume cannot be negative, got {vol_num}.",
                    is_fatal=True,
                )
            )
        elif vol_num == 0 and record.get("exchange") == "NSE":
            # Non-fatal anomaly: zero volume on an active NSE equity
            violations.append(
                ValidationViolation(
                    rule_name="zero_equity_volume",
                    message=f"Zero trading volume observed for equity {symbol}.",
                    is_fatal=False,
                )
            )
    except (TypeError, ValueError):
        violations.append(
            ValidationViolation(
                rule_name="unparseable_volume",
                message=f"Volume must be an integer, got {vol}.",
                is_fatal=True,
            )
        )

    return violations


def validate_news_record(record: Dict[str, Any]) -> List[ValidationViolation]:
    """
    Validates a news article record for required textual and metadata attributes.
    """
    violations: List[ValidationViolation] = []

    # Title check (Fatal)
    title = record.get("title")
    if not title or not isinstance(title, str) or len(title.strip()) < 5:
        violations.append(
            ValidationViolation(
                rule_name="empty_or_short_title",
                message=f"Article title too short or empty: '{title}'.",
                is_fatal=True,
            )
        )

    # URL check (Fatal)
    url = record.get("article_url")
    if not url or not isinstance(url, str):
        violations.append(
            ValidationViolation(
                rule_name="missing_url",
                message="Article URL is missing.",
                is_fatal=True,
            )
        )
    else:
        parsed_url = urllib.parse.urlparse(url)
        if not (parsed_url.scheme in ("http", "https") and parsed_url.netloc):
            violations.append(
                ValidationViolation(
                    rule_name="malformed_url",
                    message=f"Malformed article URL: '{url}'.",
                    is_fatal=True,
                )
            )

    # Content hash check (Fatal)
    content_hash = record.get("content_hash")
    if not content_hash or not isinstance(content_hash, str) or len(content_hash) != 64:
        violations.append(
            ValidationViolation(
                rule_name="invalid_content_hash",
                message=f"Content hash must be a 64-char SHA-256 hex string, got '{content_hash}'.",
                is_fatal=True,
            )
        )

    return violations


def validate_market_batch(records: List[Dict[str, Any]]) -> ValidationResult:
    """
    Validates a batch of market OHLCV records, sorting into valid, quarantined,
    and anomalous buckets.
    """
    result = ValidationResult()

    for record in records:
        violations = validate_market_record(record)
        fatal_violations = [v for v in violations if v.is_fatal]
        anomalies = [v for v in violations if not v.is_fatal]

        if fatal_violations:
            quarantine_item = record.copy()
            quarantine_item["_quarantine_reasons"] = [
                {"rule": v.rule_name, "message": v.message} for v in fatal_violations
            ]
            result.quarantined_records.append(quarantine_item)
        else:
            valid_item = record.copy()
            if anomalies:
                valid_item["_anomalies"] = [
                    {"rule": v.rule_name, "message": v.message} for v in anomalies
                ]
                valid_item["is_anomalous"] = True
                result.anomalous_records.append(valid_item)
            else:
                valid_item["is_anomalous"] = False

            result.valid_records.append(valid_item)

    return result


def validate_news_batch(records: List[Dict[str, Any]]) -> ValidationResult:
    """
    Validates a batch of news articles, sorting into valid and quarantined buckets.
    """
    result = ValidationResult()

    for record in records:
        violations = validate_news_record(record)
        fatal_violations = [v for v in violations if v.is_fatal]

        if fatal_violations:
            quarantine_item = record.copy()
            quarantine_item["_quarantine_reasons"] = [
                {"rule": v.rule_name, "message": v.message} for v in fatal_violations
            ]
            result.quarantined_records.append(quarantine_item)
        else:
            result.valid_records.append(record.copy())

    return result
