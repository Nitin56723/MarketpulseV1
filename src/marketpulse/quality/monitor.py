"""
Master Data Quality Monitor orchestrating schema validation, freshness, completeness,
distribution drift, and quality score computation.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import pandera.pandas as pa
from sqlalchemy import text

from marketpulse.config import Settings
from marketpulse.quality.drift import DistributionDriftResult, DriftDetector
from marketpulse.quality.freshness import FreshnessMonitor, FreshnessReport
from marketpulse.quality.schemas import MarketDataSchema, NewsDataSchema
from marketpulse.storage.data_lake import DataLake
from marketpulse.warehouse.database import DatabaseManager, get_database_manager

logger = logging.getLogger(__name__)


@dataclass
class QualityReport:
    """Comprehensive health, SLA, schema, and completeness audit report."""
    evaluated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    overall_status: str = "PASS"  # PASS, WARNING, FAIL
    quality_score: float = 100.0   # 0 to 100%
    freshness: Optional[Dict[str, Any]] = None
    completeness: Dict[str, Any] = field(default_factory=dict)
    schema_validation: Dict[str, Any] = field(default_factory=dict)
    drift: Dict[str, Any] = field(default_factory=dict)
    alerts: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evaluated_at": self.evaluated_at,
            "overall_status": self.overall_status,
            "quality_score": round(self.quality_score, 1),
            "freshness": self.freshness,
            "completeness": self.completeness,
            "schema_validation": self.schema_validation,
            "drift": self.drift,
            "alerts": self.alerts,
        }


class DataQualityMonitor:
    """
    Executes automated data quality and integrity audits across the data platform.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        db_manager: Optional[DatabaseManager] = None,
        reports_dir: Optional[Path] = None,
    ) -> None:
        self.settings = settings or Settings()
        self.db = db_manager or get_database_manager()
        self.reports_dir = reports_dir or (self.settings.data_dir / "reports")
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.lake = DataLake()
        self.freshness_monitor = FreshnessMonitor(db_manager=self.db)
        self.drift_detector = DriftDetector()

    def audit_pandera_schemas(self) -> Dict[str, Any]:
        """Validates current Silver datasets against strict Pandera schemas."""
        results: Dict[str, Any] = {}

        # 1. Validate Market Data
        silver_market = self.lake.read_silver_market()
        if not silver_market.empty:
            try:
                MarketDataSchema.validate(silver_market, lazy=True)
                results["market_data"] = {"status": "VALID", "errors": []}
            except pa.errors.SchemaErrors as exc:
                err_msgs = [f"{e['column']}: {e['check']}" for e in exc.failure_cases.to_dict(orient="records")[:5]]
                results["market_data"] = {"status": "INVALID", "errors": err_msgs}
        else:
            results["market_data"] = {"status": "EMPTY", "errors": ["No Silver market records found."]}

        # 2. Validate News Data
        silver_news = self.lake.read_silver_news()
        if not silver_news.empty:
            try:
                NewsDataSchema.validate(silver_news, lazy=True)
                results["news_data"] = {"status": "VALID", "errors": []}
            except pa.errors.SchemaErrors as exc:
                err_msgs = [f"{e['column']}: {e['check']}" for e in exc.failure_cases.to_dict(orient="records")[:5]]
                results["news_data"] = {"status": "INVALID", "errors": err_msgs}
        else:
            results["news_data"] = {"status": "EMPTY", "errors": ["No Silver news records found."]}

        return results

    def audit_completeness(self) -> Dict[str, Any]:
        """
        Audits ticker coverage (all 7 tracked stocks + benchmark)
        and null rates across warehouse fact tables.
        """
        tracked = list(self.settings.tracked_symbols) + [self.settings.benchmark_symbol]

        query = """
            SELECT c.symbol, COUNT(f.price_key) AS price_count
            FROM dim_company c
            LEFT JOIN fact_stock_prices f ON c.company_key = f.company_key
            GROUP BY c.symbol
        """
        symbol_counts: Dict[str, int] = {}
        with self.db.engine.connect() as conn:
            for row in conn.execute(text(query)).fetchall():
                symbol_counts[str(row[0])] = int(row[1])

        missing_symbols = [s for s in tracked if symbol_counts.get(s, 0) == 0]
        coverage_pct = round((len(tracked) - len(missing_symbols)) / len(tracked) * 100.0, 1)

        return {
            "target_symbols_count": len(tracked),
            "covered_symbols_count": len(tracked) - len(missing_symbols),
            "missing_symbols": missing_symbols,
            "coverage_percentage": coverage_pct,
            "symbol_record_counts": symbol_counts,
        }

    def audit_drift(self) -> Dict[str, Any]:
        """
        Detects distribution shift in daily returns comparing earlier vs recent periods.
        """
        gold_returns = self.lake.read_gold_returns()
        if gold_returns.empty or "daily_return" not in gold_returns.columns:
            return {"status": "INSUFFICIENT_DATA", "message": "No gold daily returns dataset."}

        returns = gold_returns["daily_return"].dropna().values
        if len(returns) < 10:
            return {"status": "INSUFFICIENT_DATA", "message": f"Only {len(returns)} return points available."}

        # Compare first half vs second half
        mid = len(returns) // 2
        ref_returns = returns[:mid]
        curr_returns = returns[mid:]

        drift_res: DistributionDriftResult = self.drift_detector.detect_distribution_drift(
            reference_series=ref_returns,
            current_series=curr_returns,
            feature_name="gold_daily_return",
        )

        return {
            "status": "DRIFTED" if drift_res.is_drifted else "STABLE",
            "ks_statistic": drift_res.ks_statistic,
            "p_value": drift_res.p_value,
            "reference_mean": drift_res.reference_mean,
            "current_mean": drift_res.current_mean,
            "message": drift_res.message,
        }

    def run_full_quality_audit(self) -> QualityReport:
        """
        Executes end-to-end data quality audit, computes overall health score,
        and saves audit report to disk.
        """
        logger.info("Executing comprehensive Data Quality & Pipeline Audit...")
        report = QualityReport()
        deductions = 0.0

        # 1. Freshness Audit
        fresh_report = self.freshness_monitor.run_freshness_audit()
        report.freshness = fresh_report.to_dict()
        if not fresh_report.is_all_fresh:
            for alert in fresh_report.alerts:
                report.alerts.append(alert)
                deductions += 15.0

        # 2. Schema Validation (Pandera)
        schema_res = self.audit_pandera_schemas()
        report.schema_validation = schema_res
        for ds, res in schema_res.items():
            if res.get("status") == "INVALID":
                report.alerts.append(f"[SCHEMA_ERROR] {ds} failed Pandera contract: {res.get('errors')}")
                deductions += 25.0

        # 3. Completeness Audit
        comp_res = self.audit_completeness()
        report.completeness = comp_res
        if comp_res.get("missing_symbols"):
            report.alerts.append(
                f"[INCOMPLETE_COVERAGE] Missing prices for symbols: {comp_res.get('missing_symbols')}"
            )
            deductions += 20.0

        # 4. Drift Audit
        drift_res = self.audit_drift()
        report.drift = drift_res
        if drift_res.get("status") == "DRIFTED":
            report.alerts.append(f"[DRIFT_WARNING] {drift_res.get('message')}")
            deductions += 10.0

        # Compute Score
        final_score = max(0.0, min(100.0, 100.0 - deductions))
        report.quality_score = final_score

        if final_score >= 90.0:
            report.overall_status = "PASS"
        elif final_score >= 70.0:
            report.overall_status = "WARNING"
        else:
            report.overall_status = "FAIL"

        # Persist Quality Report
        timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        report_file = self.reports_dir / f"quality_report_{timestamp_str}.json"
        latest_file = self.reports_dir / "latest_quality_report.json"

        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2)

        with open(latest_file, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2)

        logger.info(
            f"Quality audit completed with status: {report.overall_status} "
            f"({report.quality_score:.1f}% health score). Saved to {latest_file}"
        )
        return report
