"""
Quarantine layer manager for MarketPulse.

Isolates, audits, and persists invalid or corrupt records that fail fatal
validation constraints, preventing silent data loss and supporting debugging.
"""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from marketpulse.config import settings

logger = logging.getLogger("marketpulse.processing.quarantine")


class QuarantineManager:
    """Manages rejected and quarantined record persistence and diagnostics."""

    def __init__(
        self,
        quarantine_market_dir: Optional[Path] = None,
        quarantine_news_dir: Optional[Path] = None,
    ) -> None:
        self.market_dir = quarantine_market_dir or settings.quarantine_market_dir
        self.news_dir = quarantine_news_dir or settings.quarantine_news_dir
        self.market_dir.mkdir(parents=True, exist_ok=True)
        self.news_dir.mkdir(parents=True, exist_ok=True)

    def quarantine_records(
        self,
        dataset_type: str,
        rejected_records: List[Dict[str, Any]],
        run_id: Optional[str] = None,
    ) -> Optional[Path]:
        """
        Saves rejected records with violation audit trails to the quarantine storage tier.

        Args:
            dataset_type: 'market_data' or 'news'.
            rejected_records: Records containing '_quarantine_reasons'.
            run_id: Associated execution run identifier.

        Returns:
            Path to written quarantine audit JSON file, or None if no records were rejected.
        """
        if not rejected_records:
            return None

        target_dir = self.market_dir if dataset_type == "market_data" else self.news_dir
        timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        active_run_id = run_id or str(uuid.uuid4())
        short_id = active_run_id[:8]

        filename = f"quarantine_{dataset_type}_{timestamp_str}_{short_id}.json"
        output_path = target_dir / filename

        envelope = {
            "dataset_type": dataset_type,
            "quarantined_at": datetime.now(timezone.utc).isoformat(),
            "run_id": active_run_id,
            "quarantined_count": len(rejected_records),
            "records": rejected_records,
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(envelope, f, indent=2, ensure_ascii=False)

        logger.warning(
            f"Quarantined {len(rejected_records)} invalid {dataset_type} records -> {output_path.name}"
        )
        return output_path

    def get_quarantine_stats(self) -> Dict[str, Any]:
        """
        Scans quarantine folders and aggregates diagnostic statistics.
        """
        stats: Dict[str, Any] = {
            "market_data": {"files": 0, "total_quarantined": 0, "reasons": {}},
            "news": {"files": 0, "total_quarantined": 0, "reasons": {}},
        }

        for dataset, target_dir in [("market_data", self.market_dir), ("news", self.news_dir)]:
            files = list(target_dir.glob("*.json"))
            stats[dataset]["files"] = len(files)
            for f in files:
                try:
                    with open(f, "r", encoding="utf-8") as fp:
                        content = json.load(fp)
                    recs = content.get("records", [])
                    stats[dataset]["total_quarantined"] += len(recs)
                    for r in recs:
                        for v in r.get("_quarantine_reasons", []):
                            rule = v.get("rule", "unknown")
                            stats[dataset]["reasons"][rule] = (
                                stats[dataset]["reasons"].get(rule, 0) + 1
                            )
                except Exception as e:
                    logger.error(f"Error reading quarantine file {f.name}: {e}")

        return stats
