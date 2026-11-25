"""
Base abstractions for data collectors in MarketPulse.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

logger = logging.getLogger("marketpulse.ingestion")


@dataclass
class CollectorResult:
    """Standardized result envelope for any data collection job."""

    collector_name: str
    status: str  # "SUCCESS", "PARTIAL", "FAILED"
    records_count: int = 0
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    completed_at: Optional[str] = None
    data: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def mark_completed(self, status: Optional[str] = None) -> None:
        """Stamp completion timestamp and compute final status."""
        self.completed_at = datetime.now(timezone.utc).isoformat()
        if status:
            self.status = status
        elif self.errors and not self.data:
            self.status = "FAILED"
        elif self.errors and self.data:
            self.status = "PARTIAL"
        else:
            self.status = "SUCCESS"
        self.records_count = len(self.data)

    def to_dict(self) -> Dict[str, Any]:
        """Convert result object to dictionary."""
        return asdict(self)


class BaseCollector(ABC):
    """Abstract base class for all MarketPulse ingestion collectors."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.logger = logging.getLogger(f"marketpulse.ingestion.{name}")

    @abstractmethod
    def collect(self, **kwargs: Any) -> CollectorResult:
        """
        Execute collection logic and return a CollectorResult.

        Must be implemented by concrete collector subclasses.
        """
        pass

    def save_bronze(self, result: CollectorResult, target_dir: Path) -> Path:
        """
        Persists raw collected data to the Bronze storage layer.

        Unaltered payload is written as formatted JSON with provenance metadata.
        File naming: <collector_name>_<timestamp>_<run_id>.json

        Args:
            result: CollectorResult instance containing collected records.
            target_dir: Directory where the bronze raw JSON file will be stored.

        Returns:
            Path to the saved Bronze JSON file.
        """
        target_dir.mkdir(parents=True, exist_ok=True)
        timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        short_id = result.run_id[:8]
        filename = f"{self.name}_{timestamp_str}_{short_id}.json"
        output_path = target_dir / filename

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)

        self.logger.info(
            f"Bronze raw storage saved: {output_path.name} "
            f"({result.records_count} records, status={result.status})"
        )
        return output_path
