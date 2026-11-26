"""
Models and data structures for pipeline orchestration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class TaskStatus(str, Enum):
    """Execution status for a pipeline task or stage."""
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


@dataclass
class StageResult:
    """Detailed outcome of an individual pipeline stage."""
    stage_name: str
    status: TaskStatus = TaskStatus.PENDING
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    duration_seconds: float = 0.0
    records_processed: int = 0
    records_failed: int = 0
    retry_count: int = 0
    error_message: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def mark_success(self, records_processed: int = 0, details: Optional[Dict[str, Any]] = None) -> StageResult:
        self.status = TaskStatus.SUCCESS
        self.end_time = datetime.now()
        if self.start_time:
            self.duration_seconds = (self.end_time - self.start_time).total_seconds()
        self.records_processed = records_processed
        if details:
            self.details.update(details)
        return self

    def mark_failed(self, error: Exception, retry_count: int = 0) -> StageResult:
        self.status = TaskStatus.FAILED
        self.end_time = datetime.now()
        if self.start_time:
            self.duration_seconds = (self.end_time - self.start_time).total_seconds()
        self.error_message = f"{type(error).__name__}: {str(error)}"
        self.retry_count = retry_count
        return self

    def mark_skipped(self, reason: str = "Preceding stage failed") -> StageResult:
        self.status = TaskStatus.SKIPPED
        self.error_message = reason
        return self


@dataclass
class PipelineRunResult:
    """Complete summary of an end-to-end pipeline execution."""
    run_id: str
    pipeline_name: str
    start_time: datetime
    end_time: Optional[datetime] = None
    duration_seconds: float = 0.0
    status: TaskStatus = TaskStatus.RUNNING
    stages: List[StageResult] = field(default_factory=list)
    total_records_processed: int = 0
    error_summary: Optional[str] = None

    def finalize(self) -> PipelineRunResult:
        """Compute aggregate status, duration, and metrics."""
        self.end_time = datetime.now()
        self.duration_seconds = (self.end_time - self.start_time).total_seconds()

        self.total_records_processed = sum(s.records_processed for s in self.stages)

        has_failed = any(s.status == TaskStatus.FAILED for s in self.stages)
        all_skipped = all(s.status == TaskStatus.SKIPPED for s in self.stages)

        if has_failed:
            self.status = TaskStatus.FAILED
            failed_stages = [f"{s.stage_name} ({s.error_message})" for s in self.stages if s.status == TaskStatus.FAILED]
            self.error_summary = " | ".join(failed_stages)
        elif all_skipped:
            self.status = TaskStatus.SKIPPED
        else:
            self.status = TaskStatus.SUCCESS

        return self
