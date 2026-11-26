"""
Unit tests for Pipeline Orchestration (Module 6).
Tests task execution, retry & backoff, stage failure skipping, and master pipeline flow.
"""

from __future__ import annotations

import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict
from unittest.mock import MagicMock

import pytest

from marketpulse.config import Settings
from marketpulse.orchestration.models import PipelineRunResult, StageResult, TaskStatus
from marketpulse.orchestration.pipeline import MarketPulsePipeline
from marketpulse.orchestration.task import PipelineTask
from marketpulse.warehouse.database import DatabaseManager
from marketpulse.warehouse.schema import Base, FactPipelineRuns


def test_task_success() -> None:
    """Verifies that a successful task completes and records metrics."""
    def sample_func() -> Dict[str, Any]:
        return {"records_processed": 42, "detail": "ok"}

    task = PipelineTask(name="sample", func=sample_func, max_retries=1, initial_delay=0.01)
    result = task.run()

    assert result.status == TaskStatus.SUCCESS
    assert result.stage_name == "sample"
    assert result.records_processed == 42
    assert result.retry_count == 0
    assert result.error_message is None
    assert result.duration_seconds >= 0.0


def test_task_retry_and_recover() -> None:
    """Verifies that a task recovers after transient failure via retry."""
    attempts = 0

    def flaky_func() -> int:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("Temporary DNS drop")
        return 100

    task = PipelineTask(
        name="flaky_task",
        func=flaky_func,
        max_retries=2,
        initial_delay=0.01,
        backoff_multiplier=1.0,
    )
    result = task.run()

    assert result.status == TaskStatus.SUCCESS
    assert result.records_processed == 100
    assert attempts == 2


def test_task_max_retries_exhausted() -> None:
    """Verifies that a task marks FAILED when all retries are exhausted."""
    def failing_func() -> None:
        raise ValueError("Unrecoverable data error")

    task = PipelineTask(
        name="doomed_task",
        func=failing_func,
        max_retries=2,
        initial_delay=0.01,
        backoff_multiplier=1.0,
    )
    result = task.run()

    assert result.status == TaskStatus.FAILED
    assert result.retry_count == 2
    assert "ValueError: Unrecoverable data error" in (result.error_message or "")


def test_pipeline_fail_fast_skips_downstream() -> None:
    """Verifies that if fail_fast=True, downstream stages are marked SKIPPED."""
    pipeline = MarketPulsePipeline()

    # Mock stage 1 to fail
    pipeline._execute_process = MagicMock(side_effect=RuntimeError("Validation pipeline crash"))

    result = pipeline.run(stages=["process", "storage", "warehouse"], fail_fast=True)

    assert result.status == TaskStatus.FAILED
    assert len(result.stages) == 3

    # Process stage failed
    assert result.stages[0].stage_name == "process"
    assert result.stages[0].status == TaskStatus.FAILED

    # Downstream storage & warehouse stages skipped
    assert result.stages[1].stage_name == "storage"
    assert result.stages[1].status == TaskStatus.SKIPPED

    assert result.stages[2].stage_name == "warehouse"
    assert result.stages[2].status == TaskStatus.SKIPPED


def test_orchestrated_pipeline_partial_run_with_audit() -> None:
    """
    Verifies running specific stages and writing execution log to fact_pipeline_runs.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        db_path = tmp_path / "test_pipeline.db"
        test_db = DatabaseManager(database_url=f"sqlite:///{db_path}")

        settings = Settings(
            data_dir=tmp_path / "data",
            raw_data_dir=tmp_path / "data" / "raw",
            processed_data_dir=tmp_path / "data" / "processed",
            logs_dir=tmp_path / "logs",
            database_url=f"sqlite:///{db_path}",
        )
        settings.ensure_directories()

        pipeline = MarketPulsePipeline(settings=settings, db_manager=test_db)

        # Mock stages for fast unit test
        pipeline._execute_storage = MagicMock(return_value={"records_processed": 50})
        pipeline._execute_warehouse = MagicMock(return_value={"records_processed": 50})

        # Pre-create tables so loader can record run
        pipeline.loader.create_tables()

        result = pipeline.run(stages=["storage", "warehouse"])

        assert result.status == TaskStatus.SUCCESS
        assert len(result.stages) == 2
        assert result.total_records_processed == 100

        # Verify audit record in SQLite fact_pipeline_runs
        with test_db.get_session() as session:
            run_records = session.query(FactPipelineRuns).all()
            assert len(run_records) == 1
            run_fact = run_records[0]
            assert run_fact.run_id == result.run_id
            assert run_fact.status == "SUCCESS"
            assert run_fact.records_processed == 100

        # Dispose SQLite engine connection pool to release Windows file locks
        test_db.engine.dispose()
