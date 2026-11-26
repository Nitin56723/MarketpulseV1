"""
Task wrapper providing retry logic, exponential backoff, and execution timing.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any, Callable, Dict, Optional

from marketpulse.orchestration.models import StageResult, TaskStatus

logger = logging.getLogger(__name__)


class PipelineTask:
    """
    Executes a callable pipeline stage with configurable retries,
    exponential backoff, and state tracking.
    """

    def __init__(
        self,
        name: str,
        func: Callable[..., Any],
        max_retries: int = 3,
        initial_delay: float = 1.0,
        backoff_multiplier: float = 2.0,
    ) -> None:
        self.name = name
        self.func = func
        self.max_retries = max_retries
        self.initial_delay = initial_delay
        self.backoff_multiplier = backoff_multiplier

    def run(self, *args: Any, **kwargs: Any) -> StageResult:
        """
        Execute the task with automatic retry handling.
        """
        result = StageResult(stage_name=self.name, status=TaskStatus.RUNNING, start_time=datetime.now())
        retries_used = 0
        current_delay = self.initial_delay

        logger.info(f"▶ Starting stage: [{self.name}]")

        while True:
            try:
                # Execute the underlying stage function
                stage_output = self.func(*args, **kwargs)

                # Parse output if returned as dict or integer count
                record_count = 0
                details: Dict[str, Any] = {}

                if isinstance(stage_output, dict):
                    record_count = stage_output.get("records_processed", 0)
                    details = stage_output
                elif isinstance(stage_output, int):
                    record_count = stage_output

                result.mark_success(records_processed=record_count, details=details)
                logger.info(
                    f"✔ Stage [{self.name}] completed successfully in "
                    f"{result.duration_seconds:.2f}s ({record_count} records processed)"
                )
                return result

            except Exception as exc:
                retries_used += 1
                logger.warning(
                    f"⚠ Stage [{self.name}] attempt {retries_used} failed: {exc}"
                )

                if retries_used <= self.max_retries:
                    logger.info(f"Retrying stage [{self.name}] in {current_delay:.1f}s...")
                    time.sleep(current_delay)
                    current_delay *= self.backoff_multiplier
                else:
                    logger.error(
                        f"✘ Stage [{self.name}] exhausted all {self.max_retries} retries. "
                        f"Final error: {exc}",
                        exc_info=True,
                    )
                    result.mark_failed(error=exc, retry_count=retries_used - 1)
                    return result
