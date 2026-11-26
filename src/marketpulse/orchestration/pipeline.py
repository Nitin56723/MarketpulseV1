"""
Master orchestration pipeline for MarketPulse.
Coordinates Ingestion -> Processing -> Data Lake -> Data Warehouse -> Quality Audit.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from marketpulse.config import Settings
from marketpulse.ingestion.ingestion_runner import IngestionRunner
from marketpulse.orchestration.models import PipelineRunResult, StageResult, TaskStatus
from marketpulse.orchestration.task import PipelineTask
from marketpulse.processing.processing_pipeline import ProcessingPipeline
from marketpulse.processing.quarantine import QuarantineManager
from marketpulse.storage.data_lake import DataLake
from marketpulse.warehouse.database import DatabaseManager
from marketpulse.warehouse.loaders import WarehouseLoader
from marketpulse.warehouse.queries import WarehouseQueries

logger = logging.getLogger(__name__)


class MarketPulsePipeline:
    """
    End-to-end data pipeline orchestrator.
    Manages dependency execution, task retries, error handling,
    and execution telemetry recording.
    """

    DEFAULT_STAGES = ["ingest", "process", "storage", "warehouse", "analytics", "audit"]

    def __init__(
        self,
        settings: Optional[Settings] = None,
        db_manager: Optional[DatabaseManager] = None,
    ) -> None:
        self.settings = settings or Settings()
        self.db = db_manager or DatabaseManager(database_url=self.settings.database_url)
        self.loader = WarehouseLoader(db_manager=self.db)
        self.queries = WarehouseQueries(db_manager=self.db)
        self.data_lake = DataLake(
            bronze_market_dir=self.settings.raw_market_dir,
            bronze_news_dir=self.settings.raw_news_dir,
            silver_market_dir=self.settings.silver_market_dir,
            silver_news_dir=self.settings.silver_news_dir,
            gold_returns_dir=self.settings.gold_returns_dir,
            gold_metrics_dir=self.settings.gold_metrics_dir,
        )
        self.processing_pipeline = ProcessingPipeline(
            quarantine_manager=QuarantineManager(
                quarantine_market_dir=self.settings.quarantine_market_dir,
                quarantine_news_dir=self.settings.quarantine_news_dir,
            ),
            data_lake=self.data_lake,
        )

    # -------------------------------------------------------------------------
    # Individual Stage Callables
    # -------------------------------------------------------------------------

    def _execute_ingest(self, run_id: str) -> Dict[str, Any]:
        """Stage 1: Collect financial market data and RSS news feeds."""
        logger.info("Executing Ingestion Stage...")
        runner = IngestionRunner()
        summary = runner.run_all(market_period="5d")

        if summary.overall_status == "FAILED":
            raise RuntimeError(f"Ingestion stage failed: {'; '.join(summary.errors)}")

        total_records = summary.market_records + summary.news_records
        return {
            "records_processed": total_records,
            "market_records": summary.market_records,
            "news_records": summary.news_records,
            "market_file": summary.market_file,
            "news_file": summary.news_file,
            "status": summary.overall_status,
        }

    def _execute_process(self, run_id: str) -> Dict[str, Any]:
        """Stage 2: Clean, validate, quarantine invalid records, and enrich data."""
        logger.info("Executing Processing & Validation Stage across Bronze layer...")
        proc_result = self.processing_pipeline.run_on_bronze_lake()

        market_valid = proc_result.market_valid_records
        news_valid = proc_result.news_valid_records
        quarantined = proc_result.market_quarantined_records + proc_result.news_quarantined_records

        return {
            "records_processed": market_valid + news_valid,
            "market_valid": market_valid,
            "news_valid": news_valid,
            "quarantined_records": quarantined,
            "anomalies_flagged": proc_result.market_anomalies_flagged,
        }

    def _execute_storage(self, run_id: str) -> Dict[str, Any]:
        """Stage 3: Promote Bronze records into partitioned Silver & Gold Parquet."""
        logger.info("Executing Data Lake Storage Promotion Stage...")
        market_count = self.data_lake.promote_bronze_to_silver_market()
        news_count = self.data_lake.promote_bronze_to_silver_news()
        gold_ret_count = self.data_lake.build_gold_daily_returns()
        gold_met_count = self.data_lake.build_gold_company_metrics()

        total = market_count + news_count + gold_ret_count + gold_met_count
        return {
            "records_processed": total,
            "silver_market": market_count,
            "silver_news": news_count,
            "gold_returns": gold_ret_count,
            "gold_metrics": gold_met_count,
        }

    def _execute_warehouse(self, run_id: str) -> Dict[str, Any]:
        """Stage 4: Seed relational dimensions and upsert fact tables."""
        logger.info("Executing Relational Data Warehouse Load Stage...")
        # 1. Initialize schema & seed dimensions
        self.loader.create_tables()
        self.loader.seed_all_dimensions()

        # 2. Ingest Silver Parquet datasets
        silver_market = self.data_lake.read_silver_market()
        silver_news = self.data_lake.read_silver_news()

        prices_loaded = self.loader.load_stock_prices(silver_market, run_id=run_id)
        news_loaded = self.loader.load_news_articles(silver_news, run_id=run_id)
        events_loaded = self.loader.load_company_events()

        total = prices_loaded + news_loaded + events_loaded
        return {
            "records_processed": total,
            "stock_prices_loaded": prices_loaded,
            "news_articles_loaded": news_loaded,
            "events_derived": events_loaded,
        }

    def _execute_analytics(self, run_id: str) -> Dict[str, Any]:
        """Stage 5: Calibrate Market Model (Beta/Alpha) and compute Event Studies."""
        logger.info("Executing Financial Analytics & Event Studies Stage...")
        from marketpulse.analytics.service import AnalyticsService

        service = AnalyticsService(settings=self.settings, db_manager=self.db)
        betas = service.calculate_all_betas()
        event_results = service.run_event_studies(persist=True)

        sig_count = sum(1 for e in event_results if e.is_statistically_significant)
        total = len(betas) + len(event_results)

        return {
            "records_processed": total,
            "betas_calculated": len(betas),
            "events_analyzed": len(event_results),
            "statistically_significant_events": sig_count,
        }

    def _execute_audit(self, run_id: str) -> Dict[str, Any]:
        """Stage 6: Verify Data Lake and Warehouse data integrity."""
        logger.info("Executing Quality Audit Stage...")
        lake_report = self.data_lake.validate_lake()
        table_counts = self.queries.get_warehouse_stats()

        return {
            "records_processed": sum(table_counts.values()),
            "lake_valid": lake_report.is_healthy,
            "lake_errors": len(lake_report.errors),
            "warehouse_tables": table_counts,
        }

    # -------------------------------------------------------------------------
    # Pipeline Orchestration Runner
    # -------------------------------------------------------------------------

    def run(
        self,
        stages: Optional[List[str]] = None,
        fail_fast: bool = True,
    ) -> PipelineRunResult:
        """
        Executes the pipeline stages in sequence.

        Args:
            stages: Optional list of stage names to run (default: all).
            fail_fast: If True, halts execution of subsequent stages upon failure.

        Returns:
            PipelineRunResult containing overall execution metrics and stage details.
        """
        run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        start_time = datetime.now()

        selected_stages = [s.lower() for s in (stages or self.DEFAULT_STAGES)]

        pipeline_result = PipelineRunResult(
            run_id=run_id,
            pipeline_name="marketpulse_daily_pipeline",
            start_time=start_time,
        )

        logger.info("=" * 70)
        logger.info(f"🚀 INITIATING MARKETPULSE PIPELINE: {run_id}")
        logger.info(f"Planned Stages: {selected_stages}")
        logger.info("=" * 70)

        stage_tasks = [
            ("ingest", PipelineTask("ingest", lambda: self._execute_ingest(run_id), max_retries=2, initial_delay=1.0)),
            ("process", PipelineTask("process", lambda: self._execute_process(run_id), max_retries=1, initial_delay=0.5)),
            ("storage", PipelineTask("storage", lambda: self._execute_storage(run_id), max_retries=1, initial_delay=0.5)),
            ("warehouse", PipelineTask("warehouse", lambda: self._execute_warehouse(run_id), max_retries=1, initial_delay=0.5)),
            ("analytics", PipelineTask("analytics", lambda: self._execute_analytics(run_id), max_retries=1, initial_delay=0.5)),
            ("audit", PipelineTask("audit", lambda: self._execute_audit(run_id), max_retries=1, initial_delay=0.5)),
        ]

        has_failed = False

        for stage_name, task in stage_tasks:
            if stage_name not in selected_stages:
                continue

            if has_failed and fail_fast:
                logger.warning(f"⏭ Skipping stage [{stage_name}] due to prior stage failure.")
                skipped_res = StageResult(stage_name=stage_name).mark_skipped("Prior stage failed")
                pipeline_result.stages.append(skipped_res)
                continue

            stage_res = task.run()
            pipeline_result.stages.append(stage_res)

            if stage_res.status == TaskStatus.FAILED:
                has_failed = True

        pipeline_result.finalize()

        # Audit run in relational data warehouse
        try:
            self.loader.record_pipeline_run(
                run_id=pipeline_result.run_id,
                pipeline_name=pipeline_result.pipeline_name,
                started_at=pipeline_result.start_time,
                completed_at=pipeline_result.end_time or datetime.now(),
                status=pipeline_result.status.value,
                records_processed=pipeline_result.total_records_processed,
                error_message=pipeline_result.error_summary,
            )
            logger.info("Recorded pipeline run audit in data warehouse.")
        except Exception as audit_exc:
            logger.warning(f"Could not write pipeline run to warehouse audit table: {audit_exc}")

        logger.info("=" * 70)
        logger.info(
            f"🏁 PIPELINE RUN {run_id} FINISHED: {pipeline_result.status.value} "
            f"in {pipeline_result.duration_seconds:.2f}s | "
            f"{pipeline_result.total_records_processed} total records processed"
        )
        logger.info("=" * 70)

        return pipeline_result
