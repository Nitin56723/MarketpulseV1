"""
Main entry point for MarketPulse.

Provides CLI commands for:
  - System health check & configuration inspection
  - Data ingestion pipelines (Market OHLCV & Financial News)
  - Medallion Data Lake management (Bronze -> Silver -> Gold Parquet)
  - Data processing, validation, and quarantine diagnostics
  - PostgreSQL / Relational Star Schema Data Warehouse loading and queries
"""

import argparse
import json
import sys
from marketpulse.config import settings, setup_logging
from marketpulse.ingestion.ingestion_runner import IngestionRunner
from marketpulse.storage.data_lake import DataLake
from marketpulse.processing.processing_pipeline import ProcessingPipeline
from marketpulse.processing.quarantine import QuarantineManager
from marketpulse.warehouse.database import get_database_manager
from marketpulse.warehouse.schema import create_tables
from marketpulse.warehouse.loaders import WarehouseLoader
from marketpulse.warehouse.queries import WarehouseQueries
from marketpulse.orchestration.pipeline import MarketPulsePipeline


def bootstrap() -> int:
    """Initializes system runtime, creates directories, and verifies configuration."""
    settings.ensure_directories()
    logger = setup_logging(
        log_level=settings.log_level,
        logs_dir=settings.logs_dir,
    )

    logger.info("=" * 60)
    logger.info("MarketPulse Platform: System Health & Configuration Check")
    logger.info("=" * 60)
    logger.info(f"Environment:       {settings.environment}")
    logger.info(f"Project Root:      {settings.project_root}")
    logger.info(f"Database URL:      {settings.database_url}")
    logger.info(f"Bronze Market Dir: {settings.bronze_market_dir}")
    logger.info(f"Bronze News Dir:   {settings.bronze_news_dir}")
    logger.info(f"Silver Market Dir: {settings.silver_market_dir}")
    logger.info(f"Silver News Dir:   {settings.silver_news_dir}")
    logger.info(f"Gold Returns Dir:  {settings.gold_returns_dir}")
    logger.info(f"Gold Metrics Dir:  {settings.gold_metrics_dir}")
    logger.info(f"Quarantine Dir:    {settings.quarantine_dir}")
    logger.info(f"Benchmark Symbol:  {settings.benchmark_symbol}")
    logger.info(f"Tracked Stocks ({len(settings.tracked_symbols)}): {', '.join(settings.tracked_symbols)}")

    for symbol in settings.tracked_symbols:
        company_name = settings.companies.get(symbol, "Unknown")
        aliases = settings.company_aliases.get(symbol, [])
        logger.info(f"  - [{symbol}] {company_name} (aliases: {', '.join(aliases)})")

    logger.info(f"Configured RSS Feeds ({len(settings.rss_feeds)}):")
    for name, url in settings.rss_feeds.items():
        logger.info(f"  - {name}: {url}")

    logger.info("System configuration verified. Operational readiness confirmed.")
    return 0


def run_ingestion(source: str, period: str, only_tracked: bool) -> int:
    """Triggers data ingestion based on CLI flags."""
    settings.ensure_directories()
    setup_logging(log_level=settings.log_level, logs_dir=settings.logs_dir)
    runner = IngestionRunner()

    if source == "market":
        result, path = runner.run_market_data(period=period)
        print(f"Market data collected: {result.records_count} records saved to {path}")
        return 0 if result.status != "FAILED" else 1

    elif source == "news":
        result, path = runner.run_news(only_tracked_companies=only_tracked)
        print(f"News collected: {result.records_count} records saved to {path}")
        return 0 if result.status != "FAILED" else 1

    else:  # "all"
        summary = runner.run_all(market_period=period, only_tracked_companies=only_tracked)
        print(f"Ingestion run finished with overall status: {summary.overall_status}")
        print(f"  Market records: {summary.market_records} -> {summary.market_file}")
        print(f"  News records:   {summary.news_records} -> {summary.news_file}")
        return 0 if summary.overall_status != "FAILED" else 1


def run_lake_promotion() -> int:
    """Promotes Bronze raw records to Silver Parquet and Gold analytics layers."""
    setup_logging(log_level=settings.log_level, logs_dir=settings.logs_dir)
    lake = DataLake()

    print("Promoting Bronze -> Silver Market Data...")
    sm_count = lake.promote_bronze_to_silver_market()
    print(f"  Silver Market Records: {sm_count}")

    print("Promoting Bronze -> Silver News Articles...")
    sn_count = lake.promote_bronze_to_silver_news()
    print(f"  Silver News Records:   {sn_count}")

    print("Building Gold Daily Returns...")
    gr_count = lake.build_gold_daily_returns()
    print(f"  Gold Daily Returns:    {gr_count}")

    print("Building Gold Company Metrics...")
    gm_count = lake.build_gold_company_metrics()
    print(f"  Gold Company Metrics:  {gm_count}")

    return 0


def run_lake_validation() -> int:
    """Validates data lake health and reports summary."""
    setup_logging(log_level=settings.log_level, logs_dir=settings.logs_dir)
    lake = DataLake()
    report = lake.validate_lake()
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.is_healthy else 1


def run_processing() -> int:
    """Executes data cleaning, validation, quarantine, and enrichment pipeline."""
    setup_logging(log_level=settings.log_level, logs_dir=settings.logs_dir)
    pipeline = ProcessingPipeline()
    summary = pipeline.run_on_bronze_lake()
    print(json.dumps(summary.to_dict(), indent=2))
    return 0


def run_quarantine_stats() -> int:
    """Inspects and prints quarantine metrics."""
    setup_logging(log_level=settings.log_level, logs_dir=settings.logs_dir)
    qm = QuarantineManager()
    stats = qm.get_quarantine_stats()
    print(json.dumps(stats, indent=2))
    return 0


def run_warehouse_init() -> int:
    """Initializes database schema and seeds dimension tables."""
    setup_logging(log_level=settings.log_level, logs_dir=settings.logs_dir)
    db = get_database_manager()
    print(f"Connecting to database: {db.database_url}...")
    create_tables(db.engine)
    print("Star Schema tables created successfully.")

    loader = WarehouseLoader(db)
    counts = loader.seed_dimensions()
    print(f"Dimensions seeded: {counts}")
    return 0


def run_warehouse_load() -> int:
    """Loads certified Silver Parquet datasets into Star Schema fact tables."""
    setup_logging(log_level=settings.log_level, logs_dir=settings.logs_dir)
    db = get_database_manager()
    lake = DataLake()
    loader = WarehouseLoader(db)

    print("Loading Silver Stock Prices into fact_stock_prices...")
    silver_market = lake.read_silver_market()
    p_count = loader.load_stock_prices(silver_market)
    print(f"  Loaded/Updated {p_count} stock price records.")

    print("Loading Silver News Articles into fact_news_articles...")
    silver_news = lake.read_silver_news()
    n_count = loader.load_news_articles(silver_news)
    print(f"  Loaded/Updated {n_count} news articles.")

    print("Deriving Corporate Events into fact_company_events...")
    e_count = loader.load_company_events()
    print(f"  Derived {e_count} corporate events.")

    return 0


def run_warehouse_stats() -> int:
    """Displays audit counts and performance summary across warehouse tables."""
    setup_logging(log_level=settings.log_level, logs_dir=settings.logs_dir)
    db = get_database_manager()
    queries = WarehouseQueries(db)

    print("=== Star Schema Row Counts ===")
    stats = queries.get_warehouse_stats()
    print(json.dumps(stats, indent=2))

    print("\n=== Company Performance Summary ===")
    summary_df = queries.get_company_performance_summary()
    if not summary_df.empty:
        print(summary_df.to_string(index=False))
    else:
        print("No stock price facts loaded yet.")

    return 0


def run_orchestrated_pipeline(stages: list[str] | None = None, fail_fast: bool = True) -> int:
    """Executes the master automated data pipeline with retry & audit tracking."""
    setup_logging(log_level=settings.log_level, logs_dir=settings.logs_dir)
    pipeline = MarketPulsePipeline(settings=settings)

    result = pipeline.run(stages=stages, fail_fast=fail_fast)

    print("\n" + "=" * 65)
    print(f"PIPELINE RUN SUMMARY: {result.run_id}")
    print("=" * 65)
    print(f"Status:             {result.status.value}")
    print(f"Total Duration:     {result.duration_seconds:.2f} seconds")
    print(f"Total Records:      {result.total_records_processed}")
    if result.error_summary:
        print(f"Error Summary:      {result.error_summary}")
    print("-" * 65)
    print(f"{'Stage':<15} {'Status':<10} {'Duration':<12} {'Records':<10} {'Retries':<8}")
    print("-" * 65)
    for s in result.stages:
        print(f"{s.stage_name:<15} {s.status.value:<10} {s.duration_seconds:6.2f}s     {s.records_processed:<10} {s.retry_count:<8}")
    print("=" * 65)

    return 0 if result.status.value == "SUCCESS" else 1


def main() -> None:
    """CLI execution entrypoint with argument parsing."""
    parser = argparse.ArgumentParser(
        description="MarketPulse: Event-Driven Financial Data Platform for Indian IT Stocks."
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Execute data ingestion pipeline for market data and/or news.",
    )
    parser.add_argument(
        "--source",
        choices=["all", "market", "news"],
        default="all",
        help="Specify which ingestion source to execute (default: all).",
    )
    parser.add_argument(
        "--period",
        default="5d",
        help="Lookback period for market data (e.g. 5d, 1mo, 3mo, 1y). Default: 5d.",
    )
    parser.add_argument(
        "--only-tracked",
        action="store_true",
        help="Filter news articles to only those explicitly mentioning tracked IT companies.",
    )
    parser.add_argument(
        "--lake-promote",
        action="store_true",
        help="Promote Bronze raw landing data to Silver and Gold Parquet layers.",
    )
    parser.add_argument(
        "--lake-validate",
        action="store_true",
        help="Inspect and validate health and integrity across data lake tiers.",
    )
    parser.add_argument(
        "--process",
        action="store_true",
        help="Execute data cleaning, validation, quarantine, and enrichment pipeline.",
    )
    parser.add_argument(
        "--quarantine-stats",
        action="store_true",
        help="View statistics on quarantined records rejected by validation rules.",
    )
    parser.add_argument(
        "--warehouse-init",
        action="store_true",
        help="Create Star Schema tables and seed dimensions (dim_company, dim_date, dim_source).",
    )
    parser.add_argument(
        "--warehouse-load",
        action="store_true",
        help="Load Silver Parquet datasets into Star Schema fact tables with idempotent upsert.",
    )
    parser.add_argument(
        "--warehouse-stats",
        action="store_true",
        help="Display audit row counts and company performance summary from the warehouse.",
    )
    parser.add_argument(
        "--run-pipeline",
        action="store_true",
        help="Execute master automated data pipeline with retry policies, state tracking, and DB audit logging.",
    )
    parser.add_argument(
        "--pipeline-stages",
        nargs="+",
        choices=["ingest", "process", "storage", "warehouse", "audit"],
        default=None,
        help="Select specific pipeline stages to execute (default: all stages in DAG sequence).",
    )

    args = parser.parse_args()

    if args.run_pipeline:
        exit_code = run_orchestrated_pipeline(
            stages=args.pipeline_stages,
        )
    elif args.ingest:
        exit_code = run_ingestion(
            source=args.source,
            period=args.period,
            only_tracked=args.only_tracked,
        )
    elif args.lake_promote:
        exit_code = run_lake_promotion()
    elif args.lake_validate:
        exit_code = run_lake_validation()
    elif args.process:
        exit_code = run_processing()
    elif args.quarantine_stats:
        exit_code = run_quarantine_stats()
    elif args.warehouse_init:
        exit_code = run_warehouse_init()
    elif args.warehouse_load:
        exit_code = run_warehouse_load()
    elif args.warehouse_stats:
        exit_code = run_warehouse_stats()
    else:
        exit_code = bootstrap()

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
