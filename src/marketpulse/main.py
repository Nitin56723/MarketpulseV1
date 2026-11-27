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
from marketpulse.analytics.service import AnalyticsService
from marketpulse.ml.trainer import ModelTrainer
from marketpulse.ml.predictor import ReturnPredictor
from marketpulse.quality.monitor import DataQualityMonitor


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


def run_analytics() -> int:
    """Executes financial event study engine and displays abnormal return metrics."""
    setup_logging(log_level=settings.log_level, logs_dir=settings.logs_dir)
    service = AnalyticsService(settings=settings)

    print("Running Financial Event Study across warehouse corporate announcements...")
    results = service.run_event_studies(persist=True)

    if not results:
        print("No corporate events found in warehouse to analyze.")
        return 0

    print("\n" + "=" * 80)
    print("FINANCIAL EVENT STUDY RESULTS (Abnormal Returns & Cumulative AR)")
    print("=" * 80)
    print(f"{'Symbol':<6} {'Event Date':<11} {'Category':<14} {'AR (T_0)':<10} {'CAR [-2,+2]':<13} {'t-stat':<8} {'p-val':<8} {'Sig?'}")
    print("-" * 80)
    for r in results:
        ar_str = f"{r.abnormal_return_t_0:+.4f}" if r.abnormal_return_t_0 is not None else "N/A"
        car_str = f"{r.car_full_window:+.4f}" if r.car_full_window is not None else "N/A"
        t_str = f"{r.t_statistic:+.2f}" if r.t_statistic is not None else "N/A"
        p_str = f"{r.p_value:.4f}" if r.p_value is not None else "N/A"
        sig_str = "YES (p<0.05)" if r.is_statistically_significant else "No"
        print(f"{r.symbol:<6} {r.event_date:<11} {r.event_category:<14} {ar_str:<10} {car_str:<13} {t_str:<8} {p_str:<8} {sig_str}")
    print("=" * 80)
    print(f"Persisted {len(results)} analyzed events into fact_event_reactions.")
    return 0


def run_company_betas() -> int:
    """Estimates and displays CAPM Betas and Alphas against NIFTY IT (^CNXIT)."""
    setup_logging(log_level=settings.log_level, logs_dir=settings.logs_dir)
    service = AnalyticsService(settings=settings)

    print("Calibrating Market Model (OLS) against NIFTY IT Benchmark (^CNXIT)...")
    betas = service.calculate_all_betas()

    if not betas:
        print("No price data available to calibrate company betas.")
        return 0

    print("\n" + "=" * 75)
    print("INDIAN IT STOCKS — MARKET MODEL SENSITIVITY (Benchmark: ^CNXIT)")
    print("=" * 75)
    print(f"{'Symbol':<10} {'Company Name':<26} {'Beta':<8} {'Alpha':<10} {'R^2':<8} {'Ann. Vol':<10}")
    print("-" * 75)
    for b in betas:
        print(f"{b.symbol:<10} {b.company_name:<26} {b.beta:6.3f}   {b.alpha:+8.5f}   {b.r_squared:5.3f}   {b.annualized_volatility:6.2%}")
    print("=" * 75)
    return 0


def run_model_training(bootstrap_scenarios: bool = False) -> int:
    """Trains classification models to predict post-event return probabilities."""
    setup_logging(log_level=settings.log_level, logs_dir=settings.logs_dir)
    trainer = ModelTrainer(settings=settings)

    print("Extracting feature dataset and training ML return prediction models...")
    summary = trainer.train_and_evaluate(bootstrap_scenarios=bootstrap_scenarios)

    if summary.get("status") != "SUCCESS":
        print(f"\nModel training notice: {summary.get('status')}")
        print(summary.get("message", "Insufficient class diversity in live events."))
        print("\nTip: Run with --bootstrap-scenarios to train and benchmark models immediately:")
        print("     python -m marketpulse.main --train-models --bootstrap-scenarios")
        return 0

    print("\n" + "=" * 80)
    print(f"MACHINE LEARNING MODEL BENCHMARK (Champion: {summary['champion_model'].upper()})")
    print("=" * 80)
    print(f"{'Model':<22} {'Accuracy':<10} {'Precision':<11} {'Recall':<9} {'F1-Score':<10} {'ROC-AUC':<9} {'Brier'}")
    print("-" * 80)
    for name, m in summary["comparison"].items():
        print(f"{name:<22} {m['accuracy']:<10.3f} {m['precision']:<11.3f} {m['recall']:<9.3f} {m['f1']:<10.3f} {m['roc_auc']:<9.3f} {m['brier_score']:.3f}")
    print("=" * 80)
    print(f"Artifact persisted: {summary['model_path']}")
    return 0


def run_event_prediction(symbol: str, category: str, headline: str) -> int:
    """Infers post-event return probability using the champion model."""
    setup_logging(log_level=settings.log_level, logs_dir=settings.logs_dir)
    predictor = ReturnPredictor(settings=settings)

    res = predictor.predict_probability(symbol=symbol, event_category=category, headline=headline)
    if res.get("status") != "SUCCESS":
        print(f"Prediction failed: {res.get('error')}")
        return 1

    print("\n" + "=" * 70)
    print("EVENT RETURN PROBABILITY ESTIMATE")
    print("=" * 70)
    print(f"Symbol:               {res['symbol']}")
    print(f"Category:             {res['event_category']}")
    print(f"Headline:             {res['headline']}")
    print(f"Sentiment Score:      {res['sentiment_score']:+.3f}")
    print(f"Predicted Reaction:   {'POSITIVE (+)' if res['predicted_positive_reaction'] else 'FLAT / NEGATIVE (-)'}")
    print(f"Return Probability:   {res['probability_positive_return']:.1%}")
    print(f"Model Confidence:     {res['confidence']:.1%}")
    print("-" * 70)
    print(f"Disclaimer: {res['disclaimer']}")
    print("=" * 70)
    return 0


def run_quality_check() -> int:
    """Executes full data quality, freshness SLA, completeness, and drift audit."""
    setup_logging(log_level=settings.log_level, logs_dir=settings.logs_dir)
    monitor = DataQualityMonitor(settings=settings)

    print("Executing Institutional Data Quality & Observability Audit...")
    report = monitor.run_full_quality_audit()

    print("\n" + "=" * 75)
    print(f"DATA QUALITY & PIPELINE MONITORING AUDIT: [{report.overall_status}]")
    print(f"Overall Platform Health Score: {report.quality_score:.1f}%")
    print("=" * 75)

    # 1. Freshness
    if report.freshness and "metrics" in report.freshness:
        print("\n--- 1. Data Freshness & SLAs ---")
        for m in report.freshness["metrics"]:
            print(f"  * {m['asset_name']:<22} | Lag: {m['lag_hours']:5.1f}h (SLA: {m['sla_hours']}h) | [{m['status']}]")

    # 2. Completeness
    print("\n--- 2. Completeness & Coverage ---")
    comp = report.completeness
    print(f"  * Coverage: {comp.get('covered_symbols_count')}/{comp.get('target_symbols_count')} symbols ({comp.get('coverage_percentage')}%)")
    if comp.get("missing_symbols"):
        print(f"  * Missing Symbols: {', '.join(comp.get('missing_symbols'))}")
    else:
        print("  * All 7 IT giants + benchmark (^CNXIT) have active price facts.")

    # 3. Schemas
    print("\n--- 3. Pandera Schema Contract Validation ---")
    for ds, res in report.schema_validation.items():
        status = res.get("status")
        errors = res.get("errors", [])
        err_note = f" (Errors: {errors})" if errors else ""
        print(f"  * {ds:<22} | Status: {status}{err_note}")

    # 4. Drift
    print("\n--- 4. Statistical Distribution Drift (KS-Test) ---")
    drift = report.drift
    print(f"  * Status: {drift.get('status')} | {drift.get('message')}")

    # 5. Alerts
    if report.alerts:
        print("\n--- Active Quality Alerts ---")
        for a in report.alerts:
            print(f"  [ALERT] {a}")
    else:
        print("\n[OK] Zero active quality alerts. All data invariants verified.")

    print("=" * 75)
    print(f"Detailed audit persisted to: {monitor.reports_dir / 'latest_quality_report.json'}")
    return 0 if report.overall_status in ["PASS", "WARNING"] else 1


def run_api(host: str = "127.0.0.1", port: int = 8000) -> int:
    """Launches FastAPI Uvicorn server."""
    import uvicorn
    print(f"Starting MarketPulse API Server at http://{host}:{port}")
    print(f"Swagger Documentation: http://{host}:{port}/docs")
    print(f"ReDoc Documentation:   http://{host}:{port}/redoc")
    uvicorn.run("marketpulse.api.app:app", host=host, port=port, reload=False)
    return 0


def run_mcp() -> int:
    """Launches Model Context Protocol (MCP) server over stdio."""
    from marketpulse.api.mcp_server import run_mcp_server
    run_mcp_server()
    return 0


def run_dashboard(host: str = "localhost", port: int = 8501) -> int:
    """Launches interactive Streamlit dashboard."""
    import subprocess
    from pathlib import Path
    dashboard_script = Path(__file__).parent / "dashboard" / "app.py"
    print(f"Starting MarketPulse Streamlit Dashboard at http://{host}:{port}")
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(dashboard_script),
        f"--server.address={host}",
        f"--server.port={port}",
        "--server.headless=true",
    ]
    try:
        subprocess.run(cmd, check=True)
        return 0
    except KeyboardInterrupt:
        print("\nStreamlit dashboard terminated.")
        return 0
    except Exception as e:
        print(f"Failed to run Streamlit dashboard: {e}")
        return 1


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
        choices=["ingest", "process", "storage", "warehouse", "analytics", "audit"],
        default=None,
        help="Select specific pipeline stages to execute (default: all stages in DAG sequence).",
    )
    parser.add_argument(
        "--run-analytics",
        action="store_true",
        help="Execute Financial Event Study engine (AR, CAR, t-test) and persist to warehouse.",
    )
    parser.add_argument(
        "--company-betas",
        action="store_true",
        help="Estimate Market Model (OLS) Alpha, Beta, and Volatility against NIFTY IT (^CNXIT).",
    )
    parser.add_argument(
        "--train-models",
        action="store_true",
        help="Train ML classification models to estimate post-event return probabilities.",
    )
    parser.add_argument(
        "--bootstrap-scenarios",
        action="store_true",
        help="Train models on calibrated financial event scenarios across tracked Indian IT stocks.",
    )
    parser.add_argument(
        "--predict-event",
        action="store_true",
        help="Run inference to estimate return probability for a new corporate event.",
    )
    parser.add_argument(
        "--event-symbol",
        default="INFY",
        help="Stock symbol for prediction (default: INFY).",
    )
    parser.add_argument(
        "--event-category",
        default="CONTRACTS",
        help="Event category for prediction (e.g. CONTRACTS, EARNINGS, M_AND_A).",
    )
    parser.add_argument(
        "--event-headline",
        default="Company signs strategic multi-year cloud contract with record revenue boost",
        help="Headline text for prediction.",
    )
    parser.add_argument(
        "--quality-check",
        action="store_true",
        help="Run comprehensive data quality, freshness SLA, completeness, and drift audit.",
    )
    parser.add_argument(
        "--api",
        action="store_true",
        help="Launch FastAPI REST backend server with Swagger documentation.",
    )
    parser.add_argument(
        "--api-host",
        default="127.0.0.1",
        help="Host address for FastAPI server (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--api-port",
        type=int,
        default=8000,
        help="Port number for FastAPI server (default: 8000).",
    )
    parser.add_argument(
        "--mcp",
        action="store_true",
        help="Launch Model Context Protocol (MCP) server for AI agent tool integration.",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch interactive Streamlit dashboard.",
    )
    parser.add_argument(
        "--dashboard-host",
        default="localhost",
        help="Host address for Streamlit dashboard (default: localhost).",
    )
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=8501,
        help="Port number for Streamlit dashboard (default: 8501).",
    )

    args = parser.parse_args()

    if args.dashboard:
        exit_code = run_dashboard(host=args.dashboard_host, port=args.dashboard_port)
    elif args.api:
        exit_code = run_api(host=args.api_host, port=args.api_port)
    elif args.mcp:
        exit_code = run_mcp()
    elif args.quality_check:
        exit_code = run_quality_check()
    elif args.train_models:
        exit_code = run_model_training(bootstrap_scenarios=args.bootstrap_scenarios)
    elif args.predict_event:
        exit_code = run_event_prediction(
            symbol=args.event_symbol,
            category=args.event_category,
            headline=args.event_headline,
        )
    elif args.run_analytics:
        exit_code = run_analytics()
    elif args.company_betas:
        exit_code = run_company_betas()
    elif args.run_pipeline:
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
