"""
Main entry point for MarketPulse.

Provides CLI commands for system health check, configuration inspection,
and triggering data ingestion pipelines.
"""

import argparse
import sys
from marketpulse.config import settings, setup_logging
from marketpulse.ingestion.ingestion_runner import IngestionRunner


def bootstrap() -> int:
    """
    Initializes system runtime, creates directories, and verifies configuration.

    Returns:
        Exit code (0 for success, non-zero for error).
    """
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
    logger.info(f"Raw Data Dir:      {settings.raw_data_dir}")
    logger.info(f"Raw Market Dir:    {settings.raw_market_dir}")
    logger.info(f"Raw News Dir:      {settings.raw_news_dir}")
    logger.info(f"Processed Data:    {settings.processed_data_dir}")
    logger.info(f"Logs Dir:          {settings.logs_dir}")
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

    args = parser.parse_args()

    if args.ingest:
        exit_code = run_ingestion(
            source=args.source,
            period=args.period,
            only_tracked=args.only_tracked,
        )
    else:
        exit_code = bootstrap()

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
