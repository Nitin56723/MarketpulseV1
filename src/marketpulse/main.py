"""
Main entry point for MarketPulse.

Demonstrates initial system bootstrapping, configuration validation,
logging initialization, and component health check.
"""

import sys
from marketpulse.config import settings, setup_logging


def bootstrap() -> int:
    """
    Initializes system runtime, creates directories, and verifies configuration.

    Returns:
        Exit code (0 for success, non-zero for error).
    """
    # Ensure directory structure exists
    settings.ensure_directories()

    # Initialize logging
    logger = setup_logging(
        log_level=settings.log_level,
        logs_dir=settings.logs_dir,
    )

    logger.info("=" * 60)
    logger.info("Starting MarketPulse Platform (Module 1: Foundation)")
    logger.info("=" * 60)
    logger.info(f"Environment:       {settings.environment}")
    logger.info(f"Project Root:      {settings.project_root}")
    logger.info(f"Raw Data Dir:      {settings.raw_data_dir}")
    logger.info(f"Processed Data:    {settings.processed_data_dir}")
    logger.info(f"Logs Dir:          {settings.logs_dir}")
    logger.info(f"Benchmark Symbol:  {settings.benchmark_symbol}")
    logger.info(f"Tracked Stocks ({len(settings.tracked_symbols)}): {', '.join(settings.tracked_symbols)}")

    for symbol in settings.tracked_symbols:
        company_name = settings.companies.get(symbol, "Unknown")
        logger.info(f"  - [{symbol}] {company_name}")

    logger.info("Foundation initialized successfully. System ready for data ingestion.")
    return 0


def main() -> None:
    """CLI execution entrypoint."""
    exit_code = bootstrap()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
