"""
Unit tests for MarketPulse configuration and logging.
"""

from pathlib import Path
import logging
from marketpulse.config import Settings, setup_logging, DEFAULT_COMPANIES


def test_default_settings() -> None:
    """Verify that default settings load the expected IT companies and benchmark."""
    config = Settings()
    assert config.benchmark_symbol == "^CNXIT"
    assert len(config.tracked_symbols) == 7
    for symbol in ["INFY", "TCS", "WIPRO", "HCLTECH", "TECHM", "LTIM", "PERSISTENT"]:
        assert symbol in config.tracked_symbols
        assert symbol in config.companies


def test_settings_paths(tmp_path: Path) -> None:
    """Verify that paths are correctly resolved and directories can be created."""
    config = Settings(
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        raw_data_dir=tmp_path / "data" / "raw",
        processed_data_dir=tmp_path / "data" / "processed",
        logs_dir=tmp_path / "logs",
    )

    # Directories shouldn't exist yet in the temporary directory
    assert not config.raw_data_dir.exists()
    assert not config.processed_data_dir.exists()
    assert not config.logs_dir.exists()

    config.ensure_directories()

    assert config.raw_data_dir.is_dir()
    assert config.processed_data_dir.is_dir()
    assert config.logs_dir.is_dir()


def test_logging_setup(tmp_path: Path) -> None:
    """Verify that logger writes properly to console and rotating log file."""
    log_dir = tmp_path / "logs"
    log_file = "test_run.log"

    logger = setup_logging(
        log_level="DEBUG",
        logs_dir=log_dir,
        log_filename=log_file,
    )

    assert logger.level == logging.DEBUG
    assert len(logger.handlers) == 2  # StreamHandler (console) and RotatingFileHandler

    test_message = "Test log message for MarketPulse foundation"
    logger.info(test_message)

    # Check file exists and contains message
    target_log_file = log_dir / log_file
    assert target_log_file.exists()
    content = target_log_file.read_text(encoding="utf-8")
    assert test_message in content
