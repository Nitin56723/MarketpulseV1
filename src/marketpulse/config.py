"""
Configuration module for MarketPulse.

This module centralizes application settings, environment variable parsing,
file system paths, and logging configuration.
"""

from dataclasses import dataclass, field
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

# Define project root directory (three levels up from src/marketpulse/config.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Load environment variables from .env file at project root if present
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

# Canonical Indian IT companies tracked by MarketPulse
DEFAULT_COMPANIES: Dict[str, str] = {
    "INFY": "Infosys Limited",
    "TCS": "Tata Consultancy Services Limited",
    "WIPRO": "Wipro Limited",
    "HCLTECH": "HCL Technologies Limited",
    "TECHM": "Tech Mahindra Limited",
    "LTIM": "LTIMindtree Limited",
    "PERSISTENT": "Persistent Systems Limited",
}

DEFAULT_BENCHMARK = "^CNXIT"  # NIFTY IT benchmark index


@dataclass(frozen=True)
class Settings:
    """Immutable application settings container."""

    environment: str = os.getenv("ENVIRONMENT", "development")
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()

    # Base paths
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    logs_dir: Path = PROJECT_ROOT / "logs"

    # Market assets
    benchmark_symbol: str = os.getenv("BENCHMARK_SYMBOL", DEFAULT_BENCHMARK)
    tracked_symbols: List[str] = field(
        default_factory=lambda: [
            s.strip()
            for s in os.getenv("TRACKED_SYMBOLS", ",".join(DEFAULT_COMPANIES.keys())).split(",")
            if s.strip()
        ]
    )
    companies: Dict[str, str] = field(
        default_factory=lambda: DEFAULT_COMPANIES.copy()
    )

    def ensure_directories(self) -> None:
        """Create necessary project runtime directories if they do not exist."""
        for path in (self.raw_data_dir, self.processed_data_dir, self.logs_dir):
            path.mkdir(parents=True, exist_ok=True)


def setup_logging(
    log_level: str = "INFO",
    logs_dir: Path = PROJECT_ROOT / "logs",
    log_filename: str = "marketpulse.log",
) -> logging.Logger:
    """
    Configures root logger with both Console and Rotating File handlers.

    Args:
        log_level: Logging level string ('DEBUG', 'INFO', 'WARNING', etc.).
        logs_dir: Path to directory where log files should be stored.
        log_filename: Name of the log file.

    Returns:
        The configured logger instance.
    """
    logs_dir.mkdir(parents=True, exist_ok=True)
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)

    logger = logging.getLogger("marketpulse")
    logger.setLevel(numeric_level)

    # Avoid duplicate handlers if setup_logging is invoked multiple times
    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 1. Console Handler (stdout)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 2. Rotating File Handler (max 10MB per file, keeping 5 backup rotations)
    log_file_path = logs_dir / log_filename
    file_handler = RotatingFileHandler(
        filename=log_file_path,
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


# Global singleton instance of settings
settings = Settings()
