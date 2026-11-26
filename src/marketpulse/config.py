"""
Configuration module for MarketPulse.

This module centralizes application settings, environment variable parsing,
file system paths, tracked financial assets, RSS news feeds, and logging.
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

# Aliases and keywords for associating news and corporate announcements with stocks
COMPANY_ALIASES: Dict[str, List[str]] = {
    "INFY": ["infosys", "infy", "salil parekh"],
    "TCS": ["tcs", "tata consultancy", "tata consultancy services", "k krithivasan"],
    "WIPRO": ["wipro", "srini pallia", "rishad premji", "azim premji"],
    "HCLTECH": ["hcl", "hcltech", "hcl technologies", "c vijayakumar", "roshni nadar"],
    "TECHM": ["tech mahindra", "techm", "mohit joshi"],
    "LTIM": ["ltimindtree", "ltim", "l&t infotech", "mindtree", "debashis chatterjee"],
    "PERSISTENT": ["persistent systems", "persistent", "sandeep kalra", "anand deshpande"],
}

# Corporate announcement & news event classification keywords
EVENT_KEYWORDS: Dict[str, List[str]] = {
    "EARNINGS": ["earnings", "quarterly result", "q1", "q2", "q3", "q4", "net profit", "revenue", "ebitda", "ebit", "pat"],
    "CONTRACTS": ["contract", "deal", "order win", "partnership", "agreement", "multi-year", "client win"],
    "M_AND_A": ["acquisition", "acquires", "merger", "stake purchase", "buyout", "divestment"],
    "DIVIDENDS_BUYBACKS": ["dividend", "interim dividend", "buyback", "bonus share", "payout"],
    "MANAGEMENT": ["ceo", "cfo", "resigns", "appoints", "leadership", "board of directors", "managing director"],
}

# Public RSS feeds for Indian financial news
DEFAULT_RSS_FEEDS: Dict[str, str] = {
    "Economic Times - Tech": "https://economictimes.indiatimes.com/tech/rssfeeds/13357270.cms",
    "Economic Times - Markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "Livemint - Companies": "https://www.livemint.com/rss/companies",
    "Livemint - Technology": "https://www.livemint.com/rss/technology",
}

DEFAULT_BENCHMARK = "^CNXIT"  # NIFTY IT benchmark index


@dataclass(frozen=True)
class Settings:
    """Immutable application settings container."""

    environment: str = os.getenv("ENVIRONMENT", "development")
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()

    # Ingestion network parameters
    request_timeout_seconds: int = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "15"))
    max_retries: int = int(os.getenv("MAX_RETRIES", "3"))
    backoff_factor: float = float(os.getenv("BACKOFF_FACTOR", "1.5"))

    # Base paths
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    raw_market_dir: Path = PROJECT_ROOT / "data" / "raw" / "market_data"
    raw_news_dir: Path = PROJECT_ROOT / "data" / "raw" / "news"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    logs_dir: Path = PROJECT_ROOT / "logs"

    # Medallion Data Lake Paths (Module 3)
    bronze_dir: Path = PROJECT_ROOT / "data" / "bronze"
    bronze_market_dir: Path = PROJECT_ROOT / "data" / "bronze" / "market_data"
    bronze_news_dir: Path = PROJECT_ROOT / "data" / "bronze" / "news"

    silver_dir: Path = PROJECT_ROOT / "data" / "silver"
    silver_market_dir: Path = PROJECT_ROOT / "data" / "silver" / "stock_prices"
    silver_news_dir: Path = PROJECT_ROOT / "data" / "silver" / "news_articles"

    gold_dir: Path = PROJECT_ROOT / "data" / "gold"
    gold_returns_dir: Path = PROJECT_ROOT / "data" / "gold" / "daily_returns"
    gold_metrics_dir: Path = PROJECT_ROOT / "data" / "gold" / "company_metrics"

    # Quarantine Paths (Module 4)
    quarantine_dir: Path = PROJECT_ROOT / "data" / "quarantine"
    quarantine_market_dir: Path = PROJECT_ROOT / "data" / "quarantine" / "market_data"
    quarantine_news_dir: Path = PROJECT_ROOT / "data" / "quarantine" / "news"

    # Relational Warehouse (Module 5)
    database_url: str = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{PROJECT_ROOT / 'data' / 'marketpulse_warehouse.db'}",
    )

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
    company_aliases: Dict[str, List[str]] = field(
        default_factory=lambda: COMPANY_ALIASES.copy()
    )
    event_keywords: Dict[str, List[str]] = field(
        default_factory=lambda: EVENT_KEYWORDS.copy()
    )
    rss_feeds: Dict[str, str] = field(
        default_factory=lambda: DEFAULT_RSS_FEEDS.copy()
    )

    def ensure_directories(self) -> None:
        """Create necessary project runtime directories if they do not exist."""
        for path in (
            self.raw_data_dir,
            self.raw_market_dir,
            self.raw_news_dir,
            self.bronze_dir,
            self.bronze_market_dir,
            self.bronze_news_dir,
            self.silver_dir,
            self.silver_market_dir,
            self.silver_news_dir,
            self.gold_dir,
            self.gold_returns_dir,
            self.gold_metrics_dir,
            self.quarantine_dir,
            self.quarantine_market_dir,
            self.quarantine_news_dir,
            self.processed_data_dir,
            self.logs_dir,
        ):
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
