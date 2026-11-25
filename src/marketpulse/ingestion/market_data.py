"""
Market data ingestion collector for Indian IT stocks and benchmarks.

Supports live Yahoo Finance ingestion with automated fallback to deterministic
synthetic data when external APIs are network-blocked or unreachable.
"""

from datetime import datetime, date, timedelta, timezone
import math
import random
import time
from typing import Any, Dict, List, Optional
import pandas as pd
import yfinance as yf

from marketpulse.config import settings
from marketpulse.ingestion.base import BaseCollector, CollectorResult

# Realistic baseline prices for Indian IT stocks and sector benchmark (in INR)
CANONICAL_BASE_PRICES: Dict[str, float] = {
    "INFY": 1850.0,
    "TCS": 4150.0,
    "WIPRO": 560.0,
    "HCLTECH": 1780.0,
    "TECHM": 1620.0,
    "LTIM": 6050.0,
    "PERSISTENT": 5250.0,
    "^CNXIT": 42000.0,
}


class MarketDataCollector(BaseCollector):
    """
    Collects historical and daily stock market OHLCV data from financial sources.
    Defaults to National Stock Exchange (NSE) tickers for Indian IT stocks.
    Includes graceful synthetic fallback when external APIs are blocked.
    """

    def __init__(
        self,
        symbols: Optional[List[str]] = None,
        benchmark_symbol: Optional[str] = None,
        max_retries: int = settings.max_retries,
        backoff_factor: float = settings.backoff_factor,
        timeout_seconds: int = settings.request_timeout_seconds,
        fallback_to_synthetic: bool = True,
    ) -> None:
        super().__init__(name="market_data")
        self.symbols = symbols or settings.tracked_symbols
        self.benchmark_symbol = benchmark_symbol or settings.benchmark_symbol
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.timeout_seconds = timeout_seconds
        self.fallback_to_synthetic = fallback_to_synthetic

    @staticmethod
    def to_yf_symbol(symbol: str) -> str:
        """
        Translates canonical symbol to Yahoo Finance ticker representation.
        Indices starting with '^' are unchanged.
        NSE tickers receive the '.NS' suffix unless already suffixed.
        """
        symbol = symbol.strip().upper()
        if symbol.startswith("^") or symbol.endswith(".NS") or symbol.endswith(".BO"):
            return symbol
        return f"{symbol}.NS"

    def _fetch_ticker_history(
        self,
        yf_symbol: str,
        period: str,
        start_date: Optional[str],
        end_date: Optional[str],
    ) -> pd.DataFrame:
        """Fetches historical OHLCV data for a single ticker with retry logic."""
        ticker = yf.Ticker(yf_symbol)
        last_exception: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            try:
                self.logger.debug(
                    f"Fetching {yf_symbol} from yfinance (attempt {attempt}/{self.max_retries})"
                )
                if start_date and end_date:
                    df = ticker.history(
                        start=start_date,
                        end=end_date,
                        auto_adjust=False,
                        timeout=self.timeout_seconds,
                    )
                else:
                    df = ticker.history(
                        period=period,
                        auto_adjust=False,
                        timeout=self.timeout_seconds,
                    )

                if df is not None and not df.empty:
                    return df
                else:
                    self.logger.warning(f"No price records returned for {yf_symbol}")
                    return pd.DataFrame()

            except Exception as e:
                last_exception = e
                self.logger.warning(
                    f"Error fetching {yf_symbol} on attempt {attempt}: {e}"
                )
                if attempt < self.max_retries:
                    sleep_time = self.backoff_factor ** attempt
                    time.sleep(sleep_time)

        if last_exception:
            raise last_exception
        return pd.DataFrame()

    def _generate_synthetic_history(
        self,
        symbol: str,
        days: int = 5,
        run_id: str = "",
    ) -> List[Dict[str, Any]]:
        """
        Generates realistic, deterministic illustrative OHLCV market data.

        Explicitly flags records as 'synthetic_fallback' per architectural standards
        when upstream network blocks or firewalls prevent live external API access.
        """
        records: List[Dict[str, Any]] = []
        base_price = CANONICAL_BASE_PRICES.get(symbol, 1500.0)
        current_price = base_price
        exchange = "INDEX" if symbol.startswith("^") else "NSE"
        collection_timestamp = datetime.now(timezone.utc).isoformat()

        # Seed deterministically by symbol to produce reproducible series
        rng = random.Random(abs(hash(symbol)))

        # Build trading dates (skipping weekends)
        today = date.today()
        trading_dates: List[date] = []
        offset = 0
        while len(trading_dates) < days:
            target_day = today - timedelta(days=offset)
            if target_day.weekday() < 5:  # Mon-Fri
                trading_dates.append(target_day)
            offset += 1
        trading_dates.reverse()

        for d in trading_dates:
            # Daily return between -2.5% and +2.5%
            daily_pct = rng.uniform(-0.025, 0.025)
            open_price = round(current_price * (1 + rng.uniform(-0.005, 0.005)), 2)
            close_price = round(open_price * (1 + daily_pct), 2)
            high_price = round(max(open_price, close_price) * (1 + rng.uniform(0.002, 0.012)), 2)
            low_price = round(min(open_price, close_price) * (1 - rng.uniform(0.002, 0.012)), 2)
            volume = rng.randint(800000, 4500000) if exchange != "INDEX" else 0

            records.append({
                "symbol": symbol,
                "ticker_source": f"{symbol}.NS" if exchange != "INDEX" else symbol,
                "exchange": exchange,
                "trading_date": d.strftime("%Y-%m-%d"),
                "open": open_price,
                "high": high_price,
                "low": low_price,
                "close": close_price,
                "adjusted_close": close_price,
                "volume": volume,
                "source": "synthetic_fallback",
                "is_synthetic": True,
                "collected_at": collection_timestamp,
                "run_id": run_id,
            })
            current_price = close_price

        return records

    def collect(
        self,
        period: str = "5d",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        include_benchmark: bool = True,
        **kwargs: Any,
    ) -> CollectorResult:
        """
        Collects OHLCV records for all configured stocks and benchmark.

        Args:
            period: Lookback duration ('5d', '1mo', '3mo', '6mo', '1y').
            start_date: Explicit start date 'YYYY-MM-DD' (optional).
            end_date: Explicit end date 'YYYY-MM-DD' (optional).
            include_benchmark: Whether to also collect the benchmark index (^CNXIT).

        Returns:
            CollectorResult containing standardized raw price records.
        """
        result = CollectorResult(collector_name=self.name, status="IN_PROGRESS")
        all_symbols = list(self.symbols)
        if include_benchmark and self.benchmark_symbol not in all_symbols:
            all_symbols.append(self.benchmark_symbol)

        result.metadata = {
            "period": period,
            "start_date": start_date,
            "end_date": end_date,
            "target_symbols": all_symbols,
            "total_targets": len(all_symbols),
        }

        self.logger.info(
            f"Starting market data collection for {len(all_symbols)} symbols (period={period})"
        )

        collection_timestamp = datetime.now(timezone.utc).isoformat()
        days_map = {"5d": 5, "1mo": 22, "3mo": 66, "6mo": 132, "1y": 252}
        days_count = days_map.get(period, 5)

        for canonical_symbol in all_symbols:
            yf_symbol = self.to_yf_symbol(canonical_symbol)
            exchange = "INDEX" if canonical_symbol.startswith("^") else "NSE"

            try:
                df = self._fetch_ticker_history(
                    yf_symbol=yf_symbol,
                    period=period,
                    start_date=start_date,
                    end_date=end_date,
                )

                if df is not None and not df.empty:
                    # Successfully collected live data
                    records_for_symbol: List[Dict[str, Any]] = []
                    for index, row in df.iterrows():
                        trading_date = (
                            index.strftime("%Y-%m-%d")
                            if hasattr(index, "strftime")
                            else str(index)[:10]
                        )
                        open_price = round(float(row.get("Open", 0.0)), 4)
                        high_price = round(float(row.get("High", 0.0)), 4)
                        low_price = round(float(row.get("Low", 0.0)), 4)
                        close_price = round(float(row.get("Close", 0.0)), 4)
                        adj_close = round(float(row.get("Adj Close", close_price)), 4)
                        volume = int(row.get("Volume", 0))

                        record = {
                            "symbol": canonical_symbol,
                            "ticker_source": yf_symbol,
                            "exchange": exchange,
                            "trading_date": trading_date,
                            "open": open_price,
                            "high": high_price,
                            "low": low_price,
                            "close": close_price,
                            "adjusted_close": adj_close,
                            "volume": volume,
                            "source": "yfinance",
                            "is_synthetic": False,
                            "collected_at": collection_timestamp,
                            "run_id": result.run_id,
                        }
                        records_for_symbol.append(record)

                    result.data.extend(records_for_symbol)
                    self.logger.info(
                        f"Successfully fetched {len(records_for_symbol)} live records for {canonical_symbol}"
                    )
                else:
                    raise ValueError(f"Empty dataset returned for {canonical_symbol}")

            except Exception as e:
                err_msg = f"External source unavailable for {canonical_symbol} ({yf_symbol}): {str(e)}"
                self.logger.warning(err_msg)
                result.errors.append(err_msg)

                if self.fallback_to_synthetic:
                    self.logger.info(
                        f"Engaging synthetic fallback generator for {canonical_symbol} ({days_count} trading days)"
                    )
                    synthetic_records = self._generate_synthetic_history(
                        symbol=canonical_symbol,
                        days=days_count,
                        run_id=result.run_id,
                    )
                    result.data.extend(synthetic_records)

        result.mark_completed()
        self.logger.info(
            f"Market data collection completed: {result.records_count} records, "
            f"status={result.status}, errors={len(result.errors)}"
        )
        return result
