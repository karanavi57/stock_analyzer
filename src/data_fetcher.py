"""
data_fetcher.py
Handles all stock data retrieval via yfinance.
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional


class StockDataFetcher:
    """Fetches historical and real-time stock data."""

    VALID_PERIODS = ["1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"]
    VALID_INTERVALS = ["1m", "5m", "15m", "30m", "1h", "1d", "1wk", "1mo"]

    def __init__(self):
        self._cache: dict = {}

    def get_stock_info(self, ticker: str) -> dict:
        """Returns company metadata for a given ticker."""
        try:
            stock = yf.Ticker(ticker.upper())
            info = stock.info
            return {
                "name": info.get("longName", ticker),
                "sector": info.get("sector", "N/A"),
                "industry": info.get("industry", "N/A"),
                "market_cap": info.get("marketCap", 0),
                "pe_ratio": info.get("trailingPE", None),
                "dividend_yield": info.get("dividendYield", 0),
                "52w_high": info.get("fiftyTwoWeekHigh", 0),
                "52w_low": info.get("fiftyTwoWeekLow", 0),
                "avg_volume": info.get("averageVolume", 0),
                "description": info.get("longBusinessSummary", "No description available."),
            }
        except Exception as e:
            print(f"[StockDataFetcher] Error fetching info for {ticker}: {e}")
            return {}

    def get_historical_data(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d",
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """
        Downloads OHLCV historical data.

        Args:
            ticker:    Stock symbol, e.g. 'AAPL'
            period:    One of VALID_PERIODS
            interval:  One of VALID_INTERVALS
            use_cache: Return cached result if available

        Returns:
            DataFrame with columns: Open, High, Low, Close, Volume
        """
        cache_key = f"{ticker}_{period}_{interval}"
        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        if period not in self.VALID_PERIODS:
            raise ValueError(f"Invalid period '{period}'. Choose from {self.VALID_PERIODS}")
        if interval not in self.VALID_INTERVALS:
            raise ValueError(f"Invalid interval '{interval}'. Choose from {self.VALID_INTERVALS}")

        try:
            stock = yf.Ticker(ticker.upper())
            df = stock.history(period=period, interval=interval)

            if df.empty:
                raise ValueError(f"No data returned for ticker '{ticker}'.")

            df.index = pd.to_datetime(df.index)
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()

            if use_cache:
                self._cache[cache_key] = df

            return df

        except Exception as e:
            print(f"[StockDataFetcher] Error fetching data for {ticker}: {e}")
            raise

    def get_multiple_stocks(
        self, tickers: list[str], period: str = "1y", interval: str = "1d"
    ) -> dict[str, pd.DataFrame]:
        """Fetches data for a list of tickers. Returns a dict {ticker: DataFrame}."""
        results = {}
        for ticker in tickers:
            try:
                results[ticker] = self.get_historical_data(ticker, period, interval)
            except Exception as e:
                print(f"[StockDataFetcher] Skipping {ticker}: {e}")
        return results

    def get_current_price(self, ticker: str) -> Optional[float]:
        """Returns the latest closing price for a ticker."""
        try:
            df = self.get_historical_data(ticker, period="5d", interval="1d", use_cache=False)
            return float(df["Close"].iloc[-1])
        except Exception:
            return None

    def clear_cache(self):
        """Clears the in-memory data cache."""
        self._cache.clear()
