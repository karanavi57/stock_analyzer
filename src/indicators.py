"""
indicators.py
Computes technical indicators on OHLCV DataFrames using the 'ta' library.
"""

import pandas as pd
import numpy as np
from ta.trend import MACD, EMAIndicator, SMAIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange


class TechnicalIndicators:
    """
    Adds technical indicators to a stock DataFrame.

    All methods accept a DataFrame with at least [Open, High, Low, Close, Volume]
    and return an enriched copy with new indicator columns.
    """

    @staticmethod
    def add_moving_averages(df: pd.DataFrame, windows: list[int] = [20, 50, 200]) -> pd.DataFrame:
        """Adds Simple and Exponential Moving Averages."""
        df = df.copy()
        for w in windows:
            df[f"SMA_{w}"] = SMAIndicator(close=df["Close"], window=w).sma_indicator()
            df[f"EMA_{w}"] = EMAIndicator(close=df["Close"], window=w).ema_indicator()
        return df

    @staticmethod
    def add_rsi(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
        """Adds RSI (Relative Strength Index). Overbought >70, oversold <30."""
        df = df.copy()
        df["RSI"] = RSIIndicator(close=df["Close"], window=window).rsi()
        return df

    @staticmethod
    def add_macd(
        df: pd.DataFrame,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9,
    ) -> pd.DataFrame:
        """Adds MACD line, signal line, and histogram."""
        df = df.copy()
        macd = MACD(close=df["Close"], window_fast=fast, window_slow=slow, window_sign=signal)
        df["MACD"] = macd.macd()
        df["MACD_Signal"] = macd.macd_signal()
        df["MACD_Hist"] = macd.macd_diff()
        return df

    @staticmethod
    def add_bollinger_bands(df: pd.DataFrame, window: int = 20, std: float = 2.0) -> pd.DataFrame:
        """Adds Bollinger Bands: upper band, middle band (SMA), lower band."""
        df = df.copy()
        bb = BollingerBands(close=df["Close"], window=window, window_dev=std)
        df["BB_Upper"] = bb.bollinger_hband()
        df["BB_Middle"] = bb.bollinger_mavg()
        df["BB_Lower"] = bb.bollinger_lband()
        df["BB_Width"] = bb.bollinger_wband()
        return df

    @staticmethod
    def add_stochastic(df: pd.DataFrame, window: int = 14, smooth: int = 3) -> pd.DataFrame:
        """Adds Stochastic Oscillator %K and %D."""
        df = df.copy()
        stoch = StochasticOscillator(
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            window=window,
            smooth_window=smooth,
        )
        df["Stoch_K"] = stoch.stoch()
        df["Stoch_D"] = stoch.stoch_signal()
        return df

    @staticmethod
    def add_atr(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
        """Adds Average True Range (ATR) for volatility measurement."""
        df = df.copy()
        atr = AverageTrueRange(high=df["High"], low=df["Low"], close=df["Close"], window=window)
        df["ATR"] = atr.average_true_range()
        return df

    @staticmethod
    def add_volume_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Adds OBV (On-Balance Volume) and Volume SMA."""
        df = df.copy()
        obv = [0]
        for i in range(1, len(df)):
            if df["Close"].iloc[i] > df["Close"].iloc[i - 1]:
                obv.append(obv[-1] + df["Volume"].iloc[i])
            elif df["Close"].iloc[i] < df["Close"].iloc[i - 1]:
                obv.append(obv[-1] - df["Volume"].iloc[i])
            else:
                obv.append(obv[-1])
        df["OBV"] = obv
        df["Volume_SMA_20"] = df["Volume"].rolling(window=20).mean()
        return df

    @classmethod
    def add_all(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Applies all indicators in one call."""
        df = cls.add_moving_averages(df)
        df = cls.add_rsi(df)
        df = cls.add_macd(df)
        df = cls.add_bollinger_bands(df)
        df = cls.add_stochastic(df)
        df = cls.add_atr(df)
        df = cls.add_volume_indicators(df)
        return df


class SignalGenerator:
    """
    Generates BUY / SELL / HOLD signals based on indicator thresholds.
    """

    @staticmethod
    def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds a 'Signal' column: +1 = BUY, -1 = SELL, 0 = HOLD.
        Requires RSI, MACD, MACD_Signal, SMA_20, SMA_50 columns.
        """
        df = df.copy()
        df["Signal"] = 0

        # RSI signals
        df.loc[df["RSI"] < 30, "Signal"] += 1   # Oversold → BUY
        df.loc[df["RSI"] > 70, "Signal"] -= 1   # Overbought → SELL

        # MACD crossover signals
        df["MACD_Cross"] = np.where(df["MACD"] > df["MACD_Signal"], 1, -1)
        df["Signal"] += df["MACD_Cross"]

        # Golden/Death Cross (SMA 20 vs SMA 50)
        if "SMA_20" in df.columns and "SMA_50" in df.columns:
            df.loc[df["SMA_20"] > df["SMA_50"], "Signal"] += 1
            df.loc[df["SMA_20"] < df["SMA_50"], "Signal"] -= 1

        # Normalise to -1, 0, +1
        df["Signal"] = df["Signal"].apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))

        # Human-readable label
        df["Signal_Label"] = df["Signal"].map({1: "BUY", -1: "SELL", 0: "HOLD"})

        return df
