"""
tests/test_indicators.py
Unit tests for the TechnicalIndicators and SignalGenerator classes.
Run: pytest tests/ -v
"""

import pytest
import pandas as pd
import numpy as np
from src.indicators import TechnicalIndicators, SignalGenerator


@pytest.fixture
def sample_df():
    """Creates a synthetic OHLCV DataFrame with 300 rows for testing."""
    np.random.seed(42)
    n = 300
    dates = pd.date_range("2023-01-01", periods=n, freq="B")
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.3)
    open_ = close + np.random.randn(n) * 0.2
    volume = np.random.randint(1_000_000, 10_000_000, size=n).astype(float)

    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


class TestMovingAverages:
    def test_sma_columns_created(self, sample_df):
        df = TechnicalIndicators.add_moving_averages(sample_df, windows=[20, 50])
        assert "SMA_20" in df.columns
        assert "SMA_50" in df.columns

    def test_ema_columns_created(self, sample_df):
        df = TechnicalIndicators.add_moving_averages(sample_df, windows=[20])
        assert "EMA_20" in df.columns

    def test_sma_length_matches(self, sample_df):
        df = TechnicalIndicators.add_moving_averages(sample_df)
        assert len(df) == len(sample_df)

    def test_sma_value_is_numeric(self, sample_df):
        df = TechnicalIndicators.add_moving_averages(sample_df, windows=[20])
        valid = df["SMA_20"].dropna()
        assert valid.dtype in [np.float32, np.float64, float]


class TestRSI:
    def test_rsi_column_exists(self, sample_df):
        df = TechnicalIndicators.add_rsi(sample_df)
        assert "RSI" in df.columns

    def test_rsi_range(self, sample_df):
        df = TechnicalIndicators.add_rsi(sample_df)
        rsi = df["RSI"].dropna()
        assert (rsi >= 0).all() and (rsi <= 100).all()


class TestMACD:
    def test_macd_columns_exist(self, sample_df):
        df = TechnicalIndicators.add_macd(sample_df)
        for col in ["MACD", "MACD_Signal", "MACD_Hist"]:
            assert col in df.columns

    def test_macd_histogram_is_diff(self, sample_df):
        df = TechnicalIndicators.add_macd(sample_df)
        diff = (df["MACD"] - df["MACD_Signal"]).dropna()
        hist = df["MACD_Hist"].dropna()
        pd.testing.assert_series_equal(
            diff.reset_index(drop=True),
            hist.reset_index(drop=True),
            check_names=False,
            atol=1e-6,
        )


class TestBollingerBands:
    def test_bb_columns_exist(self, sample_df):
        df = TechnicalIndicators.add_bollinger_bands(sample_df)
        for col in ["BB_Upper", "BB_Middle", "BB_Lower", "BB_Width"]:
            assert col in df.columns

    def test_upper_above_lower(self, sample_df):
        df = TechnicalIndicators.add_bollinger_bands(sample_df).dropna()
        assert (df["BB_Upper"] >= df["BB_Lower"]).all()


class TestAddAll:
    def test_all_indicator_columns_present(self, sample_df):
        df = TechnicalIndicators.add_all(sample_df)
        expected = ["RSI", "MACD", "BB_Upper", "ATR", "OBV", "Stoch_K"]
        for col in expected:
            assert col in df.columns, f"Missing column: {col}"

    def test_no_rows_dropped(self, sample_df):
        df = TechnicalIndicators.add_all(sample_df)
        assert len(df) == len(sample_df)


class TestSignalGenerator:
    def test_signal_column_exists(self, sample_df):
        df = TechnicalIndicators.add_all(sample_df)
        df = SignalGenerator.generate_signals(df)
        assert "Signal" in df.columns
        assert "Signal_Label" in df.columns

    def test_signal_values(self, sample_df):
        df = TechnicalIndicators.add_all(sample_df)
        df = SignalGenerator.generate_signals(df)
        assert set(df["Signal"].unique()).issubset({-1, 0, 1})

    def test_signal_label_values(self, sample_df):
        df = TechnicalIndicators.add_all(sample_df)
        df = SignalGenerator.generate_signals(df)
        assert set(df["Signal_Label"].unique()).issubset({"BUY", "SELL", "HOLD"})
