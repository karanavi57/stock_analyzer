"""
tests/test_backtester.py
Unit tests for the Backtester class.
"""

import pytest
import pandas as pd
import numpy as np
from src.backtester import Backtester, BacktestResult


@pytest.fixture
def trending_df():
    """Steadily rising price with BUY signal at start, SELL at end."""
    n = 100
    dates = pd.date_range("2023-01-01", periods=n, freq="B")
    close = 100 + np.arange(n) * 0.5   # linear uptrend
    signal = [0] * n
    signal[0] = 1    # BUY on day 1
    signal[-1] = -1  # SELL on last day

    return pd.DataFrame({"Close": close, "Signal": signal}, index=dates)


@pytest.fixture
def alternating_df():
    """Alternates BUY and SELL signals every 10 days."""
    n = 100
    dates = pd.date_range("2023-01-01", periods=n, freq="B")
    close = 100 + np.sin(np.linspace(0, 4 * np.pi, n)) * 10
    signal = [0] * n
    for i in range(0, n, 20):
        if i < n:
            signal[i] = 1
        if i + 10 < n:
            signal[i + 10] = -1

    return pd.DataFrame({"Close": close, "Signal": signal}, index=dates)


class TestBacktesterInit:
    def test_default_capital(self):
        bt = Backtester()
        assert bt.initial_capital == 10_000

    def test_custom_capital(self):
        bt = Backtester(initial_capital=50_000)
        assert bt.initial_capital == 50_000


class TestBacktesterRun:
    def test_returns_result_object(self, trending_df):
        bt = Backtester()
        result = bt.run(trending_df)
        assert isinstance(result, BacktestResult)

    def test_positive_return_on_uptrend(self, trending_df):
        bt = Backtester()
        result = bt.run(trending_df)
        assert result.total_return > 0

    def test_equity_curve_length(self, trending_df):
        bt = Backtester()
        result = bt.run(trending_df)
        assert len(result.equity_curve) == len(trending_df)

    def test_trade_count(self, trending_df):
        bt = Backtester()
        result = bt.run(trending_df)
        assert result.total_trades >= 1

    def test_missing_signal_column_raises(self, trending_df):
        bt = Backtester()
        df = trending_df.drop(columns=["Signal"])
        with pytest.raises(ValueError, match="'Signal' not found"):
            bt.run(df)

    def test_win_rate_between_0_and_100(self, alternating_df):
        bt = Backtester()
        result = bt.run(alternating_df)
        assert 0 <= result.win_rate <= 100

    def test_max_drawdown_is_non_positive(self, trending_df):
        bt = Backtester()
        result = bt.run(trending_df)
        assert result.max_drawdown <= 0


class TestBacktesterSummary:
    def test_summary_is_string(self, trending_df):
        bt = Backtester()
        result = bt.run(trending_df)
        summary = bt.summary(result)
        assert isinstance(summary, str)
        assert "BACKTEST SUMMARY" in summary
