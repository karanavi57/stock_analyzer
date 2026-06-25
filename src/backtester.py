"""
backtester.py
Simple event-driven backtesting engine for trading strategies.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Trade:
    entry_date: pd.Timestamp
    entry_price: float
    exit_date: pd.Timestamp = None
    exit_price: float = None
    shares: float = 0.0
    pnl: float = 0.0
    return_pct: float = 0.0


@dataclass
class BacktestResult:
    trades: list[Trade] = field(default_factory=list)
    equity_curve: pd.Series = None
    total_return: float = 0.0
    annualized_return: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    total_trades: int = 0


class Backtester:
    """
    Backtests a strategy signal column against historical OHLCV data.

    Usage:
        bt = Backtester(initial_capital=10_000)
        result = bt.run(df_with_signals)
    """

    def __init__(self, initial_capital: float = 10_000.0, commission: float = 0.001):
        """
        Args:
            initial_capital: Starting portfolio cash in USD.
            commission:      Per-trade commission as a fraction (0.001 = 0.1%).
        """
        self.initial_capital = initial_capital
        self.commission = commission

    def run(self, df: pd.DataFrame, signal_col: str = "Signal") -> BacktestResult:
        """
        Runs the backtest over df.

        Expects df to have columns: Close, <signal_col>
        Signal: +1 = enter long, -1 = exit / short (we only go long here), 0 = hold.
        """
        if signal_col not in df.columns:
            raise ValueError(f"Column '{signal_col}' not found in DataFrame.")

        cash = self.initial_capital
        shares = 0.0
        position = False
        trades: list[Trade] = []
        equity: list[float] = []
        current_trade: Trade | None = None

        for i, (date, row) in enumerate(df.iterrows()):
            price = row["Close"]
            signal = row[signal_col]
            portfolio_value = cash + shares * price
            equity.append(portfolio_value)

            # Enter long
            if signal == 1 and not position:
                shares_to_buy = (cash * (1 - self.commission)) / price
                cost = shares_to_buy * price
                cash -= cost * (1 + self.commission)
                shares = shares_to_buy
                position = True
                current_trade = Trade(entry_date=date, entry_price=price, shares=shares)

            # Exit long
            elif signal == -1 and position:
                proceeds = shares * price * (1 - self.commission)
                cash += proceeds
                if current_trade:
                    current_trade.exit_date = date
                    current_trade.exit_price = price
                    current_trade.pnl = proceeds - (current_trade.shares * current_trade.entry_price)
                    current_trade.return_pct = (
                        (price - current_trade.entry_price) / current_trade.entry_price * 100
                    )
                    trades.append(current_trade)
                shares = 0.0
                position = False
                current_trade = None

        # Close any open position at end
        if position and current_trade:
            last_price = df["Close"].iloc[-1]
            proceeds = shares * last_price * (1 - self.commission)
            cash += proceeds
            current_trade.exit_date = df.index[-1]
            current_trade.exit_price = last_price
            current_trade.pnl = proceeds - (current_trade.shares * current_trade.entry_price)
            current_trade.return_pct = (
                (last_price - current_trade.entry_price) / current_trade.entry_price * 100
            )
            trades.append(current_trade)

        equity_series = pd.Series(equity, index=df.index)
        result = BacktestResult(
            trades=trades,
            equity_curve=equity_series,
            total_trades=len(trades),
        )
        result = self._compute_metrics(result)
        return result

    def _compute_metrics(self, result: BacktestResult) -> BacktestResult:
        equity = result.equity_curve
        if equity is None or len(equity) == 0:
            return result

        # Total return
        result.total_return = (equity.iloc[-1] - self.initial_capital) / self.initial_capital * 100

        # Annualised return
        years = (equity.index[-1] - equity.index[0]).days / 365.25
        if years > 0:
            result.annualized_return = (
                ((equity.iloc[-1] / self.initial_capital) ** (1 / years)) - 1
            ) * 100

        # Sharpe ratio (daily returns, annualised, risk-free=0)
        daily_returns = equity.pct_change().dropna()
        if daily_returns.std() > 0:
            result.sharpe_ratio = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)

        # Max drawdown
        rolling_max = equity.cummax()
        drawdown = (equity - rolling_max) / rolling_max
        result.max_drawdown = drawdown.min() * 100

        # Win rate
        if result.trades:
            wins = sum(1 for t in result.trades if t.pnl > 0)
            result.win_rate = wins / len(result.trades) * 100

        return result

    def summary(self, result: BacktestResult) -> str:
        lines = [
            "=" * 40,
            "  BACKTEST SUMMARY",
            "=" * 40,
            f"  Total Trades    : {result.total_trades}",
            f"  Win Rate        : {result.win_rate:.1f}%",
            f"  Total Return    : {result.total_return:.2f}%",
            f"  Annual. Return  : {result.annualized_return:.2f}%",
            f"  Sharpe Ratio    : {result.sharpe_ratio:.2f}",
            f"  Max Drawdown    : {result.max_drawdown:.2f}%",
            "=" * 40,
        ]
        return "\n".join(lines)
