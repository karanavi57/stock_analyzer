"""
charts.py
Builds Plotly figures for the Dash dashboard.
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


COLORS = {
    "bg": "#0f1117",
    "card": "#1a1d2e",
    "accent": "#00d4aa",
    "red": "#ff4b6e",
    "yellow": "#ffd166",
    "text": "#e0e0e0",
    "grid": "#2a2d3e",
}


def _base_layout(title: str) -> dict:
    return dict(
        title=dict(text=title, font=dict(color=COLORS["text"], size=16)),
        paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["card"],
        font=dict(color=COLORS["text"]),
        xaxis=dict(gridcolor=COLORS["grid"], showgrid=True),
        yaxis=dict(gridcolor=COLORS["grid"], showgrid=True),
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(bgcolor=COLORS["card"], bordercolor=COLORS["grid"]),
    )


def candlestick_chart(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Full candlestick chart with volume, Bollinger Bands, and MA overlays."""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.75, 0.25],
        vertical_spacing=0.03,
        subplot_titles=(f"{ticker} Price", "Volume"),
    )

    # Candlesticks
    fig.add_trace(
        go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"],
            low=df["Low"], close=df["Close"],
            name="OHLC",
            increasing_line_color=COLORS["accent"],
            decreasing_line_color=COLORS["red"],
        ),
        row=1, col=1,
    )

    # Moving averages
    for col, color in [("SMA_20", "#ffd166"), ("SMA_50", "#a78bfa"), ("SMA_200", "#60a5fa")]:
        if col in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df[col], name=col, line=dict(color=color, width=1.2)),
                row=1, col=1,
            )

    # Bollinger Bands
    if "BB_Upper" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["BB_Upper"], name="BB Upper",
                line=dict(color="#94a3b8", width=0.8, dash="dot"),
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["BB_Lower"], name="BB Lower",
                line=dict(color="#94a3b8", width=0.8, dash="dot"),
                fill="tonexty", fillcolor="rgba(148,163,184,0.07)",
            ),
            row=1, col=1,
        )

    # Volume bars
    colors = [COLORS["accent"] if c >= o else COLORS["red"]
              for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(
        go.Bar(x=df.index, y=df["Volume"], name="Volume",
               marker_color=colors, opacity=0.7),
        row=2, col=1,
    )

    layout = _base_layout(f"{ticker} — Candlestick Chart")
    layout.update(xaxis_rangeslider_visible=False)
    fig.update_layout(**layout)
    return fig


def rsi_chart(df: pd.DataFrame) -> go.Figure:
    """RSI chart with overbought / oversold zones."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                   line=dict(color=COLORS["accent"], width=1.5))
    )
    fig.add_hline(y=70, line_dash="dash", line_color=COLORS["red"],
                  annotation_text="Overbought (70)")
    fig.add_hline(y=30, line_dash="dash", line_color=COLORS["accent"],
                  annotation_text="Oversold (30)")
    fig.add_hrect(y0=70, y1=100, fillcolor=COLORS["red"], opacity=0.05, line_width=0)
    fig.add_hrect(y0=0, y1=30, fillcolor=COLORS["accent"], opacity=0.05, line_width=0)
    fig.update_layout(**_base_layout("RSI (14)"))
    fig.update_yaxes(range=[0, 100])
    return fig


def macd_chart(df: pd.DataFrame) -> go.Figure:
    """MACD chart with histogram."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4],
                        vertical_spacing=0.05)

    fig.add_trace(
        go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                   line=dict(color=COLORS["accent"], width=1.5)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal",
                   line=dict(color=COLORS["yellow"], width=1.2)),
        row=1, col=1,
    )

    colors = [COLORS["accent"] if v >= 0 else COLORS["red"] for v in df["MACD_Hist"]]
    fig.add_trace(
        go.Bar(x=df.index, y=df["MACD_Hist"], name="Histogram", marker_color=colors),
        row=2, col=1,
    )
    fig.update_layout(**_base_layout("MACD (12, 26, 9)"))
    return fig


def equity_curve_chart(equity: pd.Series, ticker: str) -> go.Figure:
    """Portfolio equity curve from backtest results."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=equity.index, y=equity, name="Portfolio Value",
            line=dict(color=COLORS["accent"], width=2),
            fill="tozeroy", fillcolor="rgba(0,212,170,0.08)",
        )
    )
    fig.update_layout(**_base_layout(f"{ticker} — Backtest Equity Curve"))
    return fig


def comparison_chart(stocks: dict[str, pd.DataFrame]) -> go.Figure:
    """Normalised price comparison chart (rebased to 100)."""
    fig = go.Figure()
    palette = ["#00d4aa", "#ffd166", "#a78bfa", "#60a5fa", "#ff4b6e", "#fb923c"]
    for i, (ticker, df) in enumerate(stocks.items()):
        rebased = df["Close"] / df["Close"].iloc[0] * 100
        fig.add_trace(
            go.Scatter(x=df.index, y=rebased, name=ticker,
                       line=dict(color=palette[i % len(palette)], width=1.8))
        )
    fig.update_layout(**_base_layout("Normalised Price Comparison (Base = 100)"))
    return fig
