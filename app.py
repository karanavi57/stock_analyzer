"""
app.py
Stock Market Analyzer — Dash Dashboard
Run: python app.py
Then open http://localhost:8050 in your browser.
"""

import dash
from dash import dcc, html, Input, Output, State, callback
import dash_bootstrap_components as dbc
import pandas as pd

from src.data_fetcher import StockDataFetcher
from src.indicators import TechnicalIndicators, SignalGenerator
from src.backtester import Backtester
from src.predictor import PricePredictor
from src.charts import (
    candlestick_chart, rsi_chart, macd_chart,
    equity_curve_chart, comparison_chart,
)

# ── App init ──────────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="Stock Analyzer",
    suppress_callback_exceptions=True,
)

fetcher = StockDataFetcher()

# ── Layout helpers ─────────────────────────────────────────────────────────────

CARD_STYLE = {
    "backgroundColor": "#1a1d2e",
    "borderRadius": "12px",
    "padding": "20px",
    "marginBottom": "16px",
    "border": "1px solid #2a2d3e",
}

def kpi_card(title, value, color="#00d4aa"):
    return dbc.Card(
        dbc.CardBody([
            html.P(title, style={"color": "#94a3b8", "fontSize": "12px", "marginBottom": "4px"}),
            html.H4(value, style={"color": color, "fontWeight": "700"}),
        ]),
        style={**CARD_STYLE, "padding": "12px 16px"},
    )


# ── Layout ─────────────────────────────────────────────────────────────────────
app.layout = dbc.Container(
    fluid=True,
    style={"backgroundColor": "#0f1117", "minHeight": "100vh", "padding": "24px"},
    children=[
        # Header
        html.Div([
            html.H2("📈 Stock Market Analyzer",
                    style={"color": "#00d4aa", "fontWeight": "800", "marginBottom": "4px"}),
            html.P("Live data · Technical indicators · ML predictions · Backtesting",
                   style={"color": "#64748b", "marginBottom": "24px"}),
        ]),

        # Controls
        dbc.Row([
            dbc.Col([
                dbc.InputGroup([
                    dbc.Input(id="ticker-input", placeholder="Ticker (e.g. AAPL)",
                              value="AAPL", debounce=True,
                              style={"backgroundColor": "#1a1d2e", "color": "#e0e0e0",
                                     "border": "1px solid #2a2d3e"}),
                    dbc.Button("Analyse", id="analyse-btn", color="success", n_clicks=0),
                ]),
            ], width=4),
            dbc.Col([
                dcc.Dropdown(
                    id="period-dropdown",
                    options=[{"label": p, "value": p}
                             for p in ["1mo", "3mo", "6mo", "1y", "2y", "5y"]],
                    value="1y",
                    clearable=False,
                    style={"backgroundColor": "#1a1d2e", "color": "#0f1117"},
                ),
            ], width=2),
            dbc.Col([
                dbc.Input(
                    id="compare-input",
                    placeholder="Compare: MSFT,GOOG,AMZN",
                    style={"backgroundColor": "#1a1d2e", "color": "#e0e0e0",
                           "border": "1px solid #2a2d3e"},
                ),
            ], width=4),
            dbc.Col([
                dbc.Button("Compare", id="compare-btn", color="primary", n_clicks=0),
            ], width=2),
        ], className="mb-4"),

        # Loading wrapper
        dcc.Loading(
            id="loading",
            type="circle",
            color="#00d4aa",
            children=[
                # KPI row
                dbc.Row(id="kpi-row", className="mb-3"),

                # Company info
                html.Div(id="company-info", style={**CARD_STYLE, "display": "none"}),

                # Signal badge
                html.Div(id="signal-badge", className="mb-3"),

                # Candlestick chart
                dcc.Graph(id="candlestick-graph",
                          config={"displayModeBar": False},
                          style={"display": "none"}),

                # RSI + MACD row
                dbc.Row([
                    dbc.Col(dcc.Graph(id="rsi-graph", config={"displayModeBar": False}), width=6),
                    dbc.Col(dcc.Graph(id="macd-graph", config={"displayModeBar": False}), width=6),
                ], id="indicator-row", style={"display": "none"}, className="mb-3"),

                # Backtest + ML row
                dbc.Row([
                    dbc.Col([
                        html.Div(id="backtest-card", style=CARD_STYLE),
                        dcc.Graph(id="equity-graph", config={"displayModeBar": False}),
                    ], width=6),
                    dbc.Col([
                        html.Div(id="ml-card", style=CARD_STYLE),
                    ], width=6),
                ], id="bottom-row", style={"display": "none"}, className="mb-3"),

                # Comparison chart
                dcc.Graph(id="compare-graph", config={"displayModeBar": False},
                          style={"display": "none"}),
            ],
        ),
    ],
)


# ── Main analysis callback ─────────────────────────────────────────────────────
@callback(
    [
        Output("kpi-row", "children"),
        Output("company-info", "children"),
        Output("company-info", "style"),
        Output("signal-badge", "children"),
        Output("candlestick-graph", "figure"),
        Output("candlestick-graph", "style"),
        Output("rsi-graph", "figure"),
        Output("macd-graph", "figure"),
        Output("indicator-row", "style"),
        Output("backtest-card", "children"),
        Output("equity-graph", "figure"),
        Output("ml-card", "children"),
        Output("bottom-row", "style"),
    ],
    Input("analyse-btn", "n_clicks"),
    State("ticker-input", "value"),
    State("period-dropdown", "value"),
    prevent_initial_call=False,
)
def analyse(n_clicks, ticker, period):
    """Core callback: fetch → indicators → signals → backtest → ML → render."""
    ticker = (ticker or "AAPL").upper().strip()

    # 1. Fetch data & info
    info = fetcher.get_stock_info(ticker)
    df_raw = fetcher.get_historical_data(ticker, period=period)

    # 2. Indicators + signals
    df = TechnicalIndicators.add_all(df_raw)
    df = SignalGenerator.generate_signals(df)

    # 3. KPIs
    price = df["Close"].iloc[-1]
    change = df["Close"].pct_change().iloc[-1] * 100
    rsi_val = df["RSI"].iloc[-1] if "RSI" in df.columns else 0
    atr_val = df["ATR"].iloc[-1] if "ATR" in df.columns else 0
    vol = df["Volume"].iloc[-1]

    kpi_children = dbc.Row([
        dbc.Col(kpi_card("Price", f"${price:.2f}"), width=2),
        dbc.Col(kpi_card("Day Change", f"{change:+.2f}%",
                         "#00d4aa" if change >= 0 else "#ff4b6e"), width=2),
        dbc.Col(kpi_card("RSI (14)", f"{rsi_val:.1f}"), width=2),
        dbc.Col(kpi_card("ATR", f"${atr_val:.2f}"), width=2),
        dbc.Col(kpi_card("Volume", f"{vol:,.0f}"), width=2),
        dbc.Col(kpi_card("52W High", f"${info.get('52w_high', 0):.2f}"), width=2),
    ])

    # 4. Company info
    co_info_children = html.Div([
        html.H5(info.get("name", ticker), style={"color": "#00d4aa"}),
        html.P(f"Sector: {info.get('sector', 'N/A')}  |  Industry: {info.get('industry', 'N/A')}",
               style={"color": "#94a3b8", "fontSize": "13px"}),
        html.P(info.get("description", "")[:400] + "...",
               style={"color": "#cbd5e1", "fontSize": "13px", "lineHeight": "1.6"}),
    ])

    # 5. Signal badge
    latest_signal = df["Signal_Label"].iloc[-1]
    sig_color = {"BUY": "#00d4aa", "SELL": "#ff4b6e", "HOLD": "#ffd166"}.get(latest_signal, "#fff")
    signal_badge = dbc.Alert(
        f"🔔  Current Signal: {latest_signal}",
        style={"backgroundColor": sig_color + "22", "color": sig_color,
               "border": f"1px solid {sig_color}", "borderRadius": "8px",
               "fontWeight": "700", "fontSize": "16px"},
    )

    # 6. Charts
    candle_fig = candlestick_chart(df, ticker)
    rsi_fig = rsi_chart(df.dropna(subset=["RSI"]))
    macd_fig = macd_chart(df.dropna(subset=["MACD"]))

    # 7. Backtest
    bt = Backtester(initial_capital=10_000)
    bt_result = bt.run(df)
    bt_color = "#00d4aa" if bt_result.total_return >= 0 else "#ff4b6e"
    bt_card = html.Div([
        html.H5("📊 Backtest Results", style={"color": "#e0e0e0", "marginBottom": "12px"}),
        dbc.Row([
            dbc.Col(kpi_card("Total Return", f"{bt_result.total_return:.1f}%", bt_color)),
            dbc.Col(kpi_card("Sharpe", f"{bt_result.sharpe_ratio:.2f}")),
        ]),
        dbc.Row([
            dbc.Col(kpi_card("Win Rate", f"{bt_result.win_rate:.1f}%")),
            dbc.Col(kpi_card("Max Drawdown", f"{bt_result.max_drawdown:.1f}%", "#ff4b6e")),
        ]),
        html.P(f"Trades: {bt_result.total_trades}",
               style={"color": "#64748b", "marginTop": "8px", "fontSize": "13px"}),
    ])
    equity_fig = equity_curve_chart(bt_result.equity_curve, ticker)

    # 8. ML Prediction
    try:
        predictor = PricePredictor()
        train_info = predictor.train(df)
        direction, confidence = predictor.predict_next(df)
        dir_color = "#00d4aa" if direction == "UP" else "#ff4b6e"
        ml_card = html.Div([
            html.H5("🤖 ML Price Prediction", style={"color": "#e0e0e0", "marginBottom": "12px"}),
            html.Div([
                html.Span("Tomorrow: ", style={"color": "#94a3b8"}),
                html.Span(direction, style={"color": dir_color, "fontWeight": "700",
                                            "fontSize": "24px"}),
            ], style={"marginBottom": "8px"}),
            dbc.Progress(value=confidence * 100,
                         label=f"{confidence*100:.1f}% confidence",
                         color="success" if direction == "UP" else "danger",
                         style={"height": "24px", "marginBottom": "12px"}),
            kpi_card("Model Accuracy", f"{train_info['accuracy']*100:.1f}%"),
            html.P("Top features:", style={"color": "#64748b", "fontSize": "12px",
                                           "marginTop": "12px", "marginBottom": "4px"}),
            html.Ul([
                html.Li(f"{k}: {v:.3f}",
                        style={"color": "#94a3b8", "fontSize": "12px"})
                for k, v in list(train_info["feature_importances"].items())[:5]
            ]),
        ])
    except Exception as e:
        ml_card = html.Div([
            html.H5("🤖 ML Prediction", style={"color": "#e0e0e0"}),
            html.P(f"Could not train model: {e}", style={"color": "#ff4b6e"}),
        ])

    visible = {"display": "block"}
    visible_flex = {"display": "flex"}

    return (
        kpi_children,
        co_info_children,
        {**CARD_STYLE, "display": "block"},
        signal_badge,
        candle_fig, visible,
        rsi_fig, macd_fig, visible,
        bt_card, equity_fig, ml_card, visible,
    )


# ── Comparison callback ────────────────────────────────────────────────────────
@callback(
    Output("compare-graph", "figure"),
    Output("compare-graph", "style"),
    Input("compare-btn", "n_clicks"),
    State("ticker-input", "value"),
    State("compare-input", "value"),
    State("period-dropdown", "value"),
    prevent_initial_call=True,
)
def compare_stocks(n_clicks, base_ticker, compare_str, period):
    tickers = [base_ticker.upper().strip()]
    if compare_str:
        tickers += [t.strip().upper() for t in compare_str.split(",") if t.strip()]
    tickers = list(dict.fromkeys(tickers))[:6]  # dedupe, max 6

    data = fetcher.get_multiple_stocks(tickers, period=period)
    if not data:
        return go.Figure(), {"display": "none"}

    fig = comparison_chart(data)
    return fig, {"display": "block", "marginTop": "16px"}


if __name__ == "__main__":
    app.run(debug=True, port=8050)
