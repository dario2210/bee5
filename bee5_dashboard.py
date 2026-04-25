"""
Bee5 Meta Strategy Dashboard.
Runs on http://IP:8065.
"""

from __future__ import annotations

import argparse
import json
import threading
import time as _time
from pathlib import Path

import dash
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, dash_table, dcc, html
from plotly.subplots import make_subplots

from bee5_binance import update_csv_cache
from bee5_data import load_klines, prepare_indicators
from bee5_params import (
    BINANCE_INTERVAL,
    BINANCE_MARKET,
    BINANCE_START_DATE,
    BINANCE_SYMBOL,
    CSV_PATH,
    DEFAULT_PARAMS,
    INITIAL_CAPITAL,
    LIVE_DAYS,
    OPT_DAYS,
    save_params,
)
from bee5_stats import (
    breakdown_by_regime,
    breakdown_by_side,
    breakdown_by_strategy,
    compute_stats,
)
from bee5_strategy import Bee5Strategy
from bee5_wfo import walk_forward_optimization

C = {
    "bg": "#09111b",
    "surface": "rgba(11, 21, 36, 0.86)",
    "surf2": "rgba(18, 31, 52, 0.9)",
    "border": "rgba(131, 153, 179, 0.18)",
    "text": "#eef6ff",
    "muted": "#95a6bc",
    "green": "#22d3aa",
    "red": "#ff5d73",
    "blue": "#69b7ff",
    "amber": "#ffb454",
    "purple": "#8b5cf6",
    "coral": "#ff7a59",
}

_SERVER_TOKEN = str(int(_time.time()))
_lock = threading.Lock()
_state = {
    "running": False,
    "stop": False,
    "status": "Ready.",
    "progress": "",
    "result": None,
    "result_version": 0,
}
_APP_DIR = Path(__file__).resolve().parent


def gs() -> dict:
    with _lock:
        return dict(_state)


def ss(**kwargs) -> None:
    with _lock:
        if "result" in kwargs:
            _state["result_version"] += 1
        _state.update(kwargs)


def lbl(text):
    return html.Div(
        text,
        style={
            "fontSize": "11px",
            "color": C["muted"],
            "marginBottom": "4px",
            "fontWeight": "600",
            "letterSpacing": "0.05em",
            "textTransform": "uppercase",
        },
    )


def inp(id_, value, **kwargs):
    return dcc.Input(
        id=id_,
        value=value,
        debounce=True,
        style={
            "width": "100%",
            "background": C["surf2"],
            "border": f"1px solid {C['border']}",
            "borderRadius": "14px",
            "color": C["text"],
            "padding": "10px 12px",
            "fontSize": "13px",
            "boxSizing": "border-box",
        },
        **kwargs,
    )


def drp(id_, options, value):
    return dcc.Dropdown(
        id=id_,
        options=options,
        value=value,
        clearable=False,
        className="bee5-drp",
        style={"color": "#0b1220"},
    )


def field(label, ctrl):
    return html.Div([lbl(label), ctrl], style={"marginBottom": "10px"})


def btn(id_, label, color=C["blue"], text="#fff"):
    return html.Button(
        label,
        id=id_,
        n_clicks=0,
        style={
            "width": "100%",
            "background": color,
            "border": "none",
            "borderRadius": "16px",
            "color": text,
            "padding": "12px 14px",
            "fontSize": "13px",
            "fontWeight": "800",
            "cursor": "pointer",
            "marginBottom": "8px",
        },
    )


card_s = {
    "background": C["surface"],
    "border": f"1px solid {C['border']}",
    "borderRadius": "24px",
    "padding": "18px 20px",
    "marginBottom": "14px",
    "boxShadow": "0 20px 60px rgba(0, 0, 0, 0.28)",
    "backdropFilter": "blur(20px)",
}


def sec(text):
    return html.Div(
        text,
        style={
            "fontSize": "11px",
            "fontWeight": "700",
            "color": C["muted"],
            "textTransform": "uppercase",
            "letterSpacing": "0.06em",
            "marginBottom": "8px",
            "marginTop": "4px",
        },
    )


def _num(value, default, cast=float):
    if value in (None, ""):
        return default
    try:
        return cast(value)
    except (TypeError, ValueError):
        return default


def _params_from_controls(
    direction,
    initial_capital,
    risk_pct,
    fee_rate,
    slippage_bps,
    adx_trend,
    adx_range,
    bb_range,
    bb_compression,
    volume_spike,
    donchian_len,
    trend_rsi_min,
    trend_rsi_max,
) -> tuple[dict, float]:
    params = dict(DEFAULT_PARAMS)
    params.update(
        {
            "trade_direction": direction or DEFAULT_PARAMS["trade_direction"],
            "risk_pct": _num(risk_pct, DEFAULT_PARAMS["risk_pct"]),
            "fee_rate": _num(fee_rate, DEFAULT_PARAMS["fee_rate"]),
            "slippage_bps": _num(slippage_bps, DEFAULT_PARAMS["slippage_bps"]),
            "adx_trend_threshold": _num(adx_trend, DEFAULT_PARAMS["adx_trend_threshold"]),
            "adx_range_threshold": _num(adx_range, DEFAULT_PARAMS["adx_range_threshold"]),
            "bb_width_range_max": _num(bb_range, DEFAULT_PARAMS["bb_width_range_max"]),
            "bb_width_compression_max": _num(bb_compression, DEFAULT_PARAMS["bb_width_compression_max"]),
            "volume_spike_mult": _num(volume_spike, DEFAULT_PARAMS["volume_spike_mult"]),
            "donchian_len": _num(donchian_len, DEFAULT_PARAMS["donchian_len"], int),
            "trend_rsi_min": _num(trend_rsi_min, DEFAULT_PARAMS["trend_rsi_min"]),
            "trend_rsi_max": _num(trend_rsi_max, DEFAULT_PARAMS["trend_rsi_max"]),
        }
    )
    return params, _num(initial_capital, INITIAL_CAPITAL)


def _load_data(update: bool = False) -> pd.DataFrame:
    csv_path = str(_APP_DIR / CSV_PATH)
    if update or not Path(csv_path).exists():
        update_csv_cache(
            csv_path=csv_path,
            symbol=BINANCE_SYMBOL,
            interval=BINANCE_INTERVAL,
            start_date=BINANCE_START_DATE,
            market=BINANCE_MARKET,
            verbose=True,
        )
    df = load_klines(csv_path)
    return prepare_indicators(df)


def _run_update_data() -> None:
    try:
        ss(running=True, stop=False, status="Updating ETHUSDT 1H cache...", progress="")
        df = _load_data(update=True)
        ss(
            running=False,
            status=f"Data updated: {len(df):,} candles.",
            progress=f"{df['time'].iloc[0]} -> {df['time'].iloc[-1]}",
            result={"mode": "data", "df": df},
        )
    except Exception as exc:
        ss(running=False, status=f"Data update failed: {exc!r}", progress="")


def _run_backtest(params: dict, initial_capital: float, update_data: bool = False) -> None:
    try:
        ss(running=True, stop=False, status="Running manual backtest...", progress="")
        df = _load_data(update=update_data)
        trades, equity, final_cap = Bee5Strategy(params).run(df, initial_capital)
        stats = compute_stats(trades, equity, initial_capital, print_output=False)
        ss(
            running=False,
            status=f"Backtest complete: {len(trades)} trades, final capital {final_cap:,.2f} USD.",
            progress="Manual parameters applied.",
            result={
                "mode": "backtest",
                "df": df,
                "trades": trades,
                "equity": equity,
                "stats": stats,
                "params": params,
                "windows": pd.DataFrame(),
            },
        )
    except Exception as exc:
        ss(running=False, status=f"Backtest failed: {exc!r}", progress="")


def _run_wfo(params: dict, initial_capital: float, update_data: bool = False) -> None:
    try:
        ss(running=True, stop=False, status="Running WFO...", progress="")
        df = _load_data(update=update_data)

        def on_combo(window_id, total_windows, combo_idx, combo_total):
            ss(
                status=f"WFO window {window_id + 1}/{max(total_windows, 1)}",
                progress=f"Combo {combo_idx}/{combo_total}",
            )

        def on_window(row):
            ss(
                status=f"WFO window {row['window_id']} complete.",
                progress=f"Live return {row['live_return_pct']:.2f}% | trades {row['n_trades_live']}",
            )

        trades, equity, windows, final_cap, stopped, best_params = walk_forward_optimization(
            df,
            score_mode="balanced",
            verbose=True,
            on_combo_progress=on_combo,
            on_window_done=on_window,
            should_stop=lambda: gs().get("stop", False),
            opt_days=OPT_DAYS,
            live_days=LIVE_DAYS,
            initial_capital=initial_capital,
            base_params=params,
        )
        stats = compute_stats(trades, equity, initial_capital, print_output=False)
        if best_params:
            save_params(best_params, str(_APP_DIR / "bee5_wfo_best_params.json"))
        status = "WFO stopped." if stopped else f"WFO complete: {len(windows)} windows, final capital {final_cap:,.2f} USD."
        ss(
            running=False,
            stop=False,
            status=status,
            progress="Latest best params saved." if best_params else "",
            result={
                "mode": "wfo",
                "df": df,
                "trades": trades,
                "equity": equity,
                "stats": stats,
                "params": best_params or params,
                "windows": windows,
            },
        )
    except Exception as exc:
        ss(running=False, stop=False, status=f"WFO failed: {exc!r}", progress="")


def _empty_fig(message: str = "Run data update, backtest or WFO."):
    fig = go.Figure()
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=680,
        annotations=[
            {
                "text": message,
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"color": C["muted"], "size": 16},
            }
        ],
    )
    return fig


def _build_figure(result: dict | None):
    if not result:
        return _empty_fig()
    df = result.get("df")
    if df is None or df.empty:
        return _empty_fig("No data loaded.")
    trades = result.get("trades", pd.DataFrame())
    equity = result.get("equity", pd.DataFrame())
    plot_df = df.tail(900).copy()

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        row_heights=[0.58, 0.24, 0.18],
        specs=[[{}], [{}], [{"secondary_y": True}]],
    )
    fig.add_trace(
        go.Candlestick(
            x=plot_df["time"],
            open=plot_df["open"],
            high=plot_df["high"],
            low=plot_df["low"],
            close=plot_df["close"],
            name="ETHUSDT",
            increasing_line_color=C["green"],
            decreasing_line_color=C["red"],
        ),
        row=1,
        col=1,
    )
    for col, color, name in [
        ("ema50", C["blue"], "EMA50"),
        ("ema200", C["purple"], "EMA200"),
        ("bb_upper", "rgba(255,180,84,0.5)", "BB upper"),
        ("bb_lower", "rgba(255,180,84,0.5)", "BB lower"),
    ]:
        if col in plot_df.columns:
            fig.add_trace(go.Scatter(x=plot_df["time"], y=plot_df[col], mode="lines", name=name, line={"color": color, "width": 1}), row=1, col=1)

    if trades is not None and not trades.empty:
        t = trades.copy()
        t["entry_time"] = pd.to_datetime(t["entry_time"], utc=True, errors="coerce")
        t["exit_time"] = pd.to_datetime(t["exit_time"], utc=True, errors="coerce")
        t = t[t["entry_time"] >= plot_df["time"].min()]
        longs = t[t["side"] == "long"]
        shorts = t[t["side"] == "short"]
        fig.add_trace(
            go.Scatter(
                x=longs["entry_time"],
                y=longs["entry_price"],
                mode="markers",
                name="Long entry",
                marker={"symbol": "triangle-up", "color": C["green"], "size": 11},
                text=longs["strategy"],
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=shorts["entry_time"],
                y=shorts["entry_price"],
                mode="markers",
                name="Short entry",
                marker={"symbol": "triangle-down", "color": C["red"], "size": 11},
                text=shorts["strategy"],
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=t["exit_time"],
                y=t["exit_price"],
                mode="markers",
                name="Exit",
                marker={"symbol": "x", "color": C["amber"], "size": 9},
                text=t["reason"],
            ),
            row=1,
            col=1,
        )

    if equity is not None and not equity.empty:
        eq = equity.copy()
        fig.add_trace(go.Scatter(x=eq["time"], y=eq["equity"], mode="lines", name="Equity", line={"color": C["green"], "width": 2}), row=2, col=1)

    fig.add_trace(go.Scatter(x=plot_df["time"], y=plot_df["rsi"], mode="lines", name="RSI", line={"color": C["amber"], "width": 1.5}), row=3, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=plot_df["time"], y=plot_df["adx"], mode="lines", name="ADX", line={"color": C["blue"], "width": 1.5}), row=3, col=1, secondary_y=True)
    fig.add_hline(y=70, line_dash="dot", line_color="rgba(255,93,115,0.55)", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="rgba(34,211,170,0.55)", row=3, col=1)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=680,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        legend={"orientation": "h", "y": 1.02, "x": 0},
        font={"color": C["text"]},
        xaxis_rangeslider_visible=False,
    )
    fig.update_xaxes(gridcolor="rgba(131,153,179,0.08)")
    fig.update_yaxes(gridcolor="rgba(131,153,179,0.08)")
    return fig


def _fmt_stat(value, suffix="", decimals=2):
    if value is None:
        return "n/d"
    try:
        if np.isnan(value):
            return "n/d"
        return f"{float(value):,.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def _kpi(title, value, color=C["text"]):
    return html.Div(
        [html.Div(title, style={"fontSize": "11px", "color": C["muted"], "marginBottom": "4px"}), html.Div(value, style={"fontSize": "20px", "fontWeight": "800", "color": color})],
        style={
            "background": C["surf2"],
            "border": f"1px solid {C['border']}",
            "borderRadius": "18px",
            "padding": "13px 14px",
        },
    )


def _kpis(result: dict | None):
    stats = (result or {}).get("stats") or {}
    if not stats:
        return html.Div("No results yet.", style={"color": C["muted"]})
    ret = stats.get("net_return_pct")
    dd = stats.get("max_drawdown_pct")
    return html.Div(
        [
            _kpi("Net return", _fmt_stat(ret, "%"), C["green"] if (ret or 0) >= 0 else C["red"]),
            _kpi("Max DD", _fmt_stat(dd, "%"), C["red"] if (dd or 0) < 0 else C["muted"]),
            _kpi("Profit factor", _fmt_stat(stats.get("profit_factor")), C["amber"]),
            _kpi("Trades", _fmt_stat(stats.get("n_trades"), decimals=0), C["blue"]),
            _kpi("Sharpe", _fmt_stat(stats.get("sharpe_ratio")), C["text"]),
            _kpi("Stability", _fmt_stat(stats.get("stability_score")), C["purple"]),
            _kpi("Avg R", _fmt_stat(stats.get("avg_r_multiple")), C["green"]),
            _kpi("Fees", _fmt_stat(stats.get("fee_total_usd"), " USD"), C["muted"]),
        ],
        style={"display": "grid", "gridTemplateColumns": "repeat(4, minmax(0, 1fr))", "gap": "10px"},
    )


def _table_payload(df: pd.DataFrame, max_rows: int = 80):
    if df is None or df.empty:
        return [], []
    out = df.copy().tail(max_rows)
    for col in out.columns:
        if "time" in col or col.endswith("_start") or col.endswith("_end"):
            out[col] = pd.to_datetime(out[col], utc=True, errors="coerce").dt.strftime("%Y-%m-%d %H:%M")
        elif pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda x: None if pd.isna(x) else round(float(x), 4))
    columns = [{"name": str(c), "id": str(c)} for c in out.columns]
    return out.to_dict("records"), columns


def _breakdown_payload(result: dict | None):
    trades = (result or {}).get("trades")
    if trades is None or trades.empty:
        return [], []
    parts = []
    for label, fn in [("side", breakdown_by_side), ("strategy", breakdown_by_strategy), ("regime", breakdown_by_regime)]:
        df = fn(trades)
        if not df.empty:
            df.insert(0, "breakdown", label)
            parts.append(df)
    combo = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return _table_payload(combo, 40)


app = dash.Dash(__name__, title="bee5")
server = app.server

app.layout = html.Div(
    [
        dcc.Interval(id="poll", interval=1400, n_intervals=0),
        dcc.Store(id="server-token", data=_SERVER_TOKEN),
        html.Div(
            [
                html.Div(
                    [
                        html.Div("bee5", style={"fontSize": "28px", "fontWeight": "900", "letterSpacing": "0"}),
                        html.Div("ETH/USDT 1H Meta Strategy", style={"color": C["muted"], "fontSize": "13px", "marginBottom": "18px"}),
                        html.Div(
                            [
                                sec("Execution"),
                                field("Direction", drp("direction", [{"label": "Both", "value": "both"}, {"label": "Long", "value": "long"}, {"label": "Short", "value": "short"}], DEFAULT_PARAMS["trade_direction"])),
                                field("Initial capital", inp("initial-capital", INITIAL_CAPITAL, type="number")),
                                field("Risk per trade", inp("risk-pct", DEFAULT_PARAMS["risk_pct"], type="number")),
                                field("Fee rate", inp("fee-rate", DEFAULT_PARAMS["fee_rate"], type="number")),
                                field("Slippage bps", inp("slippage-bps", DEFAULT_PARAMS["slippage_bps"], type="number")),
                            ],
                            style=card_s,
                        ),
                        html.Div(
                            [
                                sec("Regime filters"),
                                field("ADX trend >", inp("adx-trend", DEFAULT_PARAMS["adx_trend_threshold"], type="number")),
                                field("ADX range <", inp("adx-range", DEFAULT_PARAMS["adx_range_threshold"], type="number")),
                                field("BB range max", inp("bb-range", DEFAULT_PARAMS["bb_width_range_max"], type="number")),
                                field("BB compression max", inp("bb-compression", DEFAULT_PARAMS["bb_width_compression_max"], type="number")),
                                field("Volume spike x", inp("volume-spike", DEFAULT_PARAMS["volume_spike_mult"], type="number")),
                                field("Donchian len", inp("donchian-len", DEFAULT_PARAMS["donchian_len"], type="number")),
                                field("Trend RSI min", inp("trend-rsi-min", DEFAULT_PARAMS["trend_rsi_min"], type="number")),
                                field("Trend RSI max", inp("trend-rsi-max", DEFAULT_PARAMS["trend_rsi_max"], type="number")),
                            ],
                            style=card_s,
                        ),
                        html.Div(
                            [
                                btn("update-data", "Update data", C["purple"]),
                                btn("run-backtest", "Manual backtest", C["blue"]),
                                btn("run-wfo", "Run WFO", C["green"], "#06140f"),
                                btn("stop-job", "Stop", C["red"]),
                            ],
                            style=card_s,
                        ),
                    ],
                    style={"width": "330px", "minWidth": "330px"},
                ),
                html.Div(
                    [
                        html.Div(
                            [
                                html.Div(id="status", style={"fontWeight": "800", "fontSize": "16px"}),
                                html.Div(id="progress", style={"color": C["muted"], "fontSize": "13px", "marginTop": "3px"}),
                            ],
                            style=card_s,
                        ),
                        html.Div(id="kpis", style=card_s),
                        html.Div([dcc.Graph(id="main-chart", figure=_empty_fig(), config={"displayModeBar": True})], style=card_s),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        sec("Trades"),
                                        dash_table.DataTable(
                                            id="trades-table",
                                            data=[],
                                            columns=[],
                                            page_size=12,
                                            sort_action="native",
                                            style_table={"overflowX": "auto"},
                                            style_cell={"backgroundColor": C["surf2"], "color": C["text"], "border": f"1px solid {C['border']}", "fontSize": "12px", "padding": "8px", "maxWidth": "160px", "overflow": "hidden", "textOverflow": "ellipsis"},
                                            style_header={"backgroundColor": "#101b2d", "fontWeight": "800"},
                                        ),
                                    ],
                                    style=card_s,
                                ),
                                html.Div(
                                    [
                                        sec("WFO windows"),
                                        dash_table.DataTable(
                                            id="windows-table",
                                            data=[],
                                            columns=[],
                                            page_size=8,
                                            sort_action="native",
                                            style_table={"overflowX": "auto"},
                                            style_cell={"backgroundColor": C["surf2"], "color": C["text"], "border": f"1px solid {C['border']}", "fontSize": "12px", "padding": "8px"},
                                            style_header={"backgroundColor": "#101b2d", "fontWeight": "800"},
                                        ),
                                    ],
                                    style=card_s,
                                ),
                                html.Div(
                                    [
                                        sec("Breakdown"),
                                        dash_table.DataTable(
                                            id="breakdown-table",
                                            data=[],
                                            columns=[],
                                            page_size=10,
                                            sort_action="native",
                                            style_table={"overflowX": "auto"},
                                            style_cell={"backgroundColor": C["surf2"], "color": C["text"], "border": f"1px solid {C['border']}", "fontSize": "12px", "padding": "8px"},
                                            style_header={"backgroundColor": "#101b2d", "fontWeight": "800"},
                                        ),
                                    ],
                                    style=card_s,
                                ),
                                html.Pre(id="params-preview", style={**card_s, "whiteSpace": "pre-wrap", "color": C["muted"], "fontSize": "12px"}),
                            ]
                        ),
                    ],
                    style={"flex": "1", "minWidth": "0"},
                ),
            ],
            style={"display": "flex", "gap": "18px", "alignItems": "flex-start"},
        ),
    ],
    style={
        "minHeight": "100vh",
        "background": C["bg"],
        "color": C["text"],
        "fontFamily": "Inter, Segoe UI, Arial, sans-serif",
        "padding": "22px",
        "boxSizing": "border-box",
    },
)


@app.callback(
    Output("status", "children", allow_duplicate=True),
    Input("update-data", "n_clicks"),
    Input("run-backtest", "n_clicks"),
    Input("run-wfo", "n_clicks"),
    Input("stop-job", "n_clicks"),
    State("direction", "value"),
    State("initial-capital", "value"),
    State("risk-pct", "value"),
    State("fee-rate", "value"),
    State("slippage-bps", "value"),
    State("adx-trend", "value"),
    State("adx-range", "value"),
    State("bb-range", "value"),
    State("bb-compression", "value"),
    State("volume-spike", "value"),
    State("donchian-len", "value"),
    State("trend-rsi-min", "value"),
    State("trend-rsi-max", "value"),
    prevent_initial_call=True,
)
def start_job(
    update_clicks,
    backtest_clicks,
    wfo_clicks,
    stop_clicks,
    direction,
    initial_capital,
    risk_pct,
    fee_rate,
    slippage_bps,
    adx_trend,
    adx_range,
    bb_range,
    bb_compression,
    volume_spike,
    donchian_len,
    trend_rsi_min,
    trend_rsi_max,
):
    del update_clicks, backtest_clicks, wfo_clicks, stop_clicks
    trigger = dash.ctx.triggered_id
    state = gs()
    if trigger == "stop-job":
        ss(stop=True, status="Stop requested.", progress="Waiting for current window/combo to finish.")
        return "Stop requested."
    if state.get("running"):
        return "A job is already running."

    params, init_cap = _params_from_controls(
        direction,
        initial_capital,
        risk_pct,
        fee_rate,
        slippage_bps,
        adx_trend,
        adx_range,
        bb_range,
        bb_compression,
        volume_spike,
        donchian_len,
        trend_rsi_min,
        trend_rsi_max,
    )
    target = None
    if trigger == "update-data":
        target = _run_update_data
        args = ()
    elif trigger == "run-backtest":
        target = _run_backtest
        args = (params, init_cap, False)
    elif trigger == "run-wfo":
        target = _run_wfo
        args = (params, init_cap, False)
    else:
        return state.get("status", "Ready.")
    threading.Thread(target=target, args=args, daemon=True).start()
    return "Started."


@app.callback(
    Output("status", "children"),
    Output("progress", "children"),
    Output("kpis", "children"),
    Output("main-chart", "figure"),
    Output("trades-table", "data"),
    Output("trades-table", "columns"),
    Output("windows-table", "data"),
    Output("windows-table", "columns"),
    Output("breakdown-table", "data"),
    Output("breakdown-table", "columns"),
    Output("params-preview", "children"),
    Input("poll", "n_intervals"),
)
def refresh(_):
    state = gs()
    result = state.get("result")
    trades_data, trades_cols = _table_payload((result or {}).get("trades", pd.DataFrame()), 120)
    windows_data, windows_cols = _table_payload((result or {}).get("windows", pd.DataFrame()), 80)
    breakdown_data, breakdown_cols = _breakdown_payload(result)
    params = (result or {}).get("params") or {}
    params_preview = json.dumps(params, indent=2) if params else "No active params yet."
    return (
        state.get("status", ""),
        state.get("progress", ""),
        _kpis(result),
        _build_figure(result),
        trades_data,
        trades_cols,
        windows_data,
        windows_cols,
        breakdown_data,
        breakdown_cols,
        params_preview,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8065, type=int)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
