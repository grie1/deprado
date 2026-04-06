# Lightweight Charts Migration — Deprado18 Dashboard

**Date:** 2026-04-06
**Scope:** Replace all time-series charts in `web/app_deprado18.py` (port 8510) with TradingView Lightweight Charts v5. Keep Plotly for statistical charts only.

## Problem

Current Plotly `go.Scatter` charts have three issues:
1. Close price looks flat when the full date range is displayed — y-axis doesn't auto-range on zoom
2. Zooming the x-axis doesn't rescale the y-axis (Plotly subplots limitation in Streamlit)
3. Y-axis is not draggable — no way to manually rescale

ChartExchange uses TradingView Lightweight Charts, which handles all of this natively.

## Approach

Custom `st.components.v1.html` wrapper (Approach B). Full access to Lightweight Charts JS API without dependency on community Streamlit components.

## New Module: `web/lw_charts.py`

### Base Layer

- `_build_html(js_body, height)` — wraps JS in HTML document, loads Lightweight Charts v5 from `unpkg.com/lightweight-charts@5`, sets dark theme, returns HTML string
- `_render(html, height)` — calls `st.components.v1.html(html, height=height)`

### Chart Functions

**`lw_candlestick(ohlc_df, overlays=None, markers=None, height=500)`**
- Single-pane OHLC candlestick chart
- `overlays`: list of `{df, column, color, label}` for line series on secondary y-axis (e.g., prediction overlay)
- `markers`: list of `{time, position, color, shape, text}` for entry/exit points

**`lw_line(series_list, height=400)`**
- Single-pane with one or more line series
- Each series: `{df, column, color, label}`
- Supports area fill (for sigma bands)

**`lw_stacked(panels, sync_crosshair=True, height=600)`**
- Multiple vertically stacked panes
- Each panel is a candlestick or line config
- Crosshairs sync across panes via manual event forwarding

### Styling Constants

| Element | Value |
|---------|-------|
| Background | `#0e1117` |
| Grid | `#1a1a2e` |
| Bullish / Prediction | `#00ff88` |
| Price / Info | `#00bbff` |
| Bearish / Exit | `#ff4444` |
| Threshold | `#ffcc00` |

## Data: OHLC from Fetcher

New cached loader in `app_deprado18.py`:

```python
@st.cache_data(ttl=300)
def load_ohlc():
    db = FETCHER_DATA / "stock_ticker_data.db"
    conn = sqlite3.connect(db)
    df = pd.read_sql_query(
        "SELECT date, open, high, low, close, volume FROM historical WHERE ticker='GME' ORDER BY date",
        conn, parse_dates=['date'])
    conn.close()
    return df
```

Joins with `load_signal()` by date for charts that need both OHLC and prediction data.

## Chart-by-Chart Conversion

### Converted to Lightweight Charts

| Chart | Current | New | Notes |
|-------|---------|-----|-------|
| Signal History — Price | `go.Scatter` (close line) | `lw_candlestick` (OHLC) | Top pane of stacked layout |
| Signal History — Prediction | `go.Scatter` (prediction line) | `lw_line` (prediction) | Bottom pane, synced crosshair |
| Signal History — Toggle | N/A | `st.checkbox` | Overlays prediction on price pane secondary y-axis, hides bottom pane |
| Rolling 20d Stats | `make_subplots` (MA + sigma + price) | `lw_line` with area fill | Prediction MA + band, price on secondary y |
| Paper Trading Price | `go.Scatter` + markers | `lw_candlestick` with markers | Green triangle-up (entry), red triangle-down (exit) |
| Cumulative PnL | `go.Scatter` (line) | `lw_line` | Zero baseline |
| Signal Comparison (v2/pruning) | `go.Scatter` multi-line | `lw_line` multi-series | Comparing signal versions |
| Backtest Price Charts | `go.Scatter` + markers | `lw_candlestick` with markers | Same pattern as paper trading |

### Kept as Plotly

| Chart | Reason |
|-------|--------|
| Prediction Distribution | Histogram — not a time-series |
| Per-Trade PnL | Bar chart |
| Holding Period Distribution | Histogram |
| Sharpe Distribution | Histogram |

## Toggle Overlay Behavior

Default: stacked layout — candlestick price on top, prediction line below, synced crosshairs.

When `st.checkbox("Overlay prediction on price")` is checked:
- Calls `lw_candlestick(ohlc, overlays=[{df: signal, column: 'prediction', color: '#00ff88', label: 'Prediction'}])`
- Prediction renders as a line on the candlestick chart's secondary y-axis
- Bottom prediction pane is hidden

When unchecked: reverts to `lw_stacked([candlestick_panel, prediction_panel])`.

## Entry/Exit Threshold Lines

The prediction pane includes dashed horizontal lines:
- Entry (CC) at 0.05 — color `#ffcc00`
- Exit / Entry (CSP) at 0.03 — color `#ff4444`

Rendered via Lightweight Charts' `createPriceLine()` API on the prediction series.

## What This Fixes

- **Flat close price**: Candlesticks with auto-ranging y-axis on zoom show proper price action
- **Zoom doesn't rescale**: Lightweight Charts natively auto-ranges y when x-range changes
- **No y-axis drag**: Y-axis is draggable out of the box
- **Financial chart feel**: Candlesticks, crosshairs, and smooth interaction match ChartExchange quality
