"""Lightweight Charts v5 wrappers for Streamlit.

Renders TradingView Lightweight Charts via st.components.v1.html().
Each function serializes DataFrames to JSON and builds self-contained HTML.
"""
from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit.components.v1 as components

# ---------------------------------------------------------------------------
# Styling constants (match app_deprado18.py dark theme)
# ---------------------------------------------------------------------------
BACKGROUND = "#0e1117"
GRID_COLOR = "#1a1a2e"
TEXT_COLOR = "#b0b0b0"
BULL_COLOR = "#00ff88"
BEAR_COLOR = "#ff4444"
PRICE_COLOR = "#00bbff"
THRESHOLD_COLOR = "#ffcc00"

CDN_URL = "https://unpkg.com/lightweight-charts@5/dist/lightweight-charts.standalone.production.js"


def _df_to_ohlc_json(df: pd.DataFrame) -> str:
    """Convert DataFrame with date/open/high/low/close columns to LW Charts JSON."""
    records = []
    for _, row in df.iterrows():
        d = row["date"]
        time_str = d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)[:10]
        records.append({
            "time": time_str,
            "open": round(float(row["open"]), 4),
            "high": round(float(row["high"]), 4),
            "low": round(float(row["low"]), 4),
            "close": round(float(row["close"]), 4),
        })
    return json.dumps(records)


def _df_to_line_json(df: pd.DataFrame, date_col: str, value_col: str) -> str:
    """Convert DataFrame to line series JSON [{time, value}, ...]."""
    records = []
    for _, row in df.iterrows():
        d = row[date_col]
        time_str = d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)[:10]
        val = row[value_col]
        if pd.notna(val):
            records.append({"time": time_str, "value": round(float(val), 6)})
    return json.dumps(records)


def _markers_json(markers: list[dict]) -> str:
    """Convert marker dicts to LW Charts markers JSON.

    Each marker: {time: str/datetime, position: 'aboveBar'|'belowBar',
                  color: str, shape: 'arrowUp'|'arrowDown'|'circle', text: str}
    """
    records = []
    for m in markers:
        d = m["time"]
        time_str = d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)[:10]
        records.append({
            "time": time_str,
            "position": m.get("position", "belowBar"),
            "color": m.get("color", BULL_COLOR),
            "shape": m.get("shape", "arrowUp"),
            "text": m.get("text", ""),
            "size": m.get("size", 2),
        })
    # LW Charts requires markers sorted by time
    records.sort(key=lambda x: x["time"])
    return json.dumps(records)


def _build_html(js_body: str, height: int) -> str:
    """Wrap JS code in a complete HTML document that loads Lightweight Charts."""
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<script src="{CDN_URL}"></script>
<style>
  body {{ margin: 0; padding: 0; background: {BACKGROUND}; overflow: hidden; }}
  .chart-container {{ width: 100%; height: {height}px; }}
</style>
</head>
<body>
<div id="chart-container" class="chart-container"></div>
<script>
{js_body}
</script>
</body>
</html>"""


def _render(html: str, height: int) -> None:
    """Render HTML via Streamlit component."""
    components.html(html, height=height + 10)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def lw_candlestick(
    ohlc_df: pd.DataFrame,
    overlays: list[dict] | None = None,
    markers: list[dict] | None = None,
    price_lines: list[dict] | None = None,
    height: int = 500,
) -> None:
    """Render a candlestick chart with optional line overlays and markers.

    Parameters
    ----------
    ohlc_df : DataFrame with columns: date, open, high, low, close
    overlays : list of {df, date_col, value_col, color, label} for line series
               on a secondary (left) price scale
    markers : list of {time, position, color, shape, text} for trade markers
    price_lines : list of {price, color, label, dash} for horizontal reference lines
    height : chart height in pixels
    """
    ohlc_json = _df_to_ohlc_json(ohlc_df)

    # Build overlay JS
    overlay_js = ""
    if overlays:
        for i, ov in enumerate(overlays):
            line_json = _df_to_line_json(ov["df"], ov.get("date_col", "date"), ov["value_col"])
            color = ov.get("color", BULL_COLOR)
            label = ov.get("label", f"overlay_{i}")
            overlay_js += f"""
    const overlaySeries{i} = chart.addSeries(LightweightCharts.LineSeries, {{
        color: '{color}',
        lineWidth: 2,
        priceScaleId: 'left',
        title: '{label}',
    }});
    overlaySeries{i}.setData({line_json});
"""

    # Build markers JS
    marker_js = ""
    if markers:
        m_json = _markers_json(markers)
        marker_js = f"""
    const seriesMarkers = LightweightCharts.createSeriesMarkers(candleSeries, {m_json});
"""

    # Build price lines JS
    price_line_js = ""
    if price_lines:
        for i, pl in enumerate(price_lines):
            style = "LightweightCharts.LineStyle.Dashed" if pl.get("dash", True) else "LightweightCharts.LineStyle.Solid"
            price_line_js += f"""
    candleSeries.createPriceLine({{
        price: {pl['price']},
        color: '{pl.get("color", THRESHOLD_COLOR)}',
        lineWidth: 1,
        lineStyle: {style},
        axisLabelVisible: true,
        title: '{pl.get("label", "")}',
    }});
"""

    # Enable left price scale if overlays present
    left_scale_js = ""
    if overlays:
        left_scale_js = """
    chart.priceScale('left').applyOptions({
        visible: true,
        borderColor: '#2a2a4e',
    });
"""

    js = f"""
(function() {{
    const container = document.getElementById('chart-container');
    const chart = LightweightCharts.createChart(container, {{
        width: container.clientWidth,
        height: {height},
        layout: {{
            background: {{ type: 'solid', color: '{BACKGROUND}' }},
            textColor: '{TEXT_COLOR}',
        }},
        grid: {{
            vertLines: {{ color: '{GRID_COLOR}' }},
            horzLines: {{ color: '{GRID_COLOR}' }},
        }},
        crosshair: {{
            mode: LightweightCharts.CrosshairMode.Normal,
        }},
        rightPriceScale: {{ borderColor: '#2a2a4e' }},
        timeScale: {{ borderColor: '#2a2a4e' }},
    }});

    const candleSeries = chart.addSeries(LightweightCharts.CandlestickSeries, {{
        upColor: '{BULL_COLOR}',
        downColor: '{BEAR_COLOR}',
        borderVisible: false,
        wickUpColor: '{BULL_COLOR}',
        wickDownColor: '{BEAR_COLOR}',
    }});
    candleSeries.setData({ohlc_json});
    {overlay_js}
    {marker_js}
    {price_line_js}
    {left_scale_js}

    chart.timeScale().fitContent();

    // Resize on window resize
    new ResizeObserver(entries => {{
        const {{ width }} = entries[0].contentRect;
        chart.applyOptions({{ width }});
    }}).observe(container);
}})();
"""
    _render(_build_html(js, height), height)


def lw_line(
    series_list: list[dict],
    height: int = 400,
) -> None:
    """Render a line chart with one or more series.

    Parameters
    ----------
    series_list : list of dicts, each with:
        - df: DataFrame
        - date_col: str (default 'date')
        - value_col: str
        - color: str
        - label: str
        - area: bool (optional, renders as area with fill if True)
        - price_scale: 'right' | 'left' (default 'right')
        - price_lines: list of {price, color, label, dash} (optional)
    height : chart height in pixels
    """
    series_js_parts = []
    has_left_scale = False

    for i, s in enumerate(series_list):
        data_json = _df_to_line_json(s["df"], s.get("date_col", "date"), s["value_col"])
        color = s.get("color", PRICE_COLOR)
        label = s.get("label", s["value_col"])
        scale = s.get("price_scale", "right")
        if scale == "left":
            has_left_scale = True

        if s.get("area", False):
            series_js_parts.append(f"""
    const series{i} = chart.addSeries(LightweightCharts.AreaSeries, {{
        lineColor: '{color}',
        topColor: '{color}33',
        bottomColor: '{color}05',
        lineWidth: 2,
        priceScaleId: '{scale}',
        title: '{label}',
    }});
    series{i}.setData({data_json});
""")
        else:
            series_js_parts.append(f"""
    const series{i} = chart.addSeries(LightweightCharts.LineSeries, {{
        color: '{color}',
        lineWidth: 2,
        priceScaleId: '{scale}',
        title: '{label}',
    }});
    series{i}.setData({data_json});
""")

        # Price lines for this series
        for pl in s.get("price_lines", []):
            style = "LightweightCharts.LineStyle.Dashed" if pl.get("dash", True) else "LightweightCharts.LineStyle.Solid"
            series_js_parts.append(f"""
    series{i}.createPriceLine({{
        price: {pl['price']},
        color: '{pl.get("color", THRESHOLD_COLOR)}',
        lineWidth: 1,
        lineStyle: {style},
        axisLabelVisible: true,
        title: '{pl.get("label", "")}',
    }});
""")

    left_scale_js = ""
    if has_left_scale:
        left_scale_js = """
    chart.priceScale('left').applyOptions({
        visible: true,
        borderColor: '#2a2a4e',
    });
"""

    js = f"""
(function() {{
    const container = document.getElementById('chart-container');
    const chart = LightweightCharts.createChart(container, {{
        width: container.clientWidth,
        height: {height},
        layout: {{
            background: {{ type: 'solid', color: '{BACKGROUND}' }},
            textColor: '{TEXT_COLOR}',
        }},
        grid: {{
            vertLines: {{ color: '{GRID_COLOR}' }},
            horzLines: {{ color: '{GRID_COLOR}' }},
        }},
        crosshair: {{
            mode: LightweightCharts.CrosshairMode.Normal,
        }},
        rightPriceScale: {{ borderColor: '#2a2a4e' }},
        timeScale: {{ borderColor: '#2a2a4e' }},
    }});
    {"".join(series_js_parts)}
    {left_scale_js}

    chart.timeScale().fitContent();

    new ResizeObserver(entries => {{
        const {{ width }} = entries[0].contentRect;
        chart.applyOptions({{ width }});
    }}).observe(container);
}})();
"""
    _render(_build_html(js, height), height)
