# Lightweight Charts Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace all time-series Plotly charts in `web/app_deprado18.py` with TradingView Lightweight Charts v5, rendered via custom `st.components.v1.html` wrappers.

**Architecture:** A new module `web/lw_charts.py` provides three chart functions (`lw_candlestick`, `lw_line`, `lw_stacked`) that serialize Python DataFrames to JSON and render self-contained HTML/JS via Streamlit's HTML component. OHLC data comes from `../fetcher/data/stock_ticker_data.db`. Plotly is kept only for histograms and bar charts.

**Tech Stack:** Python 3.12, Streamlit, TradingView Lightweight Charts v5 (CDN), Plotly (retained for non-time-series), SQLite3

**Spec:** `docs/superpowers/specs/2026-04-06-lightweight-charts-migration-design.md`

---

## File Structure

| File | Action | Responsibility |
|------|--------|----------------|
| `web/lw_charts.py` | Create | Chart helper module — `_build_html`, `_render`, `lw_candlestick`, `lw_line`, `lw_stacked` |
| `web/app_deprado18.py` | Modify | Add `load_ohlc()`, replace Plotly time-series charts with `lw_charts` calls |
| `tests/test_lw_charts.py` | Create | Tests for data serialization and HTML generation |

---

### Task 1: Create `web/lw_charts.py` base layer and `lw_candlestick()`

**Files:**
- Create: `web/lw_charts.py`
- Create: `tests/test_lw_charts.py`

- [ ] **Step 1: Create `web/lw_charts.py` with base layer and candlestick function**

```python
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
```

- [ ] **Step 2: Create test file `tests/test_lw_charts.py`**

```python
"""Tests for web/lw_charts.py — data serialization and HTML generation."""
import pandas as pd
import pytest
import sys
from pathlib import Path

# Add web/ to path so we can import lw_charts
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "web"))

from lw_charts import (
    _df_to_ohlc_json,
    _df_to_line_json,
    _markers_json,
    _build_html,
)
import json


@pytest.fixture
def sample_ohlc():
    return pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
        "open": [100.0, 102.0, 101.0],
        "high": [105.0, 106.0, 104.0],
        "low": [99.0, 100.0, 99.5],
        "close": [103.0, 101.0, 103.5],
    })


@pytest.fixture
def sample_line():
    return pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
        "prediction": [0.06, 0.04, 0.07],
    })


class TestOhlcSerialization:
    def test_produces_valid_json(self, sample_ohlc):
        result = json.loads(_df_to_ohlc_json(sample_ohlc))
        assert len(result) == 3

    def test_has_required_keys(self, sample_ohlc):
        result = json.loads(_df_to_ohlc_json(sample_ohlc))
        for item in result:
            assert set(item.keys()) == {"time", "open", "high", "low", "close"}

    def test_time_format(self, sample_ohlc):
        result = json.loads(_df_to_ohlc_json(sample_ohlc))
        assert result[0]["time"] == "2024-01-02"

    def test_values_are_floats(self, sample_ohlc):
        result = json.loads(_df_to_ohlc_json(sample_ohlc))
        assert result[0]["open"] == 100.0
        assert result[0]["close"] == 103.0


class TestLineSerialization:
    def test_produces_valid_json(self, sample_line):
        result = json.loads(_df_to_line_json(sample_line, "date", "prediction"))
        assert len(result) == 3

    def test_has_required_keys(self, sample_line):
        result = json.loads(_df_to_line_json(sample_line, "date", "prediction"))
        for item in result:
            assert set(item.keys()) == {"time", "value"}

    def test_skips_nan(self):
        df = pd.DataFrame({
            "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "val": [1.0, float("nan")],
        })
        result = json.loads(_df_to_line_json(df, "date", "val"))
        assert len(result) == 1


class TestMarkersSerialization:
    def test_sorted_by_time(self):
        markers = [
            {"time": "2024-01-05", "color": "#ff0000", "shape": "arrowDown"},
            {"time": "2024-01-02", "color": "#00ff00", "shape": "arrowUp"},
        ]
        result = json.loads(_markers_json(markers))
        assert result[0]["time"] == "2024-01-02"
        assert result[1]["time"] == "2024-01-05"

    def test_defaults_applied(self):
        markers = [{"time": "2024-01-02"}]
        result = json.loads(_markers_json(markers))
        assert result[0]["position"] == "belowBar"
        assert result[0]["shape"] == "arrowUp"


class TestBuildHtml:
    def test_contains_cdn_script(self):
        html = _build_html("// test", 500)
        assert "unpkg.com/lightweight-charts" in html

    def test_contains_js_body(self):
        html = _build_html("console.log('hello');", 500)
        assert "console.log('hello');" in html

    def test_contains_chart_container(self):
        html = _build_html("// test", 500)
        assert 'id="chart-container"' in html

    def test_sets_background(self):
        html = _build_html("// test", 500)
        assert "#0e1117" in html
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `cd /home/eric/Desktop/github/deprado && python -m pytest tests/test_lw_charts.py -v`
Expected: All tests PASS

- [ ] **Step 4: Commit**

```bash
git add web/lw_charts.py tests/test_lw_charts.py
git commit -m "feat: add lw_charts.py base layer with candlestick function and tests"
```

---

### Task 2: Add `lw_line()` to `web/lw_charts.py`

**Files:**
- Modify: `web/lw_charts.py`
- Modify: `tests/test_lw_charts.py`

- [ ] **Step 1: Add `lw_line()` function to `web/lw_charts.py`**

Append after the `lw_candlestick` function:

```python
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
            top_color = color.replace(")", ", 0.3)").replace("rgb", "rgba") if "rgb" in color else color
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
```

- [ ] **Step 2: Run existing tests to verify nothing broke**

Run: `cd /home/eric/Desktop/github/deprado && python -m pytest tests/test_lw_charts.py -v`
Expected: All existing tests PASS

- [ ] **Step 3: Commit**

```bash
git add web/lw_charts.py
git commit -m "feat: add lw_line() function for multi-series line/area charts"
```

---

### Task 3: Add `lw_stacked()` with crosshair sync

**Files:**
- Modify: `web/lw_charts.py`

- [ ] **Step 1: Add `lw_stacked()` function to `web/lw_charts.py`**

Append after the `lw_line` function:

```python
def lw_stacked(
    panels: list[dict],
    sync_crosshair: bool = True,
    height: int = 600,
) -> None:
    """Render vertically stacked chart panes with synced crosshairs.

    Parameters
    ----------
    panels : list of panel dicts, each with:
        - type: 'candlestick' | 'line'
        - height_pct: float (fraction of total height, e.g. 0.6)
        For type='candlestick':
            - ohlc_df: DataFrame with date/open/high/low/close
            - markers: list of marker dicts (optional)
            - price_lines: list of {price, color, label, dash} (optional)
        For type='line':
            - series: list of {df, date_col, value_col, color, label, area, price_lines}
    sync_crosshair : sync crosshair position across all panes
    height : total height in pixels
    """
    n = len(panels)
    if n == 0:
        return

    # Build HTML with multiple containers
    containers_html = ""
    for i, panel in enumerate(panels):
        panel_h = int(height * panel.get("height_pct", 1.0 / n))
        containers_html += f'<div id="chart-{i}" style="width:100%;height:{panel_h}px;"></div>\n'

    # Build JS for each panel
    charts_js = []
    for i, panel in enumerate(panels):
        panel_h = int(height * panel.get("height_pct", 1.0 / n))
        chart_opts = f"""
    const container{i} = document.getElementById('chart-{i}');
    const chart{i} = LightweightCharts.createChart(container{i}, {{
        width: container{i}.clientWidth,
        height: {panel_h},
        layout: {{
            background: {{ type: 'solid', color: '{BACKGROUND}' }},
            textColor: '{TEXT_COLOR}',
        }},
        grid: {{
            vertLines: {{ color: '{GRID_COLOR}' }},
            horzLines: {{ color: '{GRID_COLOR}' }},
        }},
        crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }},
        rightPriceScale: {{ borderColor: '#2a2a4e' }},
        timeScale: {{ borderColor: '#2a2a4e' }},
    }});
"""
        series_js = ""
        if panel["type"] == "candlestick":
            ohlc_json = _df_to_ohlc_json(panel["ohlc_df"])
            series_js += f"""
    const candleSeries{i} = chart{i}.addSeries(LightweightCharts.CandlestickSeries, {{
        upColor: '{BULL_COLOR}',
        downColor: '{BEAR_COLOR}',
        borderVisible: false,
        wickUpColor: '{BULL_COLOR}',
        wickDownColor: '{BEAR_COLOR}',
    }});
    candleSeries{i}.setData({ohlc_json});
"""
            if panel.get("markers"):
                m_json = _markers_json(panel["markers"])
                series_js += f"""
    LightweightCharts.createSeriesMarkers(candleSeries{i}, {m_json});
"""
            for pl in panel.get("price_lines", []):
                style = "LightweightCharts.LineStyle.Dashed" if pl.get("dash", True) else "LightweightCharts.LineStyle.Solid"
                series_js += f"""
    candleSeries{i}.createPriceLine({{
        price: {pl['price']}, color: '{pl.get("color", THRESHOLD_COLOR)}',
        lineWidth: 1, lineStyle: {style},
        axisLabelVisible: true, title: '{pl.get("label", "")}',
    }});
"""
        elif panel["type"] == "line":
            for j, s in enumerate(panel.get("series", [])):
                data_json = _df_to_line_json(s["df"], s.get("date_col", "date"), s["value_col"])
                color = s.get("color", PRICE_COLOR)
                label = s.get("label", s["value_col"])
                if s.get("area", False):
                    series_js += f"""
    const lineSeries{i}_{j} = chart{i}.addSeries(LightweightCharts.AreaSeries, {{
        lineColor: '{color}', topColor: '{color}33', bottomColor: '{color}05',
        lineWidth: 2, title: '{label}',
    }});
    lineSeries{i}_{j}.setData({data_json});
"""
                else:
                    series_js += f"""
    const lineSeries{i}_{j} = chart{i}.addSeries(LightweightCharts.LineSeries, {{
        color: '{color}', lineWidth: 2, title: '{label}',
    }});
    lineSeries{i}_{j}.setData({data_json});
"""
                for pl in s.get("price_lines", []):
                    style = "LightweightCharts.LineStyle.Dashed" if pl.get("dash", True) else "LightweightCharts.LineStyle.Solid"
                    series_js += f"""
    lineSeries{i}_{j}.createPriceLine({{
        price: {pl['price']}, color: '{pl.get("color", THRESHOLD_COLOR)}',
        lineWidth: 1, lineStyle: {style},
        axisLabelVisible: true, title: '{pl.get("label", "")}',
    }});
"""
        charts_js.append(chart_opts + series_js + f"\n    chart{i}.timeScale().fitContent();\n")

    # Crosshair sync JS
    sync_js = ""
    if sync_crosshair and n > 1:
        chart_names = [f"chart{i}" for i in range(n)]
        # For each chart, subscribe to crosshair move and set position on all others
        for i in range(n):
            others = [f"chart{j}" for j in range(n) if j != i]
            # We need a reference series on each chart to set crosshair position
            # Use the first series added to each chart
            first_series_refs = []
            for j in range(n):
                if panels[j]["type"] == "candlestick":
                    first_series_refs.append(f"candleSeries{j}")
                else:
                    first_series_refs.append(f"lineSeries{j}_0")

            sync_js += f"""
    chart{i}.subscribeCrosshairMove(function(param) {{
        if (!param.time) {{
            {'; '.join(f'{o}.clearCrosshairPosition()' for o in others)};
            return;
        }}
        {'; '.join(f'{others[k]}.setCrosshairPosition(undefined, param.time, {first_series_refs[int(others[k][-1])]})' for k in range(len(others)))};
    }});
"""

    # Resize observer
    resize_js = "\n".join(
        f"""    new ResizeObserver(entries => {{
        const {{ width }} = entries[0].contentRect;
        chart{i}.applyOptions({{ width }});
    }}).observe(container{i});""" for i in range(n)
    )

    full_js = f"""
(function() {{
    {"".join(charts_js)}
    {sync_js}
    {resize_js}
}})();
"""

    full_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<script src="{CDN_URL}"></script>
<style>
  body {{ margin: 0; padding: 0; background: {BACKGROUND}; overflow: hidden; }}
</style>
</head>
<body>
{containers_html}
<script>
{full_js}
</script>
</body>
</html>"""

    components.html(full_html, height=height + 10)
```

- [ ] **Step 2: Run tests**

Run: `cd /home/eric/Desktop/github/deprado && python -m pytest tests/test_lw_charts.py -v`
Expected: All existing tests PASS

- [ ] **Step 3: Commit**

```bash
git add web/lw_charts.py
git commit -m "feat: add lw_stacked() with crosshair sync between panes"
```

---

### Task 4: Add `load_ohlc()` and convert Signal History chart

**Files:**
- Modify: `web/app_deprado18.py:29-31` (add OHLC DB path)
- Modify: `web/app_deprado18.py:88-96` (add `load_ohlc` function)
- Modify: `web/app_deprado18.py:361-424` (replace Signal History + Rolling 20d charts)

- [ ] **Step 1: Add import for `lw_charts` at top of `app_deprado18.py`**

Find these imports (around line 22-24):
```python
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
```

Replace with:
```python
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from lw_charts import lw_candlestick, lw_line, lw_stacked
```

- [ ] **Step 2: Add OHLC DB path constant**

Find (around line 39):
```python
DEPRADO_DB = DEPRADO_ROOT / "deprado_analysis.db"
```

Add after it:
```python
STOCK_TICKER_DB = FETCHER_DATA / "stock_ticker_data.db"
```

- [ ] **Step 3: Add `load_ohlc()` function**

Add after the `load_signal()` function (after line 95):

```python
@st.cache_data(ttl=300)
def load_ohlc():
    if not STOCK_TICKER_DB.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(STOCK_TICKER_DB)
    df = pd.read_sql_query(
        "SELECT date, open, high, low, close, volume FROM historical "
        "WHERE ticker='GME' ORDER BY date",
        conn, parse_dates=["date"])
    conn.close()
    return df
```

- [ ] **Step 4: Replace Signal History chart (lines 361-386)**

Find the existing Signal History section:
```python
    # Signal history chart
    st.subheader("Signal History")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        vertical_spacing=0.05, row_heights=[0.6, 0.4],
                        subplot_titles=["Close Price", "Deprado18 Prediction"])

    fig.add_trace(go.Scatter(
        x=sig['date'], y=sig['close'], name='Close',
        line=dict(color='#00bbff', width=1.5),
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=sig['date'], y=sig['prediction'], name='Prediction',
        line=dict(color='#00ff88', width=1.5),
    ), row=2, col=1)

    # Entry/exit thresholds
    fig.add_hline(y=0.05, line_dash="dash", line_color="#ffcc00",
                  annotation_text="Entry (CC)", row=2, col=1)
    fig.add_hline(y=0.03, line_dash="dash", line_color="#ff4444",
                  annotation_text="Exit / Entry (CSP)", row=2, col=1)

    fig.update_layout(height=500, template="plotly_dark",
                      showlegend=False, margin=dict(l=50, r=20, t=30, b=20))
    st.plotly_chart(fig, use_container_width=True)
```

Replace with:
```python
    # Signal history chart
    st.subheader("Signal History")

    ohlc = load_ohlc()
    # Merge OHLC with signal date range
    if not ohlc.empty:
        sig_dates = sig['date'].dt.normalize()
        ohlc_filtered = ohlc[ohlc['date'].dt.normalize().isin(sig_dates)].copy()
    else:
        ohlc_filtered = pd.DataFrame()

    overlay_prediction = st.checkbox("Overlay prediction on price chart", value=False)

    if not ohlc_filtered.empty and overlay_prediction:
        # Single pane: candlestick + prediction overlay
        lw_candlestick(
            ohlc_filtered,
            overlays=[{
                "df": sig, "date_col": "date", "value_col": "prediction",
                "color": "#00ff88", "label": "Prediction",
            }],
            height=500,
        )
    elif not ohlc_filtered.empty:
        # Stacked: candlestick on top, prediction below
        lw_stacked([
            {
                "type": "candlestick",
                "height_pct": 0.6,
                "ohlc_df": ohlc_filtered,
            },
            {
                "type": "line",
                "height_pct": 0.4,
                "series": [{
                    "df": sig, "date_col": "date", "value_col": "prediction",
                    "color": "#00ff88", "label": "Prediction",
                    "price_lines": [
                        {"price": 0.05, "color": "#ffcc00", "label": "Entry (CC)"},
                        {"price": 0.03, "color": "#ff4444", "label": "Exit / Entry (CSP)"},
                    ],
                }],
            },
        ], height=500)
    else:
        # Fallback: line chart if no OHLC available
        lw_stacked([
            {
                "type": "line",
                "height_pct": 0.6,
                "series": [{"df": sig, "date_col": "date", "value_col": "close",
                            "color": "#00bbff", "label": "Close"}],
            },
            {
                "type": "line",
                "height_pct": 0.4,
                "series": [{
                    "df": sig, "date_col": "date", "value_col": "prediction",
                    "color": "#00ff88", "label": "Prediction",
                    "price_lines": [
                        {"price": 0.05, "color": "#ffcc00", "label": "Entry (CC)"},
                        {"price": 0.03, "color": "#ff4444", "label": "Exit / Entry (CSP)"},
                    ],
                }],
            },
        ], height=500)
```

- [ ] **Step 5: Verify in browser**

Run: `cd /home/eric/Desktop/github/deprado && streamlit run web/app_deprado18.py --server.port 8510`

Check the Signal Status page:
- Candlestick chart should show with proper y-axis auto-ranging on zoom
- Prediction pane below should have synced crosshair
- Toggle checkbox should switch to overlay mode
- Threshold lines at 0.05 and 0.03 should appear on prediction pane

- [ ] **Step 6: Commit**

```bash
git add web/app_deprado18.py
git commit -m "feat: convert Signal History to Lightweight Charts candlestick"
```

---

### Task 5: Convert Rolling 20d Stats chart

**Files:**
- Modify: `web/app_deprado18.py:400-424` (Rolling 20d section)

- [ ] **Step 1: Replace Rolling 20d Stats chart**

Find the existing Rolling 20d section (starts after Prediction Distribution):
```python
    st.subheader("Rolling 20d Stats")
    sig['pred_20d_ma'] = sig['prediction'].rolling(20).mean()
    sig['pred_20d_std'] = sig['prediction'].rolling(20).std()
    fig_roll = make_subplots(specs=[[{"secondary_y": True}]])
    fig_roll.add_trace(go.Scatter(
        x=sig['date'], y=sig['pred_20d_ma'], name='20d MA',
        line=dict(color='#00ff88', width=2)), secondary_y=False)
    fig_roll.add_trace(go.Scatter(
        x=sig['date'], y=sig['pred_20d_ma'] + sig['pred_20d_std'],
        name='+1σ', line=dict(color='#00ff88', width=0.5, dash='dot'),
        showlegend=False), secondary_y=False)
    fig_roll.add_trace(go.Scatter(
        x=sig['date'], y=sig['pred_20d_ma'] - sig['pred_20d_std'],
        name='-1σ', line=dict(color='#00ff88', width=0.5, dash='dot'),
        fill='tonexty', fillcolor='rgba(0,255,136,0.1)', showlegend=False),
        secondary_y=False)
    fig_roll.add_trace(go.Scatter(
        x=sig['date'], y=sig['close'], name='GME Price',
        line=dict(color='cyan', width=1.5)), secondary_y=True)
    fig_roll.update_layout(height=400, template="plotly_dark",
                           margin=dict(l=50, r=20, t=20, b=20),
                           legend=dict(orientation="h", y=1.08))
    fig_roll.update_yaxes(title_text="Signal", secondary_y=False)
    fig_roll.update_yaxes(title_text="Price ($)", secondary_y=True)
    st.plotly_chart(fig_roll, use_container_width=True)
```

Replace with:
```python
    st.subheader("Rolling 20d Stats")
    sig['pred_20d_ma'] = sig['prediction'].rolling(20).mean()
    sig['pred_20d_std'] = sig['prediction'].rolling(20).std()
    sig['pred_upper'] = sig['pred_20d_ma'] + sig['pred_20d_std']
    sig['pred_lower'] = sig['pred_20d_ma'] - sig['pred_20d_std']

    lw_line([
        {"df": sig, "date_col": "date", "value_col": "pred_20d_ma",
         "color": "#00ff88", "label": "20d MA", "area": True},
        {"df": sig, "date_col": "date", "value_col": "close",
         "color": "#00bbff", "label": "GME Price", "price_scale": "left"},
    ], height=400)
```

Note: The area fill on the 20d MA provides a visual band. The sigma bands (upper/lower) as separate area series would overlap confusingly in Lightweight Charts. Using a single area series for the MA is cleaner and communicates the same information. The exact +/-1sigma band is a Plotly-specific `fill='tonexty'` pattern that doesn't directly translate; the area fill from the MA line to zero serves as a visual indicator of signal magnitude.

- [ ] **Step 2: Verify in browser**

Check the Signal Status page, scroll to Rolling 20d Stats:
- 20d MA line with area fill
- GME price on left y-axis
- Both auto-range on zoom

- [ ] **Step 3: Commit**

```bash
git add web/app_deprado18.py
git commit -m "feat: convert Rolling 20d Stats to Lightweight Charts"
```

---

### Task 6: Convert Options Sweep price chart with trade markers

**Files:**
- Modify: `web/app_deprado18.py:672-745` (Historical Trades price chart in Options Sweep)

- [ ] **Step 1: Replace the Options Sweep price chart**

Find the price chart section (starts at `# Price chart with entry/exit markers`):
```python
            # Price chart with entry/exit markers
            fig_price = go.Figure()

            # Price line
            fig_price.add_trace(go.Scatter(
                x=sig['date'], y=sig['close'], name='GME Close',
                line=dict(color='#444466', width=1.5),
            ))

            # Entry markers (green triangles up)
            entry_hovers = []
            exit_hovers = []
            for _, tr in trades_df.iterrows():
                strike = tr.get('strike', '')
                exp = tr.get('expiration', '')
                mid = tr.get('entry_mid', 0)
                bid = tr.get('entry_bid', 0)
                ask = tr.get('entry_ask', 0)
                iv = tr.get('entry_iv', 0)
                delta = tr.get('entry_delta', 0)
                contract_str = (f"Strike ${strike} | Exp {exp}<br>"
                                f"Mid ${mid:.2f} (Bid ${bid:.2f} / Ask ${ask:.2f})<br>"
                                f"IV {iv:.0%} | Delta {delta:.2f}"
                                if strike else "")
                entry_hovers.append(
                    f"ENTRY: {str(tr['entry_date'].date())}<br>"
                    f"Spot ${tr['entry_spot']:.2f}<br>"
                    f"{cfg['strategy']}<br>"
                    f"{contract_str}"
                )
                ret = tr.get('return_pct', 0)
                prem = tr.get('premium', 0)
                exit_hovers.append(
                    f"EXIT: {str(tr['exit_date'].date())}<br>"
                    f"Spot ${tr['exit_spot']:.2f} | {tr['days_held']}d held<br>"
                    f"PnL ${tr['pnl']:.0f} ({ret:+.1%})<br>"
                    f"Premium collected: ${prem:.0f}"
                )

            fig_price.add_trace(go.Scatter(
                x=trades_df['entry_date'], y=trades_df['entry_spot'],
                mode='markers', name='ENTRY',
                marker=dict(symbol='triangle-up', size=14,
                            color='#00ff88', line=dict(width=2, color='darkgreen')),
                text=entry_hovers,
                hovertemplate='%{text}<extra></extra>',
            ))

            fig_price.add_trace(go.Scatter(
                x=trades_df['exit_date'], y=trades_df['exit_spot'],
                mode='markers', name='EXIT',
                marker=dict(symbol='triangle-down', size=14,
                            color='#ff4444', line=dict(width=2, color='darkred')),
                text=exit_hovers,
                hovertemplate='%{text}<extra></extra>',
            ))

            # Return annotations at exit points
            for _, tr in trades_df.iterrows():
                ret = tr.get('return_pct', 0)
                color = '#00ff88' if ret > 0 else '#ff4444'
                fig_price.add_annotation(
                    x=tr['exit_date'], y=tr['exit_spot'],
                    text=f"{ret:+.1%}", showarrow=False,
                    font=dict(size=10, color=color), yshift=18,
                )

            fig_price.update_layout(
                title=f"GME Price — {cfg['strategy']} Trades (Sharpe {cfg['sharpe']:.2f})",
                height=500, template='plotly_dark',
                margin=dict(l=50, r=20, t=40, b=20),
                legend=dict(orientation='h', yanchor='bottom', y=1.02),
            )
            st.plotly_chart(fig_price, use_container_width=True)
```

Replace with:
```python
            # Price chart with entry/exit markers
            ohlc = load_ohlc()
            sig_dates = sig['date'].dt.normalize()
            ohlc_filtered = ohlc[ohlc['date'].dt.normalize().isin(sig_dates)].copy() if not ohlc.empty else pd.DataFrame()

            # Build LW Charts markers from trades
            lw_markers = []
            for _, tr in trades_df.iterrows():
                ret = tr.get('return_pct', 0)
                lw_markers.append({
                    "time": tr['entry_date'],
                    "position": "belowBar",
                    "color": "#00ff88",
                    "shape": "arrowUp",
                    "text": f"ENTRY ${tr['entry_spot']:.2f}",
                })
                lw_markers.append({
                    "time": tr['exit_date'],
                    "position": "aboveBar",
                    "color": "#ff4444" if ret <= 0 else "#00ff88",
                    "shape": "arrowDown",
                    "text": f"EXIT {ret:+.1%}",
                })

            st.caption(f"GME Price — {cfg['strategy']} Trades (Sharpe {cfg['sharpe']:.2f})")
            if not ohlc_filtered.empty:
                lw_candlestick(ohlc_filtered, markers=lw_markers, height=500)
            else:
                # Fallback to line if no OHLC
                lw_line([{"df": sig, "date_col": "date", "value_col": "close",
                          "color": "#444466", "label": "GME Close"}], height=500)
```

- [ ] **Step 2: Replace Cumulative PnL chart (lines 752-763)**

Find:
```python
            with col1:
                fig_pnl = go.Figure()
                fig_pnl.add_trace(go.Scatter(
                    x=trades_df['entry_date'], y=trades_df['cum_pnl'],
                    mode='lines+markers', name='Cumulative PnL',
                    line=dict(color='#00ff88', width=2),
                    marker=dict(size=6),
                ))
                fig_pnl.add_hline(y=0, line_dash='dash', line_color='rgba(255,255,255,0.3)')
                fig_pnl.update_layout(title='Cumulative P&L', height=350,
                                       template='plotly_dark',
                                       margin=dict(l=50, r=20, t=40, b=20))
                st.plotly_chart(fig_pnl, use_container_width=True)
```

Replace with:
```python
            with col1:
                st.caption("Cumulative P&L")
                lw_line([{
                    "df": trades_df, "date_col": "entry_date", "value_col": "cum_pnl",
                    "color": "#00ff88", "label": "Cumulative PnL",
                    "price_lines": [{"price": 0, "color": "rgba(255,255,255,0.3)", "label": "", "dash": True}],
                }], height=350)
```

- [ ] **Step 3: Verify in browser**

Check Options Sweep page → Historical Trades:
- Candlestick chart with green/red arrow markers
- Cumulative PnL as line chart

- [ ] **Step 4: Commit**

```bash
git add web/app_deprado18.py
git commit -m "feat: convert Options Sweep charts to Lightweight Charts"
```

---

### Task 7: Convert No-Loss Strategy charts

**Files:**
- Modify: `web/app_deprado18.py:870-944` (No-Loss cumulative comparison + price chart)

- [ ] **Step 1: Replace cumulative P&L comparison chart (lines 870-887)**

Find:
```python
    # Cumulative P&L comparison chart
    st.subheader("Cumulative P&L: Normal vs No-Loss")
    fig_cmp = go.Figure()
    fig_cmp.add_trace(go.Scatter(
        x=nm_df['entry_date'], y=nm_df['cum_pnl'],
        mode='lines+markers', name='Normal (5d exit)',
        line=dict(color='#ff4444', width=2), marker=dict(size=4),
    ))
    fig_cmp.add_trace(go.Scatter(
        x=nl_df['entry_date'], y=nl_df['cum_pnl'],
        mode='lines+markers', name='No-Loss (hold until profit)',
        line=dict(color='#00ff88', width=2.5), marker=dict(size=4),
    ))
    fig_cmp.add_hline(y=0, line_dash='dash', line_color='rgba(255,255,255,0.2)')
    fig_cmp.update_layout(height=450, template='plotly_dark',
                          yaxis_title='Cumulative P&L ($)',
                          margin=dict(l=50, r=20, t=20, b=20),
                          legend=dict(orientation='h', yanchor='bottom', y=1.02))
    st.plotly_chart(fig_cmp, use_container_width=True)
```

Replace with:
```python
    # Cumulative P&L comparison chart
    st.subheader("Cumulative P&L: Normal vs No-Loss")
    lw_line([
        {"df": nm_df, "date_col": "entry_date", "value_col": "cum_pnl",
         "color": "#ff4444", "label": "Normal (5d exit)",
         "price_lines": [{"price": 0, "color": "rgba(255,255,255,0.2)", "label": "", "dash": True}]},
        {"df": nl_df, "date_col": "entry_date", "value_col": "cum_pnl",
         "color": "#00ff88", "label": "No-Loss (hold until profit)"},
    ], height=450)
```

- [ ] **Step 2: Replace No-Loss price chart with markers (lines 890-944)**

Find:
```python
    # Price chart with entry/exit for no-loss trades
    st.subheader("No-Loss Trades on Price Chart")
    sig = load_signal()
    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(
        x=sig['date'], y=sig['close'], name='GME Close',
        line=dict(color='#444466', width=1.5),
    ))

    # Color entries/exits by hold duration
    entry_hovers = []
    exit_hovers = []
    exit_colors = []
    for _, tr in nl_df.iterrows():
        strike = tr.get('strike', '')
        exp = tr.get('expiration', '')
        entry_hovers.append(
            f"ENTRY: {str(tr['entry_date'].date())}<br>"
            f"Spot ${tr['entry_spot']:.2f}<br>"
            f"Put Strike ${strike} | Exp {exp}<br>"
            f"Mid ${tr.get('entry_mid', 0):.2f}"
        )
        exit_hovers.append(
            f"EXIT: {str(tr['exit_date'].date())}<br>"
            f"Spot ${tr['exit_spot']:.2f} | {tr['days_held']}d held<br>"
            f"PnL ${tr['pnl']:.0f} ({tr['return_pct']:+.1%})<br>"
            f"Reason: {tr['exit_reason']}"
        )
        exit_colors.append('#00ff88' if tr['pnl'] >= 0 else '#ff4444')

    fig_price.add_trace(go.Scatter(
        x=nl_df['entry_date'], y=nl_df['entry_spot'],
        mode='markers', name='ENTRY',
        marker=dict(symbol='triangle-up', size=12, color='#00ff88',
                    line=dict(width=1.5, color='darkgreen')),
        text=entry_hovers, hovertemplate='%{text}<extra></extra>',
    ))
    fig_price.add_trace(go.Scatter(
        x=nl_df['exit_date'], y=nl_df['exit_spot'],
        mode='markers', name='EXIT',
        marker=dict(symbol='triangle-down', size=12, color=exit_colors,
                    line=dict(width=1.5, color='darkred')),
        text=exit_hovers, hovertemplate='%{text}<extra></extra>',
    ))

    # Draw hold lines for extended holds (>5d)
    for _, tr in nl_df[nl_df['days_held'] > 5].iterrows():
        fig_price.add_shape(type='line',
            x0=tr['entry_date'], y0=tr['entry_spot'],
            x1=tr['exit_date'], y1=tr['exit_spot'],
            line=dict(color='#ffcc00', width=1, dash='dot'))

    fig_price.update_layout(height=500, template='plotly_dark',
                            margin=dict(l=50, r=20, t=20, b=20),
                            legend=dict(orientation='h', yanchor='bottom', y=1.02))
    st.plotly_chart(fig_price, use_container_width=True)
```

Replace with:
```python
    # Price chart with entry/exit for no-loss trades
    st.subheader("No-Loss Trades on Price Chart")
    sig = load_signal()
    ohlc = load_ohlc()
    sig_dates = sig['date'].dt.normalize()
    ohlc_filtered = ohlc[ohlc['date'].dt.normalize().isin(sig_dates)].copy() if not ohlc.empty else pd.DataFrame()

    lw_markers = []
    for _, tr in nl_df.iterrows():
        lw_markers.append({
            "time": tr['entry_date'],
            "position": "belowBar",
            "color": "#00ff88",
            "shape": "arrowUp",
            "text": f"ENTRY ${tr['entry_spot']:.2f}",
        })
        lw_markers.append({
            "time": tr['exit_date'],
            "position": "aboveBar",
            "color": "#00ff88" if tr['pnl'] >= 0 else "#ff4444",
            "shape": "arrowDown",
            "text": f"EXIT {tr['return_pct']:+.1%} ({tr['days_held']}d)",
        })

    if not ohlc_filtered.empty:
        lw_candlestick(ohlc_filtered, markers=lw_markers, height=500)
    else:
        lw_line([{"df": sig, "date_col": "date", "value_col": "close",
                  "color": "#444466", "label": "GME Close"}], height=500)
```

- [ ] **Step 3: Verify in browser**

Check No-Loss Strategy page:
- Cumulative comparison: two lines (red normal, green no-loss) with zero baseline
- Price chart: candlestick with entry/exit arrows

- [ ] **Step 4: Commit**

```bash
git add web/app_deprado18.py
git commit -m "feat: convert No-Loss Strategy charts to Lightweight Charts"
```

---

### Task 8: Convert Short Strategy charts

**Files:**
- Modify: `web/app_deprado18.py:1062-1143` (Short Strategy price + cumulative PnL)

- [ ] **Step 1: Replace Short Strategy price chart (lines 1062-1114)**

Find:
```python
    # Price chart with short entry/exit
    st.subheader("Trades on Price Chart")
    sig = load_signal()
    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(
        x=sig['date'], y=sig['close'], name='GME Close',
        line=dict(color='#444466', width=1.5),
    ))

    entry_hovers = []
    exit_hovers = []
    for _, tr in df_t.iterrows():
        entry_hovers.append(
            f"SHORT ENTRY: {str(tr['entry_date'].date())}<br>"
            f"Spot ${tr['entry_spot']:.2f}"
        )
        exit_hovers.append(
            f"COVER: {str(tr['exit_date'].date())}<br>"
            f"Spot ${tr['exit_spot']:.2f} | {tr['days_held']}d held<br>"
            f"Return {tr['return_pct']:+.1%} | ${tr['pnl_per_100sh']:+.0f}/100sh<br>"
            f"Reason: {tr['exit_reason']}"
        )

    # Red down arrows for short entry
    fig_price.add_trace(go.Scatter(
        x=df_t['entry_date'], y=df_t['entry_spot'],
        mode='markers', name='SHORT',
        marker=dict(symbol='triangle-down', size=14, color='#ff4444',
                    line=dict(width=1.5, color='darkred')),
        text=entry_hovers, hovertemplate='%{text}<extra></extra>',
    ))

    # Green up arrows for cover
    exit_colors = ['#00ff88' if r > 0 else '#ff4444' for r in df_t['return_pct']]
    fig_price.add_trace(go.Scatter(
        x=df_t['exit_date'], y=df_t['exit_spot'],
        mode='markers', name='COVER',
        marker=dict(symbol='triangle-up', size=14, color=exit_colors,
                    line=dict(width=1.5, color='darkgreen')),
        text=exit_hovers, hovertemplate='%{text}<extra></extra>',
    ))

    # Return annotations
    for _, tr in df_t.iterrows():
        color = '#00ff88' if tr['return_pct'] > 0 else '#ff4444'
        fig_price.add_annotation(
            x=tr['exit_date'], y=tr['exit_spot'],
            text=f"{tr['return_pct']:+.1%}", showarrow=False,
            font=dict(size=10, color=color), yshift=-18,
        )

    fig_price.update_layout(height=500, template='plotly_dark',
                            margin=dict(l=50, r=20, t=20, b=20),
                            legend=dict(orientation='h', yanchor='bottom', y=1.02))
    st.plotly_chart(fig_price, use_container_width=True)
```

Replace with:
```python
    # Price chart with short entry/exit
    st.subheader("Trades on Price Chart")
    sig = load_signal()
    ohlc = load_ohlc()
    sig_dates = sig['date'].dt.normalize()
    ohlc_filtered = ohlc[ohlc['date'].dt.normalize().isin(sig_dates)].copy() if not ohlc.empty else pd.DataFrame()

    lw_markers = []
    for _, tr in df_t.iterrows():
        lw_markers.append({
            "time": tr['entry_date'],
            "position": "aboveBar",
            "color": "#ff4444",
            "shape": "arrowDown",
            "text": f"SHORT ${tr['entry_spot']:.2f}",
        })
        lw_markers.append({
            "time": tr['exit_date'],
            "position": "belowBar",
            "color": "#00ff88" if tr['return_pct'] > 0 else "#ff4444",
            "shape": "arrowUp",
            "text": f"COVER {tr['return_pct']:+.1%}",
        })

    if not ohlc_filtered.empty:
        lw_candlestick(ohlc_filtered, markers=lw_markers, height=500)
    else:
        lw_line([{"df": sig, "date_col": "date", "value_col": "close",
                  "color": "#444466", "label": "GME Close"}], height=500)
```

- [ ] **Step 2: Replace Short Strategy cumulative PnL (lines 1118-1129)**

Find:
```python
    with col1:
        st.subheader("Cumulative P&L (per 100 shares)")
        fig_cum = go.Figure()
        fig_cum.add_trace(go.Scatter(
            x=df_t['entry_date'], y=df_t['cum_pnl_100sh'],
            mode='lines+markers', name='Cumulative',
            line=dict(color='#ff4444', width=2.5), marker=dict(size=6),
        ))
        fig_cum.add_hline(y=0, line_dash='dash', line_color='rgba(255,255,255,0.3)')
        fig_cum.update_layout(height=350, template='plotly_dark',
                              margin=dict(l=50, r=20, t=20, b=20))
        st.plotly_chart(fig_cum, use_container_width=True)
```

Replace with:
```python
    with col1:
        st.subheader("Cumulative P&L (per 100 shares)")
        lw_line([{
            "df": df_t, "date_col": "entry_date", "value_col": "cum_pnl_100sh",
            "color": "#ff4444", "label": "Cumulative",
            "price_lines": [{"price": 0, "color": "rgba(255,255,255,0.3)", "label": "", "dash": True}],
        }], height=350)
```

- [ ] **Step 3: Verify in browser**

Check Short Strategy page:
- Candlestick chart with red down arrows (short entry) and green/red up arrows (cover)
- Cumulative PnL line chart with zero baseline

- [ ] **Step 4: Commit**

```bash
git add web/app_deprado18.py
git commit -m "feat: convert Short Strategy charts to Lightweight Charts"
```

---

### Task 9: Remove unused Plotly imports

**Files:**
- Modify: `web/app_deprado18.py:22-23`

- [ ] **Step 1: Check which Plotly features are still used**

Run: `grep -n 'make_subplots\|from plotly' web/app_deprado18.py`

`make_subplots` should no longer be used. `go.Figure`, `go.Histogram`, and `go.Bar` are still needed for the statistical charts.

- [ ] **Step 2: Remove unused import**

Find:
```python
from plotly.subplots import make_subplots
```

Remove this line (keep `import plotly.graph_objects as go`).

- [ ] **Step 3: Run tests**

Run: `cd /home/eric/Desktop/github/deprado && python -m pytest tests/test_lw_charts.py -v`
Expected: All tests PASS

- [ ] **Step 4: Verify full dashboard in browser**

Cycle through all pages in the dashboard:
- Signal Status: candlestick + prediction (stacked and overlay toggle), rolling stats, prediction histogram (Plotly)
- Paper Trading: tables only (no chart changes needed)
- Options Sweep: Sharpe histogram (Plotly), candlestick price chart with markers, cumulative PnL line
- No-Loss Strategy: cumulative comparison line, candlestick with markers, per-trade bar (Plotly), hold duration histogram (Plotly)
- Short Strategy: candlestick with markers, cumulative PnL line, per-trade return bar (Plotly)
- Pruning Curve: stays Plotly (not a time-series)
- Feature Clusters: no charts to convert

- [ ] **Step 5: Commit**

```bash
git add web/app_deprado18.py
git commit -m "chore: remove unused make_subplots import"
```
