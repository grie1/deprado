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
