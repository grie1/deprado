"""De Prado 18-Feature Signal Dashboard

Parallel dashboard for the deprado18 signal — ONC-selected 18 features
(9 per cluster) that beat the 36-feature baseline on both gap test (+0.055)
and walk-forward (+0.052 AUC).

Run:
    cd /home/eric/Desktop/github/deprado
    streamlit run web/app_deprado18.py --server.port 8510

Does not touch any production dashboards (those run on 8501-8505).
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from lw_charts import lw_candlestick, lw_line, lw_stacked

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DEPRADO_ROOT = Path(__file__).resolve().parent.parent
GME_MODELS_ROOT = DEPRADO_ROOT.parent / "gme-models"
FETCHER_DATA = DEPRADO_ROOT.parent / "fetcher" / "data"

SIGNAL_CSV = GME_MODELS_ROOT / "gme" / "signals_realworld_deprado18.csv"
PAPER_STATE = GME_MODELS_ROOT / "gme" / "deprado18_paper_trades.json"
CONFIGS_PATH = GME_MODELS_ROOT / "gme" / "deprado18_configs.json"
SWEEP_RESULTS = DEPRADO_ROOT / "experiments" / "results_deprado18_realistic.json"
V2_RESULTS = DEPRADO_ROOT / "experiments" / "results_deprado_v2.json"
PRUNING_RESULTS = DEPRADO_ROOT / "experiments" / "results_graduated_pruning.json"
DEPRADO_DB = DEPRADO_ROOT / "deprado_analysis.db"
STOCK_TICKER_DB = FETCHER_DATA / "stock_ticker_data.db"

TOP_18 = [
    'cs_amc_corr_20d', 'cs_basket_gme_spread', 'cs_basket_momentum',
    'cs_basket_volume_zscore', 'cs_brk_a_corr_20d', 'cs_gme_spy_beta',
    'cs_gme_spy_rel_strength', 'cs_koss_corr_20d', 'cs_slv_corr_20d',
    'cs_spy_corr_20d', 'cx_frac_range_pos', 'cx_short_vol_ratio',
    'f01_volume_zscore', 'f04_hl_range', 'f07_pressure_14d_norm',
    'f09_ftd_ma20', 'f11_ftd_lag_2w', 'f39_koss_gme_corr_20d',
]

CLUSTER_0 = ['f07_pressure_14d_norm', 'f09_ftd_ma20', 'f11_ftd_lag_2w',
             'cs_spy_corr_20d', 'cs_brk_a_corr_20d', 'cs_slv_corr_20d',
             'cs_basket_gme_spread', 'cs_gme_spy_beta', 'cx_short_vol_ratio']
CLUSTER_1 = ['f01_volume_zscore', 'f04_hl_range', 'f39_koss_gme_corr_20d',
             'cs_amc_corr_20d', 'cs_koss_corr_20d', 'cs_basket_momentum',
             'cs_basket_volume_zscore', 'cs_gme_spy_rel_strength', 'cx_frac_range_pos']

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="De Prado 18F Signal",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    .metric-card {
        background: #1a1a2e; border: 1px solid #2a2a4e;
        border-radius: 8px; padding: 16px; text-align: center; margin-bottom: 8px;
    }
    .metric-card .label { font-size: 0.8em; color: #b0b0b0; margin-bottom: 4px; }
    .metric-card .value { font-size: 1.5em; font-weight: bold; }
    .metric-card .subtext { font-size: 0.75em; color: #b0b0b0; margin-top: 2px; }
    .signal-green { color: #00ff88; }
    .signal-red { color: #ff4444; }
    .signal-yellow { color: #ffcc00; }
    .cluster-0 { color: #aa66ff; }
    .cluster-1 { color: #00bbff; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300)
def load_signal():
    if not SIGNAL_CSV.exists():
        return pd.DataFrame()
    df = pd.read_csv(SIGNAL_CSV, parse_dates=['date'])
    df = df.sort_values('date').reset_index(drop=True)
    return df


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


@st.cache_data(ttl=60)
def load_paper_state():
    if not PAPER_STATE.exists():
        return {'open_positions': [], 'completed_trades': [], 'daily_summaries': []}
    with open(PAPER_STATE) as f:
        return json.load(f)


@st.cache_data(ttl=3600)
def load_sweep_results():
    if not SWEEP_RESULTS.exists():
        return {}
    with open(SWEEP_RESULTS) as f:
        return json.load(f)


@st.cache_data(ttl=3600)
def load_v2_results():
    if not V2_RESULTS.exists():
        return {}
    with open(V2_RESULTS) as f:
        return json.load(f)


@st.cache_data(ttl=3600)
def load_pruning_results():
    if not PRUNING_RESULTS.exists():
        return {}
    with open(PRUNING_RESULTS) as f:
        return json.load(f)


@st.cache_data(ttl=3600)
def run_no_loss_backtest():
    """Run CSP backtest with no-loss rule: hold until profitable or expiry."""
    import sys as _sys
    if str(GME_MODELS_ROOT) not in _sys.path:
        _sys.path.insert(0, str(GME_MODELS_ROOT))
    if str(DEPRADO_ROOT / "experiments") not in _sys.path:
        _sys.path.insert(0, str(DEPRADO_ROOT / "experiments"))

    from generate_deprado18_trades_realistic import pnl_csp, SLIPPAGE
    from gme.realworld.options_engine import load_options_data, pick_strike

    sig = load_signal()
    if sig.empty:
        return [], []
    sig_df = sig[['date', 'prediction', 'close']].copy()
    dolt_db = Path("/home/eric/Desktop/github/fetcher/data/dolt_options_data.db")
    index = load_options_data(dolt_db)

    normal_trades = []
    noloss_trades = []

    for mode in ['normal', 'no_loss']:
        trades = []
        in_trade = False; entry = None; days_held = 0
        for _, row in sig_df.iterrows():
            date, pred, spot = row['date'], row['prediction'], row['close']
            if in_trade:
                days_held += 1
                put_exit = 0.0
                p = index.get_contract(date, 'P', entry['put_strike'], entry['expiration'])
                if p is not None:
                    put_exit = p['mid_price']
                else:
                    put_exit = max(entry['put_strike'] - spot, 0)

                expired = date >= entry['expiration']
                hard_stop = days_held >= 60
                normal_exit = (pred <= 0.01) or (days_held >= 5)

                should_exit = False
                exit_reason = ''
                if expired or hard_stop:
                    should_exit = True
                    exit_reason = 'expired' if expired else 'hard_stop'
                elif normal_exit:
                    if mode == 'normal':
                        should_exit = True
                        exit_reason = 'signal' if pred <= 0.01 else 'max_hold'
                    else:
                        hyp = pnl_csp(entry['entry_spot'], spot, entry['put_mid'],
                                      put_exit, entry['put_strike'], False)
                        if hyp['pnl'] >= 0:
                            should_exit = True
                            exit_reason = 'profitable_exit'
                        # else hold

                if should_exit:
                    if expired:
                        result = pnl_csp(entry['entry_spot'], spot, entry['put_mid'],
                                         0.0, entry['put_strike'], True)
                    else:
                        result = pnl_csp(entry['entry_spot'], spot, entry['put_mid'],
                                         put_exit, entry['put_strike'], False)
                    trades.append({
                        **result, 'entry_date': entry['entry_date'], 'exit_date': date,
                        'entry_spot': entry['entry_spot'], 'exit_spot': spot,
                        'days_held': days_held, 'exit_reason': exit_reason,
                        'strike': entry['put_strike'],
                        'expiration': str(entry['expiration'])[:10],
                        'entry_mid': entry['put_mid'],
                        'entry_bid': entry.get('bid'),
                        'entry_ask': entry.get('ask'),
                    })
                    in_trade = False; entry = None

            elif not in_trade and pred >= 0.05 and date in index.date_set:
                chain = index.get_chain(date, 'P', 45)
                if chain is not None:
                    contract = pick_strike(chain, spot, 'otm_pct', 0.05)
                    if contract is not None:
                        entry = {
                            'put_strike': contract['strike_price'],
                            'put_mid': contract['mid_price'],
                            'expiration': contract['expiration_date'],
                            'entry_spot': spot, 'entry_date': date,
                            'bid': contract.get('bid'),
                            'ask': contract.get('ask'),
                        }
                        in_trade = True; days_held = 0

        if mode == 'normal':
            normal_trades = trades
        else:
            noloss_trades = trades

    return normal_trades, noloss_trades


@st.cache_data(ttl=3600)
def run_short_strategy_backtest():
    """Short stock when signal is low. Multiple configs."""
    sig = load_signal()
    if sig.empty:
        return {}

    STOCK_COST = 0.001
    results = {}

    configs = [
        (0.045, 15, 'Aggressive (thresh 0.045, 15d)'),
        (0.050, 15, 'Moderate (thresh 0.050, 15d)'),
        (0.055, 10, 'Balanced (thresh 0.055, 10d)'),
        (0.060, 15, 'Wide (thresh 0.060, 15d)'),
    ]

    for signal_thresh, max_hold, label in configs:
        trades = []
        in_trade = False; entry_spot = 0; entry_date = None; days_held = 0

        for _, row in sig.iterrows():
            date, pred, spot = row['date'], row['prediction'], row['close']
            if in_trade:
                days_held += 1
                if pred >= 0.075 or days_held >= max_hold:
                    gross = (entry_spot - spot) / entry_spot
                    net = gross - STOCK_COST
                    trades.append({
                        'entry_date': entry_date, 'exit_date': date,
                        'entry_spot': entry_spot, 'exit_spot': spot,
                        'return_pct': net, 'pnl_per_100sh': net * entry_spot * 100,
                        'days_held': days_held,
                        'exit_reason': 'signal' if pred >= 0.075 else 'max_hold',
                    })
                    in_trade = False
            elif not in_trade and pred <= signal_thresh:
                entry_spot = spot; entry_date = date
                in_trade = True; days_held = 0

        if trades:
            results[label] = trades

    return results


def metric_card(label, value, subtext="", color="#00ff88"):
    st.markdown(f"""
    <div class="metric-card">
        <div class="label">{label}</div>
        <div class="value" style="color: {color};">{value}</div>
        <div class="subtext">{subtext}</div>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("🧬 De Prado 18F")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", [
    "Signal Status",
    "Paper Trading",
    "Options Sweep",
    "No-Loss Strategy",
    "Short Strategy",
    "Pruning Curve",
    "Feature Clusters",
])
st.sidebar.markdown("---")
st.sidebar.caption("Port 8510 — parallel to production dashboards")
st.sidebar.caption(f"Signal CSV: {len(load_signal())} rows")

# Last Updated indicator (matches production dashboard style)
def _signal_staleness() -> tuple[bool, str]:
    if not SIGNAL_CSV.exists():
        return True, "N/A"
    mtime = datetime.fromtimestamp(SIGNAL_CSV.stat().st_mtime)
    last_str = mtime.strftime("%Y-%m-%d %H:%M")
    bdays, day, today = 0, mtime.date(), datetime.now().date()
    while day < today:
        day += timedelta(days=1)
        if day.weekday() < 5:
            bdays += 1
    return bdays > 2, last_str

_stale, _last_updated = _signal_staleness()
_color = "#FFA15A" if _stale else "#888"
st.sidebar.markdown(
    f'<span style="font-size:0.85em;color:#888;">Last Updated</span><br/>'
    f'<span style="font-size:1.1em;color:{_color};">{_last_updated}</span>',
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Page: Signal Status
# ---------------------------------------------------------------------------
if page == "Signal Status":
    st.title("🧬 Deprado18 Signal Status")

    sig = load_signal()
    if sig.empty:
        st.error("No signal data found")
        st.stop()

    latest = sig.iloc[-1]
    prev = sig.iloc[-2] if len(sig) > 1 else latest

    # Top metrics row
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        metric_card("Latest Prediction", f"{latest['prediction']:.4f}",
                     f"Date: {latest['date'].date()}")
    with col2:
        delta = latest['prediction'] - prev['prediction']
        color = "#00ff88" if delta > 0 else "#ff4444"
        metric_card("Change", f"{delta:+.4f}", "vs previous day", color)
    with col3:
        metric_card("Close Price", f"${latest['close']:.2f}")
    with col4:
        pct_rank = (sig['prediction'] <= latest['prediction']).mean()
        metric_card("Percentile", f"{pct_rank:.0%}",
                     f"of {len(sig)} days")
    with col5:
        staleness = (datetime.now() - latest['date']).days
        color = "#00ff88" if staleness <= 1 else "#ffcc00" if staleness <= 3 else "#ff4444"
        metric_card("Staleness", f"{staleness}d", "since last update", color)

    st.markdown("---")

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

    # Prediction distribution
    st.subheader("Prediction Distribution")
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(
        x=sig['prediction'], nbinsx=50, name='All',
        marker_color='#00ff88', opacity=0.7))
    fig_hist.add_vline(x=latest['prediction'], line_color='#ffcc00',
                       annotation_text=f"Today: {latest['prediction']:.4f}")
    fig_hist.update_layout(height=300, template="plotly_dark",
                           margin=dict(l=50, r=20, t=20, b=20))
    st.plotly_chart(fig_hist, use_container_width=True)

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


# ---------------------------------------------------------------------------
# Page: Paper Trading
# ---------------------------------------------------------------------------
elif page == "Paper Trading":
    st.title("📋 Paper Trading Positions")

    state = load_paper_state()

    # Summary metrics
    open_pos = state.get('open_positions', [])
    completed = state.get('completed_trades', [])
    summaries = state.get('daily_summaries', [])

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Open Positions", str(len(open_pos)))
    with col2:
        metric_card("Completed Trades", str(len(completed)))
    with col3:
        if completed:
            total_pnl = sum(t.get('pnl', 0) for t in completed)
            color = "#00ff88" if total_pnl >= 0 else "#ff4444"
            metric_card("Total P&L", f"${total_pnl:,.2f}", color=color)
        else:
            metric_card("Total P&L", "$0.00", "No trades yet")
    with col4:
        if completed:
            wins = sum(1 for t in completed if t.get('pnl', 0) > 0)
            wr = wins / len(completed) if completed else 0
            metric_card("Win Rate", f"{wr:.0%}", f"{wins}/{len(completed)}")
        else:
            metric_card("Win Rate", "—", "No trades yet")

    st.markdown("---")

    # Open positions table
    if open_pos:
        st.subheader("Open Positions")
        open_df = pd.DataFrame(open_pos)
        display_cols = [c for c in ['strategy', 'entry_date', 'entry_spot',
                                     'days_held', 'config_id'] if c in open_df.columns]
        st.dataframe(open_df[display_cols] if display_cols else open_df,
                     use_container_width=True)
    else:
        st.info("No open positions. Paper trading will open positions when "
                "the deprado18 signal exceeds the entry threshold.")

    # Completed trades table
    if completed:
        st.subheader("Completed Trades")
        comp_df = pd.DataFrame(completed)
        display_cols = [c for c in ['strategy', 'entry_date', 'exit_date',
                                     'exit_reason', 'pnl', 'days_held'] if c in comp_df.columns]
        st.dataframe(comp_df[display_cols] if display_cols else comp_df,
                     use_container_width=True)

    # Daily summaries
    if summaries:
        st.subheader("Daily Activity")
        sum_df = pd.DataFrame(summaries)
        st.dataframe(sum_df.tail(20), use_container_width=True)

    # Configs
    st.subheader("Active Configs")
    if CONFIGS_PATH.exists():
        with open(CONFIGS_PATH) as f:
            configs = json.load(f)
        cfg_df = pd.DataFrame(configs)
        cfg_df = cfg_df.rename(columns={
            'strategy': 'Strategy', 'entry_thresh': 'Entry',
            'exit_thresh': 'Exit', 'max_hold': 'Max Hold',
            'target_dte': 'DTE', 'strike_mode': 'Strike',
        })
        display_cols = [c for c in ['Strategy', 'Entry', 'Exit', 'Max Hold', 'DTE', 'Strike']
                        if c in cfg_df.columns]
        st.dataframe(cfg_df[display_cols], use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page: Options Sweep
# ---------------------------------------------------------------------------
elif page == "Options Sweep":
    st.title("📊 Options Strategy Sweep Results")

    sweep = load_sweep_results()
    if not sweep:
        st.warning("No sweep results found. Run generate_deprado18_trades.py first.")
        st.stop()

    st.caption(f"Date: {sweep.get('date', 'N/A')} | "
               f"Configs tested: {sweep.get('sweep_configs_tested', 0):,} | "
               f"Features: {sweep.get('n_features', 18)}")

    # Top 10 table
    st.subheader("Top 10 Strategies")
    top10 = sweep.get('top_10', [])
    if top10:
        rows = []
        for i, r in enumerate(top10):
            rows.append({
                'Rank': i + 1,
                'Strategy': r.get('strategy', ''),
                'Sharpe': r.get('sharpe', 0),
                'Trades': r.get('n_trades', 0),
                'Win Rate': f"{r.get('win_rate', 0):.0%}",
                'Avg Return': f"{r.get('avg_return', 0):.2%}",
                'Entry': r.get('entry_thresh', 0),
                'Exit': r.get('exit_thresh', 0),
                'Hold': r.get('max_hold', 0),
                'DTE': r.get('target_dte', 0),
                'MC 5%': r.get('mc_sharpe_5pct', 0),
                'MC 50%': r.get('mc_sharpe_50pct', 0),
                'MC 95%': r.get('mc_sharpe_95pct', 0),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Sharpe distribution of all valid configs
    st.subheader("Sharpe Distribution (All Valid Configs)")
    top50 = sweep.get('top_50', [])
    if top50:
        sharpes = [r['sharpe'] for r in top50]
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=sharpes, nbinsx=30,
                                    marker_color='#aa66ff', opacity=0.8))
        fig.update_layout(height=300, template="plotly_dark",
                          xaxis_title="Sharpe Ratio", yaxis_title="Count",
                          margin=dict(l=50, r=20, t=20, b=40))
        st.plotly_chart(fig, use_container_width=True)

    # Historical trades chart — re-run top config backtest for trade details
    st.subheader("Historical Trades")
    if top10:
        import sys
        if str(GME_MODELS_ROOT) not in sys.path:
            sys.path.insert(0, str(GME_MODELS_ROOT))

        selected_rank = st.selectbox("Select config to chart",
                                      [f"#{i+1} — {r.get('strategy','')} (Sharpe {r.get('sharpe',0):.2f}, {r.get('n_trades',0)} trades)"
                                       for i, r in enumerate(top10[:5])],
                                      index=0)
        config_idx = int(selected_rank.split("#")[1].split(" ")[0]) - 1
        cfg = top10[config_idx]

        @st.cache_data(ttl=3600)
        def run_backtest_for_chart(entry_t, exit_t, strategy, max_hold, target_dte,
                                    strike_mode, strike_offset, spread_width):
            # Import the realistic slippage backtest
            sys.path.insert(0, str(DEPRADO_ROOT / "experiments"))
            from generate_deprado18_trades_realistic import (
                pnl_covered_call, pnl_csp, SLIPPAGE,
            )
            from gme.realworld.options_engine import (
                load_options_data, pick_strike,
            )

            sig = load_signal()
            sig_df = sig[['date', 'prediction', 'close']].copy()

            dolt_db = Path("/home/eric/Desktop/github/fetcher/data/dolt_options_data.db")
            index = load_options_data(dolt_db)

            # Manual backtest with realistic slippage P&L
            trades = []
            in_trade = False
            entry = None
            days_held = 0

            for _, row in sig_df.iterrows():
                date, pred, spot = row['date'], row['prediction'], row['close']

                if in_trade:
                    days_held += 1
                    should_exit = (pred <= exit_t) or (days_held >= max_hold)
                    if should_exit:
                        if strategy == "covered_call":
                            call_exit = 0.0
                            c = index.get_contract(date, "C", entry["call_strike"], entry["expiration"])
                            if c is not None:
                                call_exit = c["mid_price"]
                            else:
                                call_exit = max(spot - entry["call_strike"], 0)
                            result = pnl_covered_call(entry["entry_spot"], spot,
                                                      entry["call_mid"], call_exit,
                                                      entry["call_strike"], False)
                        else:
                            put_exit = 0.0
                            p = index.get_contract(date, "P", entry["put_strike"], entry["expiration"])
                            if p is not None:
                                put_exit = p["mid_price"]
                            else:
                                put_exit = max(entry["put_strike"] - spot, 0)
                            result = pnl_csp(entry["entry_spot"], spot,
                                             entry["put_mid"], put_exit,
                                             entry["put_strike"], False)
                        key = "call" if strategy == "covered_call" else "put"
                        trades.append({
                            **result, "entry_date": entry["entry_date"],
                            "exit_date": date, "entry_spot": entry["entry_spot"],
                            "exit_spot": spot, "days_held": days_held,
                            "exit_reason": "signal" if pred <= exit_t else "max_hold",
                            "strike": entry.get(f"{key}_strike"),
                            "expiration": str(entry.get("expiration", ""))[:10],
                            "entry_mid": entry.get(f"{key}_mid"),
                            "entry_bid": entry.get("bid"),
                            "entry_ask": entry.get("ask"),
                            "entry_iv": entry.get("iv"),
                            "entry_delta": entry.get("delta"),
                        })
                        in_trade = False
                        entry = None

                elif pred >= entry_t and date in index.date_set:
                    pc = "C" if strategy == "covered_call" else "P"
                    chain = index.get_chain(date, pc, target_dte)
                    if chain is not None:
                        contract = pick_strike(chain, spot, strike_mode, strike_offset)
                        if contract is not None:
                            key = "call" if strategy == "covered_call" else "put"
                            entry = {
                                f"{key}_strike": contract["strike_price"],
                                f"{key}_mid": contract["mid_price"],
                                "expiration": contract["expiration_date"],
                                "entry_spot": spot, "entry_date": date,
                                "bid": contract.get("bid"),
                                "ask": contract.get("ask"),
                                "iv": contract.get("implied_volatility"),
                                "delta": contract.get("delta"),
                            }
                            in_trade = True
                            days_held = 0
            return trades

        with st.spinner("Running backtest for trade details..."):
            trades = run_backtest_for_chart(
                cfg['entry_thresh'], cfg['exit_thresh'], cfg['strategy'],
                cfg['max_hold'], cfg['target_dte'], cfg['strike_mode'],
                cfg.get('strike_offset', 0), cfg.get('spread_width', 0))

        if trades:
            trades_df = pd.DataFrame(trades)
            trades_df['entry_date'] = pd.to_datetime(trades_df['entry_date'])
            trades_df['exit_date'] = pd.to_datetime(trades_df['exit_date'])

            sig = load_signal()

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

            # Cumulative PnL chart
            trades_df['cum_pnl'] = trades_df['pnl'].cumsum()
            col1, col2 = st.columns(2)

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

            with col2:
                fig_bar = go.Figure()
                fig_bar.add_trace(go.Bar(
                    x=trades_df['entry_date'], y=trades_df['pnl'],
                    name='Trade PnL',
                    marker_color=['rgba(0,255,136,0.6)' if p > 0 else 'rgba(255,68,68,0.6)'
                                  for p in trades_df['pnl']],
                ))
                fig_bar.add_hline(y=0, line_dash='dash', line_color='rgba(255,255,255,0.3)')
                fig_bar.update_layout(title='Per-Trade P&L', height=350,
                                       template='plotly_dark',
                                       margin=dict(l=50, r=20, t=40, b=20))
                st.plotly_chart(fig_bar, use_container_width=True)

            # Trade table
            st.subheader("Trade Details")
            display_cols = [c for c in [
                'entry_date', 'exit_date', 'strike', 'expiration',
                'entry_spot', 'exit_spot', 'entry_mid', 'entry_bid', 'entry_ask',
                'entry_iv', 'entry_delta', 'premium',
                'days_held', 'pnl', 'return_pct', 'exit_reason',
            ] if c in trades_df.columns]
            fmt_df = trades_df[display_cols].copy()
            # Format for readability
            for col in ['entry_spot', 'exit_spot', 'entry_mid', 'entry_bid', 'entry_ask', 'pnl', 'premium']:
                if col in fmt_df.columns:
                    fmt_df[col] = fmt_df[col].apply(lambda x: f"${x:.2f}" if pd.notna(x) else "")
            if 'return_pct' in fmt_df.columns:
                fmt_df['return_pct'] = fmt_df['return_pct'].apply(lambda x: f"{x:+.1%}" if pd.notna(x) else "")
            if 'entry_iv' in fmt_df.columns:
                fmt_df['entry_iv'] = fmt_df['entry_iv'].apply(lambda x: f"{x:.0%}" if pd.notna(x) else "")
            if 'entry_delta' in fmt_df.columns:
                fmt_df['entry_delta'] = fmt_df['entry_delta'].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "")
            if 'strike' in fmt_df.columns:
                fmt_df['strike'] = fmt_df['strike'].apply(lambda x: f"${x:.1f}" if pd.notna(x) else "")
            st.dataframe(fmt_df, use_container_width=True, hide_index=True)
        else:
            st.info("No trades found for this config.")

    st.markdown("---")

    # Strategy type breakdown
    st.subheader("By Strategy Type")
    if top50:
        from collections import Counter
        type_counts = Counter(r['strategy'] for r in top50)
        type_sharpes = {}
        for r in top50:
            type_sharpes.setdefault(r['strategy'], []).append(r['sharpe'])

        type_rows = []
        for strat, count in type_counts.most_common():
            sharpe_list = type_sharpes[strat]
            type_rows.append({
                'Strategy': strat,
                'Count in Top 50': count,
                'Best Sharpe': max(sharpe_list),
                'Avg Sharpe': np.mean(sharpe_list),
            })
        st.dataframe(pd.DataFrame(type_rows), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page: No-Loss Strategy
# ---------------------------------------------------------------------------
elif page == "No-Loss Strategy":
    st.title("🛡️ No-Loss CSP Strategy")
    st.caption("Hold losing trades until profitable or option expiry. "
               "Exploits GME's mean-reverting upward pressure bursts.")

    with st.spinner("Running no-loss backtest (realistic 10% slippage)..."):
        normal_trades, noloss_trades = run_no_loss_backtest()

    if not noloss_trades:
        st.warning("No trades generated.")
        st.stop()

    nl_df = pd.DataFrame(noloss_trades)
    nm_df = pd.DataFrame(normal_trades)
    nl_df['entry_date'] = pd.to_datetime(nl_df['entry_date'])
    nl_df['exit_date'] = pd.to_datetime(nl_df['exit_date'])
    nl_df['cum_pnl'] = nl_df['pnl'].cumsum()
    nm_df['entry_date'] = pd.to_datetime(nm_df['entry_date'])
    nm_df['cum_pnl'] = nm_df['pnl'].cumsum()

    # Comparison metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Normal P&L", f"${nm_df['pnl'].sum():,.0f}",
                     f"{len(nm_df)} trades, {(nm_df['pnl']>0).mean():.0%} WR")
    with col2:
        metric_card("No-Loss P&L", f"${nl_df['pnl'].sum():,.0f}",
                     f"{len(nl_df)} trades, {(nl_df['pnl']>=0).mean():.0%} WR", "#00bbff")
    with col3:
        metric_card("Losses Avoided",
                     f"{(nm_df['pnl']<0).sum() - (nl_df['pnl']<0).sum()}",
                     f"{(nm_df['pnl']<0).sum()} → {(nl_df['pnl']<0).sum()}")
    with col4:
        metric_card("Avg Hold", f"{nl_df['days_held'].mean():.0f}d",
                     f"vs {nm_df['days_held'].mean():.0f}d normal",
                     "#ffcc00")

    st.markdown("---")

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

    st.caption("Yellow dotted lines = trades held beyond 5d (no-loss extensions)")

    # Per-trade P&L bars
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Per-Trade P&L")
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            x=nl_df['entry_date'], y=nl_df['pnl'], name='Trade PnL',
            marker_color=['rgba(0,255,136,0.6)' if p >= 0 else 'rgba(255,68,68,0.6)'
                          for p in nl_df['pnl']],
        ))
        fig_bar.add_hline(y=0, line_dash='dash', line_color='rgba(255,255,255,0.3)')
        fig_bar.update_layout(height=300, template='plotly_dark',
                              margin=dict(l=50, r=20, t=20, b=20))
        st.plotly_chart(fig_bar, use_container_width=True)

    with col2:
        st.subheader("Hold Duration Distribution")
        fig_hold = go.Figure()
        fig_hold.add_trace(go.Histogram(
            x=nl_df['days_held'], nbinsx=20,
            marker_color='#00bbff', opacity=0.8))
        fig_hold.add_vline(x=5, line_dash='dash', line_color='#ffcc00',
                           annotation_text='Normal 5d exit')
        fig_hold.update_layout(height=300, template='plotly_dark',
                               xaxis_title='Days Held',
                               margin=dict(l=50, r=20, t=20, b=20))
        st.plotly_chart(fig_hold, use_container_width=True)

    # Extended holds detail
    st.subheader("Extended Holds (>5 days)")
    extended = nl_df[nl_df['days_held'] > 5].copy()
    if len(extended) > 0:
        display_cols = [c for c in [
            'entry_date', 'exit_date', 'strike', 'expiration',
            'entry_spot', 'exit_spot', 'days_held', 'pnl', 'return_pct', 'exit_reason',
        ] if c in extended.columns]
        fmt = extended[display_cols].copy()
        for col in ['entry_spot', 'exit_spot', 'pnl']:
            if col in fmt.columns:
                fmt[col] = fmt[col].apply(lambda x: f"${x:.2f}" if pd.notna(x) else "")
        if 'return_pct' in fmt.columns:
            fmt['return_pct'] = fmt['return_pct'].apply(lambda x: f"{x:+.1%}" if pd.notna(x) else "")
        if 'strike' in fmt.columns:
            fmt['strike'] = fmt['strike'].apply(lambda x: f"${x:.1f}" if pd.notna(x) else "")
        st.dataframe(fmt, use_container_width=True, hide_index=True)
    else:
        st.info("All trades exited within 5 days.")

    # Full trade table
    st.subheader("All Trades")
    display_cols = [c for c in [
        'entry_date', 'exit_date', 'strike', 'expiration',
        'entry_spot', 'exit_spot', 'entry_mid',
        'days_held', 'pnl', 'return_pct', 'exit_reason',
    ] if c in nl_df.columns]
    fmt_all = nl_df[display_cols].copy()
    for col in ['entry_spot', 'exit_spot', 'entry_mid', 'pnl']:
        if col in fmt_all.columns:
            fmt_all[col] = fmt_all[col].apply(lambda x: f"${x:.2f}" if pd.notna(x) else "")
    if 'return_pct' in fmt_all.columns:
        fmt_all['return_pct'] = fmt_all['return_pct'].apply(lambda x: f"{x:+.1%}" if pd.notna(x) else "")
    if 'strike' in fmt_all.columns:
        fmt_all['strike'] = fmt_all['strike'].apply(lambda x: f"${x:.1f}" if pd.notna(x) else "")
    st.dataframe(fmt_all, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page: Short Strategy
# ---------------------------------------------------------------------------
elif page == "Short Strategy":
    st.title("📉 Short Stock Strategy")
    st.caption("Short GME when deprado18 signal drops below threshold (low signal = elevated risk). "
               "Cover when signal recovers or max hold reached. Stock-only — avoids options slippage.")

    with st.spinner("Running short strategy backtest..."):
        short_results = run_short_strategy_backtest()

    if not short_results:
        st.warning("No short trades generated.")
        st.stop()

    # Config selector
    config_names = list(short_results.keys())
    selected_config = st.selectbox("Select configuration", config_names, index=0)
    trades = short_results[selected_config]
    df_t = pd.DataFrame(trades)
    df_t['entry_date'] = pd.to_datetime(df_t['entry_date'])
    df_t['exit_date'] = pd.to_datetime(df_t['exit_date'])
    df_t['cum_pnl_100sh'] = df_t['pnl_per_100sh'].cumsum()

    # Metrics row
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        metric_card("Trades", str(len(df_t)))
    with col2:
        wins = (df_t['return_pct'] > 0).sum()
        metric_card("Win Rate", f"{wins/len(df_t):.0%}", f"{wins}W / {len(df_t)-wins}L")
    with col3:
        avg_ret = df_t['return_pct'].mean()
        color = '#00ff88' if avg_ret > 0 else '#ff4444'
        metric_card("Avg Return", f"{avg_ret:+.1%}", "per trade", color)
    with col4:
        total = df_t['pnl_per_100sh'].sum()
        color = '#00ff88' if total > 0 else '#ff4444'
        metric_card("Total P&L", f"${total:,.0f}", "per 100 shares", color)
    with col5:
        rets = df_t['return_pct']
        sharpe = rets.mean() / rets.std() * np.sqrt(252/5) if rets.std() > 0 else 0
        metric_card("Sharpe", f"{sharpe:.2f}")

    st.markdown("---")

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

    # Cumulative P&L and per-trade bars
    col1, col2 = st.columns(2)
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

    with col2:
        st.subheader("Per-Trade Return")
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            x=df_t['entry_date'], y=df_t['return_pct'] * 100, name='Return %',
            marker_color=['rgba(0,255,136,0.6)' if r > 0 else 'rgba(255,68,68,0.6)'
                          for r in df_t['return_pct']],
        ))
        fig_bar.add_hline(y=0, line_dash='dash', line_color='rgba(255,255,255,0.3)')
        fig_bar.update_layout(height=350, template='plotly_dark',
                              yaxis_title='Return %',
                              margin=dict(l=50, r=20, t=20, b=20))
        st.plotly_chart(fig_bar, use_container_width=True)

    # All configs comparison table
    st.subheader("All Configurations Comparison")
    comp_rows = []
    for cfg_name, cfg_trades in short_results.items():
        cfg_df = pd.DataFrame(cfg_trades)
        wins = (cfg_df['return_pct'] > 0).sum()
        rets = cfg_df['return_pct']
        sh = rets.mean() / rets.std() * np.sqrt(252/5) if rets.std() > 0 else 0
        comp_rows.append({
            'Config': cfg_name,
            'Trades': len(cfg_df),
            'Win Rate': f"{wins/len(cfg_df):.0%}",
            'Avg Return': f"{rets.mean():+.1%}",
            'Total (100sh)': f"${cfg_df['pnl_per_100sh'].sum():,.0f}",
            'Sharpe': f"{sh:.2f}",
            'Avg Hold': f"{cfg_df['days_held'].mean():.0f}d",
            'Max Loss': f"{rets.min():+.1%}",
        })
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    # Trade details table
    st.subheader("Trade Details")
    display = df_t[['entry_date', 'exit_date', 'entry_spot', 'exit_spot',
                     'return_pct', 'pnl_per_100sh', 'days_held', 'exit_reason']].copy()
    display['entry_spot'] = display['entry_spot'].apply(lambda x: f"${x:.2f}")
    display['exit_spot'] = display['exit_spot'].apply(lambda x: f"${x:.2f}")
    display['return_pct'] = display['return_pct'].apply(lambda x: f"{x:+.1%}")
    display['pnl_per_100sh'] = display['pnl_per_100sh'].apply(lambda x: f"${x:+,.0f}")
    st.dataframe(display, use_container_width=True, hide_index=True)

    st.warning("⚠️ **GME borrow costs not included.** Short selling GME incurs borrow fees "
               "(5-30%+ annualized during high-demand periods). Also exposed to short squeeze risk. "
               "These results assume no borrow cost and perfect execution.")


# ---------------------------------------------------------------------------
# Page: Pruning Curve
# ---------------------------------------------------------------------------
elif page == "Pruning Curve":
    st.title("📉 Feature Pruning Curve")
    st.caption("How does AUC change as we remove features? "
               "Fewer features = less overfitting if the right ones are kept.")

    pruning = load_pruning_results()
    if not pruning:
        st.warning("No pruning results found.")
        st.stop()

    curve = pruning.get('curve', [])
    if curve:
        df_curve = pd.DataFrame(curve)
        df_curve = df_curve.sort_values('n_features')

        # Main chart
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_curve['n_features'], y=df_curve['mean_auc'],
            mode='lines+markers', name='Mean AUC',
            line=dict(color='#00ff88', width=3),
            marker=dict(size=12),
            error_y=dict(type='data', array=df_curve['std_auc'].tolist(),
                         color='#00ff88', thickness=1.5),
        ))

        # Highlight optimal
        best = df_curve.loc[df_curve['mean_auc'].idxmax()]
        fig.add_trace(go.Scatter(
            x=[best['n_features']], y=[best['mean_auc']],
            mode='markers', name=f"Optimal: {best['name']}",
            marker=dict(size=20, color='#ffcc00', symbol='star'),
        ))

        # Baseline reference
        baseline = df_curve[df_curve['name'] == 'baseline_36']
        if len(baseline) > 0:
            fig.add_hline(y=float(baseline['mean_auc'].iloc[0]),
                          line_dash="dash", line_color="#ff4444",
                          annotation_text="Baseline (36f)")

        fig.update_layout(
            height=450, template="plotly_dark",
            xaxis_title="Number of Features",
            yaxis_title="Mean Key AUC (10 seeds)",
            margin=dict(l=50, r=20, t=20, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Table
        st.subheader("Detailed Results")
        display = df_curve[['name', 'n_features', 'mean_auc', 'std_auc',
                            'delta_vs_baseline', 'p_value', 'n_seeds']].copy()
        display.columns = ['Set', 'Features', 'Mean AUC', 'Std', 'vs Baseline', 'p-value', 'Seeds']
        st.dataframe(display, use_container_width=True, hide_index=True)

        st.info(f"**Optimal: {best['name']}** ({int(best['n_features'])} features) — "
                f"AUC {best['mean_auc']:.4f}, "
                f"delta {best['delta_vs_baseline']:+.4f} vs baseline, "
                f"p={best['p_value']:.4f}")


# ---------------------------------------------------------------------------
# Page: Feature Clusters
# ---------------------------------------------------------------------------
elif page == "Feature Clusters":
    st.title("🔬 ONC Feature Clusters")
    st.caption("Optimal Number of Clusters analysis on the 36 gme-models features. "
               "Features split into 2 natural clusters: structural (slow) vs reactive (fast).")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Cluster 0: Structural / Slow")
        st.markdown("FTD pressure, ETF flows, macro correlations, short volume")
        for f in CLUSTER_0:
            selected = "⭐ " if f in TOP_18 else "   "
            st.markdown(f"`{selected}{f}`")

    with col2:
        st.subheader("Cluster 1: Reactive / Fast")
        st.markdown("Returns, volume, momentum, basket dynamics")
        for f in CLUSTER_1:
            selected = "⭐ " if f in TOP_18 else "   "
            st.markdown(f"`{selected}{f}`")

    st.markdown("---")
    st.markdown("⭐ = Selected in top-18 (9 per cluster by MDI)")

    # V2 analysis details
    v2 = load_v2_results()
    if v2:
        analysis = v2.get('analysis', {})
        mp = analysis.get('mp_diagnostics', {})

        st.subheader("Marcenko-Pastur Diagnostics")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            metric_card("σ²", f"{mp.get('sigma_sq', 0):.4f}",
                        "At boundary" if mp.get('sigma_sq', 0) > 0.99 else "Valid",
                        "#ffcc00" if mp.get('sigma_sq', 0) > 0.99 else "#00ff88")
        with col2:
            metric_card("Signal Factors", str(mp.get('n_facts', 0)),
                        f"of {analysis.get('N', 36)}")
        with col3:
            metric_card("λ+", f"{mp.get('lambda_plus', 0):.4f}", "Cutoff eigenvalue")
        with col4:
            metric_card("Condition", f"{mp.get('condition_after', 0):.1f}",
                        f"from {mp.get('condition_before', 0):.0f}")

        st.warning("⚠️ σ² at optimizer boundary — Marcenko-Pastur theory does not cleanly "
                   "fit this data. The ONC clustering and MDI rankings are empirically useful "
                   "but the theoretical denoising claims should be treated with caution.")


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.markdown("**De Prado Pipeline**")
st.sidebar.markdown("ML for Asset Managers methodology applied to GME features. "
                    "18 features selected via ONC clustering + clustered MDI.")
