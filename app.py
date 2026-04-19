import streamlit as st
import datetime
import pandas as pd
import numpy as np

from data import fetch_data
from strategies import run_mean_reversion, run_momentum, calculate_metrics
from monte_carlo import run_monte_carlo
from plots import (plot_equity_curve, plot_drawdown, plot_signal_overlay, 
                   plot_monte_carlo_paths, plot_mc_histogram)

# Basic Page Config
st.set_page_config(layout="wide", page_title="Equities Backtest Dashboard")

# Initialize Session State Variables
if "data" not in st.session_state:
    st.session_state.data = None
if "strategy_returns" not in st.session_state:
    st.session_state.strategy_returns = None
if "signals" not in st.session_state:
    st.session_state.signals = None
if "baseline_equity" not in st.session_state:
    st.session_state.baseline_equity = None
if "equity_curve" not in st.session_state:
    st.session_state.equity_curve = None
if "mc_paths" not in st.session_state:
    st.session_state.mc_paths = None

# Sidebar Controls
st.sidebar.title("Configuration")

# Section 1 - Data
st.sidebar.header("Section 1: Data")
ticker = st.sidebar.text_input("Ticker", value="SPY")

today = datetime.date.today()
default_start = today - datetime.timedelta(days=5*365)
start_date = st.sidebar.date_input("Start Date", value=default_start)
end_date = st.sidebar.date_input("End Date", value=today)

if st.sidebar.button("Fetch Data"):
    with st.spinner(f"Fetching data for {ticker}..."):
        df = fetch_data(ticker, start_date, end_date)
        if not df.empty:
            st.session_state.data = df
            # Reset dependent states
            st.session_state.strategy_returns = None
            st.session_state.signals = None
            st.session_state.mc_paths = None
            st.sidebar.success(f"Successfully fetched {len(df)} days of data.")
        else:
            st.sidebar.error("Data fetch failed or returned empty.")

# Section 2 - Strategy
st.sidebar.header("Section 2: Strategy")
strategy = st.sidebar.selectbox("Select Strategy", ["Mean Reversion (Z-Score)", "Momentum (EMA Crossover)"])

tc = st.sidebar.number_input("Transaction Cost (%)", min_value=0.0, max_value=5.0, value=0.1, step=0.01) / 100

if strategy == "Mean Reversion (Z-Score)":
    mr_mode = st.sidebar.selectbox("Signal Target", ["Price", "Log-Returns", "Residuals (Detrended)"])
    lookback = st.sidebar.slider("Lookback Window", min_value=5, max_value=200, value=30)
    entry_z = st.sidebar.slider("Entry Z-Score", min_value=0.5, max_value=3.0, value=1.5, step=0.1)
    exit_z = st.sidebar.slider("Exit Z-Score", min_value=0.0, max_value=1.5, value=0.5, step=0.1)
elif strategy == "Momentum (EMA Crossover)":
    short_ema = st.sidebar.slider("Short EMA Period", min_value=5, max_value=50, value=12)
    long_ema = st.sidebar.slider("Long EMA Period", min_value=20, max_value=200, value=50)
    signal_ema = st.sidebar.slider("Signal Line EMA", min_value=3, max_value=20, value=9)

run_backtest = st.sidebar.button("Run Backtest")
if run_backtest:
    if st.session_state.data is not None:
        df = st.session_state.data
        if len(df) < 100:
            st.sidebar.error("Date range is too short (<100 bars) for meaningful analysis.")
        elif strategy == "Momentum (EMA Crossover)" and short_ema >= long_ema:
            st.sidebar.error("Short EMA must be strictly less than Long EMA.")
        else:
            with st.spinner("Running strategy backtest..."):
                warning_msg = None
                if strategy == "Mean Reversion (Z-Score)":
                    mode_map = {"Price": "Price", "Log-Returns": "Log-Returns", "Residuals (Detrended)": "Residuals"}
                    s_ret, sigs, eq_curve, b_eq, warning_msg, _ = run_mean_reversion(
                        df, lookback, entry_z, exit_z, mode_map[mr_mode], tc
                    )
                else:
                    s_ret, sigs, eq_curve, b_eq = run_momentum(df, short_ema, long_ema, signal_ema, tc)
                
                st.session_state.strategy_returns = s_ret
                st.session_state.signals = sigs
                st.session_state.equity_curve = eq_curve
                st.session_state.baseline_equity = b_eq
                
                if warning_msg:
                    st.warning(warning_msg)
    else:
        st.sidebar.error("Please fetch data first.")

# Section 3 - Monte Carlo
st.sidebar.header("Section 3:  Monte Carlo")
if st.session_state.strategy_returns is not None:
    mc_paths = st.sidebar.slider("Number of Simulation Paths", 50, 2000, 500)
    mc_horizon = st.sidebar.slider("Projection Horizon (days)", 21, 504, 252)
    mc_method = st.sidebar.selectbox("Resampling Method", ["Block Bootstrap", "Simple Bootstrap", "Parametric (Normal)"])
    
    if st.sidebar.button("Run Monte Carlo"):
        with st.spinner("Running Monte Carlo Simulations..."):
            sim_df, mc_metrics, mc_metrics_df = run_monte_carlo(st.session_state.strategy_returns, mc_paths, mc_horizon, mc_method)
            st.session_state.mc_paths = sim_df
            st.session_state.mc_metrics = mc_metrics
            st.session_state.mc_metrics_df = mc_metrics_df
else:
    st.sidebar.caption("Run a backtest first to unlock Monte Carlo analysis.")


# Main Panel UI
st.title("Quantitative Trading Dashboard")

if st.session_state.data is None:
    st.info("Please start by fetching data in the sidebar.")
else:
    # 1. Expanders for Backtest Results
    if st.session_state.strategy_returns is not None:
        st.header("Backtest Results")
        
        # Calculate Stats
        baseline_ret = np.log(st.session_state.data['Close'] / st.session_state.data['Close'].shift(1)).fillna(0)
        strat_metrics = calculate_metrics(st.session_state.strategy_returns, st.session_state.signals)
        base_metrics = calculate_metrics(baseline_ret)
        
        # Build Stats Table
        metrics_df = pd.DataFrame([strat_metrics, base_metrics], index=['Strategy', 'Buy & Hold']).T
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Performance Metrics")
            st.dataframe(metrics_df.style.format("{:.2f}"))
            
        with col2:
            st.plotly_chart(plot_equity_curve(st.session_state.equity_curve, st.session_state.baseline_equity), use_container_width=True)
        
        with st.expander("Additional Charts (Drawdown & Signal Overlay)"):
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(plot_drawdown(st.session_state.equity_curve), use_container_width=True)
            with c2:
                st.plotly_chart(plot_signal_overlay(st.session_state.data, st.session_state.signals), use_container_width=True)

    # 2. Expanders for Monte Carlo
    if st.session_state.mc_paths is not None:
        st.markdown("---")
        st.header("Monte Carlo Analysis")
        
        c1, c2 = st.columns([2, 1])
        with c1:
            st.plotly_chart(plot_monte_carlo_paths(st.session_state.mc_paths), use_container_width=True)
        with c2:
            st.plotly_chart(plot_mc_histogram(st.session_state.mc_paths), use_container_width=True)
            
        st.subheader("Simulation Distribution Statistics")
        m = st.session_state.mc_metrics
        st.dataframe(st.session_state.mc_metrics_df.style.format("{:.2f}"))
        
        st.markdown("**Path Probabilities**")
        mc_col1, mc_col2, mc_col3, mc_col4 = st.columns(4)
        mc_col1.metric("Median Return", f"{m['Median Final Return']:.2f}x")
        mc_col2.metric("Mean Return", f"{m['Mean Final Return']:.2f}x")
        mc_col3.metric("Prob. of Profit", f"{m['Probability of Profit (%)']:.1f}%")
        mc_col4.metric("Prob. >20% Drawdown", f"{m['Prob >20% Drawdown (%)']:.1f}%")
