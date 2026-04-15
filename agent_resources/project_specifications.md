Build a fully functional quantitative trading dashboard using Streamlit for the UI, yfinance for real market data, and Plotly(or any plot software) for all charts. No external backtesting libraries — implement all strategy logic from scratch.

App Structure
Use st.sidebar for all controls. The main panel renders results in three collapsible sections that populate sequentially as the user works through the workflow. Use st.session_state to persist results across rerenders.

Sidebar Controls
Section 1 — Data

Ticker input (text field, default: SPY)
Date range: start date and end date pickers (default: 5 years back to today)
Allow user to choose a stock or ETF
Make the data daily for now
A "Fetch Data" button that downloads OHLCV data via yfinance and stores it in st.session_state
Show a small success/error status message after fetch

Section 2 — Strategy

Strategy selector: selectbox with options: Mean Reversion (Z-Score), Momentum (EMA Crossover)
Conditionally render parameters based on selected strategy:

Mean Reversion: lookback window (int slider, 5–200, default 30), entry z-score threshold (float slider, 0.5–3.0, default 1.5), exit z-score (float slider, 0.0–1.5, default 0.5)
Momentum: short EMA period (int slider, 5–50, default 12), long EMA period (int slider, 20–200, default 50), signal line EMA (int slider, 3–20, default 9)


"Run Backtest" button

Section 3 — Monte Carlo

Number of simulation paths (int slider, 50–2000, default 500)
Projection horizon in trading days (int slider, 21–504, default 252)
"Run Monte Carlo" button
Show various statistics and charts related to the Monte Carlo simulation, as well as individual paths in low opacity (to look cool)
Please allow a selection mechanism for simple, block, and parametric bootstrap.

Strategy Implementation (pure Python/NumPy/Pandas)
Mean Reversion (Z-Score)

Compute rolling mean and rolling std of closing price over the lookback window
Z-score = (price - rolling_mean) / rolling_std
Signal: go long (1) when z-score < -entry_threshold, exit (0) when z-score crosses above -exit_threshold
Short signal (-1) when z-score > +entry_threshold, exit when z-score crosses below +exit_threshold
Strategy returns = signal (lagged by 1 day) * daily log returns

For Mean Reversion, trade the z-score of log-returns rather than raw price, OR detrend the price first by computing residuals from a linear regression over the lookback window before computing the z-score. Add an optional ADF (Augmented Dickey-Fuller) stationarity test using statsmodels and display the p-value as a warning if the series is likely non-stationary. (BEST: ALLOW USER TO CHOOSE PRICE, log-returns, or linear regression detrending)

Momentum (EMA Crossover)

Compute short EMA and long EMA of closing price
MACD line = short EMA - long EMA
Signal line = EMA of MACD line over signal period
Signal: long (1) when MACD crosses above signal line, flat/short (-1) when MACD crosses below
Strategy returns = signal (lagged by 1 day) * daily log returns

For both strategies:

Apply a 0.001 (0.1%) round-trip transaction cost on every signal change by defult, allow changing the cost in the sidebar
Compute cumulative equity curve from strategy returns
Compute benchmark buy-and-hold equity curve


Backtest Results Panel
After "Run Backtest" is clicked, render in the main panel:
Chart 1 — Equity Curves (Plotly line chart)

Strategy equity curve vs. Buy & Hold benchmark
Two y-axes if needed; clean legend; dark theme

Chart 2 — Drawdown (Plotly area chart)

Rolling drawdown of the strategy equity curve, filled red below zero

Chart 3 — Signal Overlay (Plotly candlestick or line chart)

Price with colored background bands showing long (green, alpha 0.1) and short (red, alpha 0.1) periods

Stats Table (use st.metric or a styled st.dataframe):

Total Return (%), Annualized Return (%), Annualized Volatility (%), Sharpe Ratio, Sortino Ratio, Max Drawdown (%), Calmar Ratio, Win Rate (%), Number of Trades

Compute all stats from the raw return series — no external libraries.

Monte Carlo Panel
After "Run Monte Carlo" is clicked:
Method: Bootstrap resampling — randomly resample blocks of 20 consecutive daily returns (block bootstrap) from the backtest return series, with replacement, to generate N paths of length = projection horizon. (REPLACE WITH CHOOSING ALGORITHM)
Chart — Monte Carlo Paths (Plotly):
Plot all N paths as thin lines with opacity 0.07, color-mapped by final value (green = high, red = low)
Overlay bold lines for 10th, 25th, 50th, 75th, 90th percentile paths
Shade the band between 10th and 90th percentile
X-axis = trading days forward; Y-axis = cumulative return multiplier (1.0 = starting capital)

Stats below the chart (use st.columns):

Median Final Return, Mean Final Return, Probability of Profit (path ends > 1.0), 5th Percentile Outcome, 95th Percentile Outcome, Probability of >20% Drawdown within horizon

Histogram (Plotly):

Distribution of final path values with a vertical line at 1.0 (breakeven) and at median


Styling & UX

Use st.set_page_config(layout="wide", page_title="Quant Dashboard")
Apply Plotly plotly_dark template to all charts
Use st.spinner() around data fetch, backtest, and Monte Carlo computation
Add st.expander sections for results so the page stays clean
If data hasn't been fetched yet, show a placeholder message in the main panel
If backtest hasn't been run yet, disable or hide the Monte Carlo section
Handle edge cases: ticker not found, date range too short (<100 bars), EMA periods where short >= long