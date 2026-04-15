import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

def calculate_metrics(strategy_returns: pd.Series, signals: pd.Series = None) -> dict:
    """
    Computes performance metrics for a given return series.
    Assumes 252 trading days in a year.
    """
    metrics = {}
    
    # 1. Total Return (%)
    cumulative_returns = (1 + strategy_returns).cumprod()
    total_return = cumulative_returns.iloc[-1] - 1
    metrics['Total Return (%)'] = total_return * 100
    
    # 2. Annualized Return (%)
    years = len(strategy_returns) / 252
    if years > 0:
        annualized_return = (1 + total_return) ** (1 / years) - 1
    else:
        annualized_return = 0
    metrics['Annualized Return (%)'] = annualized_return * 100
    
    # 3. Annualized Volatility (%)
    daily_vol = strategy_returns.std()
    annualized_vol = daily_vol * np.sqrt(252)
    metrics['Annualized Volatility (%)'] = annualized_vol * 100
    
    # 4. Sharpe Ratio (assuming 0% risk-free rate for simplicity)
    if daily_vol > 0:
        sharpe_ratio = (strategy_returns.mean() / daily_vol) * np.sqrt(252)
    else:
        sharpe_ratio = 0
    metrics['Sharpe Ratio'] = sharpe_ratio
    
    # 5. Sortino Ratio
    downside_returns = strategy_returns[strategy_returns < 0]
    downside_vol = downside_returns.std()
    if downside_vol > 0:
        sortino_ratio = (strategy_returns.mean() / downside_vol) * np.sqrt(252)
    else:
        sortino_ratio = 0
    metrics['Sortino Ratio'] = sortino_ratio
    
    # 6. Max Drawdown (%)
    running_max = cumulative_returns.cummax()
    drawdown = (cumulative_returns - running_max) / running_max
    max_drawdown = drawdown.min()
    metrics['Max Drawdown (%)'] = max_drawdown * 100
    
    # 7. Calmar Ratio
    if abs(max_drawdown) > 0:
        calmar_ratio = annualized_return / abs(max_drawdown)
    else:
        calmar_ratio = 0
    metrics['Calmar Ratio'] = calmar_ratio
    
    # 8. Win Rate (%) and Number of Trades
    # In continuous holding, a "trade" might be difficult to define.
    # We will define a trade as a continuous block of non-zero signals.
    if signals is not None:
        # Find points where signal changes
        signal_changes = signals.diff().fillna(0)
        # Trades correspond to an entry or flip. 
        # For simplicity, count every non-zero holding period as a trade
        is_in_trade = signals != 0
        trade_blocks = is_in_trade.astype(int).diff().abs() == 1
        num_trades = int(trade_blocks.sum() / 2) # approx entry and exit counts
        metrics['Number of Trades'] = num_trades
        
        # Win rate: standard definition is % of positive daily returns or % of profitable trades
        # Here we use % of positive return days when invested
        invested_returns = strategy_returns[signals.shift(1) != 0]
        if len(invested_returns) > 0:
            win_rate = (invested_returns > 0).mean() * 100
        else:
            win_rate = 0
        metrics['Win Rate (%)'] = win_rate
    else:
        # Fallback for baseline (Buy & Hold)
        metrics['Number of Trades'] = 1
        metrics['Win Rate (%)'] = (strategy_returns > 0).mean() * 100
        
    return metrics

def run_mean_reversion(df: pd.DataFrame, 
                       lookback: int, 
                       entry_z: float, 
                       exit_z: float, 
                       mode: str, 
                       transaction_cost: float) -> tuple:
    """
    mode: 'Price', 'Log-Returns', or 'Residuals'
    Returns: (strategy_returns, signals, equity_curve, baseline_equity, warning_msg, z_scores)
    """
    df = df.copy()
    close = df['Close']
    log_returns = np.log(close / close.shift(1)).fillna(0)
    
    target_series = close
    warning_msg = None
    
    if mode == 'Log-Returns':
        target_series = log_returns
    elif mode == 'Residuals':
        # Fit linear regression over lookback
        x = np.arange(len(close))
        x_series = pd.Series(x, index=close.index)
        
        rolling_mean_y = close.rolling(lookback).mean()
        rolling_mean_x = x_series.rolling(lookback).mean()
        rolling_var_x = x_series.rolling(lookback).var(ddof=0)
        rolling_cov_xy = (pd.Series(x * close.values, index=close.index).rolling(lookback).mean()) - (rolling_mean_x * rolling_mean_y)
        
        beta = rolling_cov_xy / rolling_var_x
        alpha = rolling_mean_y - beta * rolling_mean_x
        trend = alpha + beta * x_series
        residuals = close - trend
        target_series = residuals

    # ADF Test for Stationarity over the entire target series
    try:
        clean_target = target_series.dropna()
        if len(clean_target) > lookback:
            adf_result = adfuller(clean_target)
            p_value = adf_result[1]
            if p_value > 0.05:
                warning_msg = f"ADF p-value = {p_value:.3f} > 0.05. Series may be non-stationary. Mean reversion might struggle."
    except:
        warning_msg = "ADF test failed."
        
    rolling_mean = target_series.rolling(window=lookback).mean()
    rolling_std = target_series.rolling(window=lookback).std()
    
    z_score = (target_series - rolling_mean) / rolling_std
    
    # Generate signals
    signals = pd.Series(0, index=df.index)
    current_pos = 0 # 1 for long, -1 for short
    
    for i in range(len(z_score)):
        z = z_score.iloc[i]
        if pd.isna(z):
            continue
            
        if current_pos == 0:
            if z < -entry_z:
                current_pos = 1
            elif z > entry_z:
                current_pos = -1
        elif current_pos == 1:
            if z >= -exit_z:
                current_pos = 0
        elif current_pos == -1:
            if z <= exit_z:
                current_pos = 0
                
        signals.iloc[i] = current_pos
        
    signal_shifted = signals.shift(1).fillna(0)
    tc_mask = (signals != signal_shifted).astype(int)
    
    strategy_returns = signal_shifted * log_returns - (tc_mask * transaction_cost)
    baseline_returns = log_returns
    
    equity_curve = (1 + strategy_returns).cumprod()
    baseline_equity = (1 + baseline_returns).cumprod()
    
    return strategy_returns, signals, equity_curve, baseline_equity, warning_msg, z_score


def run_momentum(df: pd.DataFrame, 
                 short_ema: int, 
                 long_ema: int, 
                 signal_ema: int, 
                 transaction_cost: float) -> tuple:
    """
    Returns: (strategy_returns, signals, equity_curve, baseline_equity)
    """
    df = df.copy()
    close = df['Close']
    log_returns = np.log(close / close.shift(1)).fillna(0)
    
    sema = close.ewm(span=short_ema, adjust=False).mean()
    lema = close.ewm(span=long_ema, adjust=False).mean()
    
    macd = sema - lema
    signal_line = macd.ewm(span=signal_ema, adjust=False).mean()
    
    # Signal: long (1) when MACD > Signal Line, short (-1) when MACD < Signal Line
    signals = pd.Series(np.where(macd > signal_line, 1, -1), index=df.index)
    # Ensure no signal during warmup
    signals.iloc[:long_ema] = 0
    
    signal_shifted = signals.shift(1).fillna(0)
    tc_mask = (signals != signal_shifted).astype(int)
    
    strategy_returns = signal_shifted * log_returns - (tc_mask * transaction_cost)
    baseline_returns = log_returns
    
    equity_curve = (1 + strategy_returns).cumprod()
    baseline_equity = (1 + baseline_returns).cumprod()
    
    return strategy_returns, signals, equity_curve, baseline_equity
