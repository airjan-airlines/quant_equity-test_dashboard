import numpy as np
import pandas as pd
from scipy import stats

def run_monte_carlo(returns: pd.Series, n_paths, horizon, method, block_size=20) -> tuple:
    """
    Returns: (sim_paths DataFrame, metrics dict)
    sim_paths shape: (horizon, n_paths)
    """
    returns_array = returns.values
    n = len(returns_array)
    
    simulations = np.zeros((horizon, n_paths))
    
    if method == "Parametric (Normal)":
        mu = np.mean(returns_array)
        sigma = np.std(returns_array)
        simulations = np.random.normal(mu, sigma, size=(horizon, n_paths))
        
    elif method == "Simple Bootstrap":
        simulations = np.random.choice(returns_array, size=(horizon, n_paths), replace=True)
        
    elif method == "Block Bootstrap":
        # Block bootstrap to preserve autocorrelation
        for p in range(n_paths):
            path = []
            while len(path) < horizon:
                start_idx = np.random.randint(0, n - block_size + 1)
                block = returns_array[start_idx:start_idx + block_size]
                path.extend(block)
            simulations[:, p] = path[:horizon]
            
    # Calculate cumulative paths (multiplier base 1.0)
    cumulative_paths = np.cumprod(1 + simulations, axis=0)
    
    # Base metrics from final values
    final_values = cumulative_paths[-1, :]
    
    # Calculate rolling maximum per path for drawdown calculation
    running_max = np.maximum.accumulate(cumulative_paths, axis=0)
    drawdowns = (cumulative_paths - running_max) / running_max
    max_drawdowns = np.min(drawdowns, axis=0)
    
    # Calculate strategy metrics across all paths
    total_returns = final_values - 1
    years = horizon / 252.0
    annualized_returns = (1 + total_returns) ** (1 / years) - 1 if years > 0 else np.zeros_like(total_returns)
    
    daily_vols = np.std(simulations, axis=0)
    annualized_vols = daily_vols * np.sqrt(252)
    
    sharpe_ratios = np.where(daily_vols > 0, (np.mean(simulations, axis=0) / daily_vols) * np.sqrt(252), 0)
    
    # Sortino ratio computation
    # calculate downside standard deviation ignoring positive returns
    downside_sims = np.where(simulations < 0, simulations, np.nan)
    downside_vols = np.nanstd(downside_sims, axis=0)
    sortino_ratios = np.where(downside_vols > 0, (np.mean(simulations, axis=0) / downside_vols) * np.sqrt(252), 0)
    
    calmar_ratios = np.where(np.abs(max_drawdowns) > 0, annualized_returns / np.abs(max_drawdowns), 0)
    
    # Build dictionary of all metrics arrays
    metric_arrays = {
        'Total Return (%)': total_returns * 100,
        'Annualized Return (%)': annualized_returns * 100,
        'Annualized Volatility (%)': annualized_vols * 100,
        'Sharpe Ratio': sharpe_ratios,
        'Sortino Ratio': sortino_ratios,
        'Max Drawdown (%)': max_drawdowns * 100,
        'Calmar Ratio': calmar_ratios
    }
    
    # Create descriptive summary dataframe for the metrics
    summary_data = {}
    for name, arr in metric_arrays.items():
        summary_data[name] = {
            'Mean': np.nanmean(arr),
            'Median': np.nanmedian(arr),
            '5th Percentile': np.nanpercentile(arr, 5),
            '95th Percentile': np.nanpercentile(arr, 95)
        }
    
    mc_metrics_df = pd.DataFrame(summary_data).T
    
    # Additional raw probability metrics
    metrics = {
        'Median Final Return': np.median(final_values),
        'Mean Final Return': np.mean(final_values),
        'Probability of Profit (%)': np.mean(final_values > 1.0) * 100,
        'Prob >20% Drawdown (%)': np.mean(max_drawdowns < -0.20) * 100
    }
    
    sim_df = pd.DataFrame(cumulative_paths)
    origin = pd.DataFrame([np.ones(n_paths)], columns=sim_df.columns)
    sim_df = pd.concat([origin, sim_df], ignore_index=True)
    
    return sim_df, metrics, mc_metrics_df
