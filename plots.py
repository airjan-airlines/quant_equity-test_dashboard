import plotly.graph_objects as go
import pandas as pd
import numpy as np

def plot_equity_curve(strategy_equity, baseline_equity):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=strategy_equity.index, y=strategy_equity,
        name='Strategy', line=dict(color='#00ff88', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=baseline_equity.index, y=baseline_equity,
        name='Buy & Hold', line=dict(color='#888888', dash='dot', width=2)
    ))
    fig.update_layout(
        title='Cumulative Equity Curve',
        xaxis_title='Date',
        yaxis_title='Growth Multiplier',
        template='plotly_dark',
        hovermode="x unified",
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig

def plot_drawdown(equity_curve):
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=drawdown.index, y=drawdown,
        fill='tozeroy', fillcolor='rgba(255, 0, 0, 0.3)',
        line=dict(color='red', width=1),
        name='Drawdown'
    ))
    fig.update_layout(
        title='Rolling Drawdown',
        xaxis_title='Date',
        yaxis_title='Drawdown',
        yaxis=dict(tickformat=".1%"),
        template='plotly_dark',
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig

def plot_signal_overlay(df, signals):
    fig = go.Figure()
    # Candlestick chart
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
        name='Price'
    ))
    
    # Adding shapes for signal background bands
    shapes = []
    
    # To optimize shape creation, we find contiguous blocks of signals
    # 1 for long (green), -1 for short (red)
    s = signals.replace(0, np.nan)
    blocks = s.ne(s.shift()).cumsum()
    
    # Iterate through unique blocks
    for block_num, group in signals.groupby(blocks):
        signal_val = group.iloc[0]
        if signal_val != 0:
            color = 'rgba(0, 255, 136, 0.1)' if signal_val == 1 else 'rgba(255, 0, 0, 0.1)'
            start_date = group.index[0]
            end_date = group.index[-1]
            shapes.append(dict(
                type="rect",
                # x-reference is assigned to the x-axis
                xref="x", yref="paper",
                x0=start_date, y0=0,
                x1=end_date, y1=1,
                fillcolor=color,
                layer="below",
                line_width=0,
            ))

    fig.update_layout(
        title='Price & Signal Overlay',
        xaxis_title='Date',
        yaxis_title='Price',
        shapes=shapes,
        xaxis_rangeslider_visible=False,
        template='plotly_dark',
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig

def plot_monte_carlo_paths(sim_df):
    fig = go.Figure()
    n_days = len(sim_df)
    n_paths = len(sim_df.columns)
    
    final_vals = sim_df.iloc[-1].values
    
    # Plotly struggles rendering 1000s of traces with dicts quickly.
    # To reduce size if needed, we cap randomly plotted lines to e.g., 200
    plot_limit = min(n_paths, 300)
    indices = np.random.choice(n_paths, plot_limit, replace=False)
    
    x = list(range(n_days))
    
    # For color matching
    # high -> green, low -> red
    max_val = np.percentile(final_vals, 95)
    min_val = np.percentile(final_vals, 5)
    
    for i in indices:
        y = sim_df.iloc[:, i].values
        final_val = y[-1]
        
        # Simple color scale based on final value
        # norm goes from 0 (red) to 1 (green)
        norm = np.clip((final_val - min_val) / (max_val - min_val) if max_val != min_val else 0.5, 0, 1)
        r = int(255 * (1 - norm))
        g = int(255 * norm)
        
        fig.add_trace(go.Scatter(
            x=x, y=y,
            mode='lines',
            line=dict(color=f'rgba({r}, {g}, 0, 0.07)', width=1),
            showlegend=False,
            hoverinfo='skip'
        ))
        
    # Percentiles
    percentiles = [10, 25, 50, 75, 90]
    colors = ['#ff4444', '#ffaaaa', '#ffffff', '#aaffaa', '#44ff44']
    perc_paths = {p: sim_df.apply(lambda row: np.percentile(row, p), axis=1) for p in percentiles}
    
    for p, color in zip(percentiles, colors):
        fig.add_trace(go.Scatter(
            x=x, y=perc_paths[p],
            mode='lines',
            name=f'{p}th Percentile',
            line=dict(color=color, width=3 if p == 50 else 2),
        ))
        
    # Shade between 10th and 90th
    fig.add_trace(go.Scatter(
        x=x + x[::-1],
        y=list(perc_paths[90]) + list(perc_paths[10])[::-1],
        fill='toself',
        fillcolor='rgba(255, 255, 255, 0.1)',
        line=dict(color='rgba(255,255,255,0)'),
        showlegend=False,
        name='10th-90th Range'
    ))

    fig.update_layout(
        title='Monte Carlo Simulation Paths',
        xaxis_title='Trading Days Forward',
        yaxis_title='Cumulative Multiplier',
        template='plotly_dark',
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig

def plot_mc_histogram(sim_df):
    final_vals = sim_df.iloc[-1].values
    
    fig = go.Figure(data=[go.Histogram(x=final_vals, nbinsx=50, marker_color='#4793f7')])
    
    median_val = np.median(final_vals)
    
    fig.add_vline(x=1.0, line_dash="dash", line_color="orange", annotation_text="Breakeven (1.0)")
    fig.add_vline(x=median_val, line_dash="dot", line_color="green", annotation_text=f"Median ({median_val:.2f})")
    
    fig.update_layout(
        title='Distribution of Final Return Multipliers',
        xaxis_title='Final Multiplier',
        yaxis_title='Count',
        template='plotly_dark',
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig
