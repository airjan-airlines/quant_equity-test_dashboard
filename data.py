import yfinance as yf
import pandas as pd
import streamlit as st

def fetch_data(ticker: str, start_date, end_date) -> pd.DataFrame:
    """
    Fetches historical OHLCV data for a given ticker and date range using yfinance.
    """
    try:
        df = yf.download(ticker, start=start_date, end=end_date, interval="1d", progress=False)
        if df.empty:
            st.error(f"No data found for {ticker} in the selected date range.")
            return pd.DataFrame()
        
        # yfinance sometimes returns MultiIndex columns if multiple tickers are passed or due to API changes.
        # Ensure we have simple columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        # Ensure 'Close' exists
        if 'Close' not in df.columns:
            st.error(f"Missing 'Close' price data for {ticker}.")
            return pd.DataFrame()
            
        return df.dropna()
    except Exception as e:
        st.error(f"Error fetching data for {ticker}: {str(e)}")
        return pd.DataFrame()
