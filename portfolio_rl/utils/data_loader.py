"""
data_loader.py — Data pipeline for 50-stock NIFTY universe.

Fixes:
  - MultiIndex flattening from yfinance
  - Numeric coercion for string-contaminated CSVs
  - gymnasium instead of gym
"""
import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ── 50 diversified NIFTY stocks across 10 sectors ───────────────────────────
NIFTY50_TICKERS = [
    # IT (5) — high beta, rate sensitive, crashes in rate hikes
    "TCS.NS","INFY.NS","WIPRO.NS","HCLTECH.NS","TECHM.NS",
    # Banking (8) — rate sensitive, NPA risk
    "HDFCBANK.NS","ICICIBANK.NS","KOTAKBANK.NS","SBIN.NS",
    "AXISBANK.NS","BAJFINANCE.NS","BAJAJFINSV.NS","INDUSINDBK.NS",
    # FMCG (6) — defensive, holds in bear markets
    "HINDUNILVR.NS","ITC.NS","NESTLEIND.NS","DABUR.NS","MARICO.NS","BRITANNIA.NS",
    # Pharma (5) — defensive + COVID winner
    "SUNPHARMA.NS","DRREDDY.NS","CIPLA.NS","DIVISLAB.NS","APOLLOHOSP.NS",
    # Auto (5) — cyclical, lockdown hit
    "MARUTI.NS","TATAMOTORS.NS","M&M.NS","BAJAJ-AUTO.NS","EICHERMOT.NS",
    # Energy & Oil (4) — commodity cycle
    "RELIANCE.NS","ONGC.NS","BPCL.NS","IOC.NS",
    # Metals (4) — highly cyclical
    "TATASTEEL.NS","HINDALCO.NS","JSWSTEEL.NS","COALINDIA.NS",
    # Telecom (3)
    "BHARTIARTL.NS","IDEA.NS","INDUSTOWER.NS",
    # Consumer & Retail (5)
    "TITAN.NS","ASIANPAINT.NS","PIDILITIND.NS","HAVELLS.NS","VOLTAS.NS",
    # Infra & Capital Goods (5)
    "LT.NS","ADANIPORTS.NS","ULTRACEMCO.NS","SIEMENS.NS","ABB.NS",
]

SP500_TICKERS = [
    "AAPL","MSFT","GOOGL","AMZN","NVDA","META","TSLA","BRK-B","UNH","XOM",
    "JNJ","JPM","V","PG","MA","HD","CVX","MRK","ABBV","PEP",
    "KO","WMT","DIS","NFLX","INTC","AMD","CRM","ORCL","QCOM","BA",
    "CAT","GE","MMM","HON","LMT","GS","MS","BAC","C","WFC",
    "AXP","BLK","USB","PNC","SCHW","NEE","DUK","SO","AEP","EXC",
]

# Sector mapping for NIFTY50 (used by regime detector)
NIFTY_SECTORS = {
    "TCS.NS":"IT","INFY.NS":"IT","WIPRO.NS":"IT","HCLTECH.NS":"IT","TECHM.NS":"IT",
    "HDFCBANK.NS":"Banking","ICICIBANK.NS":"Banking","KOTAKBANK.NS":"Banking",
    "SBIN.NS":"Banking","AXISBANK.NS":"Banking","BAJFINANCE.NS":"Banking",
    "BAJAJFINSV.NS":"Banking","INDUSINDBK.NS":"Banking",
    "HINDUNILVR.NS":"FMCG","ITC.NS":"FMCG","NESTLEIND.NS":"FMCG",
    "DABUR.NS":"FMCG","MARICO.NS":"FMCG","BRITANNIA.NS":"FMCG",
    "SUNPHARMA.NS":"Pharma","DRREDDY.NS":"Pharma","CIPLA.NS":"Pharma",
    "DIVISLAB.NS":"Pharma","APOLLOHOSP.NS":"Pharma",
    "MARUTI.NS":"Auto","TATAMOTORS.NS":"Auto","M&M.NS":"Auto",
    "BAJAJ-AUTO.NS":"Auto","EICHERMOT.NS":"Auto",
    "RELIANCE.NS":"Energy","ONGC.NS":"Energy","BPCL.NS":"Energy","IOC.NS":"Energy",
    "TATASTEEL.NS":"Metals","HINDALCO.NS":"Metals","JSWSTEEL.NS":"Metals","COALINDIA.NS":"Metals",
    "BHARTIARTL.NS":"Telecom","IDEA.NS":"Telecom","INDUSTOWER.NS":"Telecom",
    "TITAN.NS":"Consumer","ASIANPAINT.NS":"Consumer","PIDILITIND.NS":"Consumer",
    "HAVELLS.NS":"Consumer","VOLTAS.NS":"Consumer",
    "LT.NS":"Infra","ADANIPORTS.NS":"Infra","ULTRACEMCO.NS":"Infra",
    "SIEMENS.NS":"Infra","ABB.NS":"Infra",
}


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    valid = []
    for idx in df.index:
        try:
            pd.Timestamp(idx)
            valid.append(True)
        except Exception:
            valid.append(False)
    df = df[valid].copy()
    df.index = pd.to_datetime(df.index)
    ohlcv = ["Open","High","Low","Close","Volume"]
    df = df[[c for c in ohlcv if c in df.columns]].copy()
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna()


def download_data(tickers, start="2015-01-01", end="2026-01-01",
                  cache_dir="data/raw"):
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("pip install yfinance")
    os.makedirs(cache_dir, exist_ok=True)
    stock_data = {}
    for ticker in tickers:
        safe = ticker.replace("/","_").replace("^","_")
        cache_path = os.path.join(cache_dir, f"{safe}.csv")
        if os.path.exists(cache_path):
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True, header=0)
            df = _clean_df(df)
            if df.empty:
                os.remove(cache_path)
            else:
                print(f"  Loaded from cache: {ticker}  ({len(df)} rows)")
                stock_data[ticker] = df
                continue
        try:
            df = yf.download(ticker, start=start, end=end,
                             progress=False, auto_adjust=True)
            if df.empty:
                print(f"  WARNING: no data for {ticker}")
                continue
            df_save = df.copy()
            if isinstance(df_save.columns, pd.MultiIndex):
                df_save.columns = df_save.columns.get_level_values(0)
            df_save.to_csv(cache_path)
            df = _clean_df(df)
            if df.empty:
                continue
            print(f"  Downloaded: {ticker}  ({len(df)} rows)")
            stock_data[ticker] = df
        except Exception as e:
            print(f"  ERROR {ticker}: {e}")
    return stock_data


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out   = df.copy()
    close = df["Close"].astype(float)
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    out["RSI"] = 100 - 100/(1 + gain/(loss+1e-9))
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"]        = ema12 - ema26
    out["MACD_signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    out["BB_width"] = (4*std20)/(sma20+1e-9)
    out["Mom5"]     = close.pct_change(5)
    out["Mom20"]    = close.pct_change(20)
    out["Vol20"]    = close.pct_change().rolling(20).std()
    return out


def build_panel(stock_data: dict) -> dict:
    close_dict, features_dict = {}, {}
    for ticker, df in stock_data.items():
        df_feat = compute_technical_indicators(df)
        close_dict[ticker]    = df_feat["Close"]
        features_dict[ticker] = df_feat
    close_df   = pd.DataFrame(close_dict).dropna()
    returns_df = np.log(close_df/close_df.shift(1)).dropna()
    common     = returns_df.index
    for t in features_dict:
        features_dict[t] = features_dict[t].reindex(common)
    return {"close": close_df.loc[common], "returns": returns_df,
            "features": features_dict}


def split_data(panel, train_end="2019-12-31", val_end="2020-09-30"):
    def _sl(p, s, e):
        idx  = p["returns"].index
        mask = (idx >= s) & (idx <= e)
        d    = idx[mask]
        return {"close": p["close"].loc[d], "returns": p["returns"].loc[d],
                "features": {t: p["features"][t].loc[d] for t in p["features"]}}
    start = panel["returns"].index.min()
    return (
        _sl(panel, start, train_end),
        _sl(panel, pd.Timestamp(train_end)+pd.Timedelta(days=1), val_end),
        _sl(panel, pd.Timestamp(val_end)+pd.Timedelta(days=1),
            panel["returns"].index.max()),
    )


def normalize_features(features_dict, tickers):
    feat_cols = ["Close","RSI","MACD","MACD_signal","BB_width","Mom5","Mom20","Vol20"]
    arrays = []
    for t in tickers:
        df = features_dict[t][feat_cols].copy()
        df = (df - df.mean())/(df.std()+1e-9)
        arrays.append(df.fillna(0).values)
    return np.stack(arrays, axis=1)   # [T, N, F]


def compute_rolling_correlation(returns_df, window=20):
    T, N = returns_df.shape
    corr = np.zeros((T, N, N))
    arr  = returns_df.values
    for t in range(T):
        w = arr[max(0,t-window):t] if t >= window else arr[:max(1,t)]
        c = np.corrcoef(w.T) if len(w) > 1 else np.eye(N)
        corr[t] = np.nan_to_num(c)
    return corr


def compute_market_volatility(returns_df, window=20):
    mkt = returns_df.mean(axis=1)
    return mkt.rolling(window).std().fillna(mkt.std()).values
