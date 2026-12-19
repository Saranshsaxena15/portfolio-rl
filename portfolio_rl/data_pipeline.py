"""Leakage-aware data loading and panel construction."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from config import (
    CAP_WEIGHT_PROXY,
    NIFTY_RESEARCH_UNIVERSE,
    RAW_DATA_DIR,
    RESULTS_DIR,
    ExperimentConfig,
)


OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.copy()
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[~df.index.isna()]
    cols = [c for c in OHLCV if c in df.columns]
    df = df[cols]
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["Close"]).sort_index()


def _download_one(ticker: str, start: str, end: str) -> pd.DataFrame | None:
    try:
        import yfinance as yf
    except ImportError:
        return None
    try:
        cache_dir = RESULTS_DIR / "yfinance_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(yf, "set_tz_cache_location"):
            yf.set_tz_cache_location(str(cache_dir))
        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    return clean_ohlcv(df)


def load_price_data(
    tickers: Iterable[str],
    cfg: ExperimentConfig,
    cache_dir: Path = RAW_DATA_DIR,
    allow_download: bool = False,
) -> dict[str, pd.DataFrame]:
    """Load OHLCV data.

    Cached files are preferred. Network downloading is optional because a paper
    pipeline should be exactly reproducible from a frozen data snapshot.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        safe = ticker.replace("/", "_").replace("^", "_")
        path = cache_dir / f"{safe}.csv"
        df = None
        if path.exists():
            df = clean_ohlcv(pd.read_csv(path, index_col=0, parse_dates=True))
        elif allow_download:
            df = _download_one(ticker, cfg.start, cfg.end)
            if df is not None and not df.empty:
                df.to_csv(path)
        if df is None or df.empty:
            continue
        df = df.loc[(df.index >= cfg.start) & (df.index < cfg.end)]
        if len(df) > 30:
            out[ticker] = df
    return out


def build_panel(price_data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    closes = pd.DataFrame({t: df["Close"] for t, df in price_data.items()}).sort_index()
    closes = closes.dropna(axis=0, how="any")
    returns = closes.pct_change().dropna()
    closes = closes.loc[returns.index]
    volumes = pd.DataFrame(
        {t: df["Volume"] for t, df in price_data.items() if "Volume" in df.columns}
    ).reindex(returns.index)
    if set(volumes.columns) != set(closes.columns):
        volumes = pd.DataFrame(0.0, index=returns.index, columns=closes.columns)
    else:
        volumes = volumes.reindex(columns=closes.columns).fillna(0.0)
    return {"close": closes, "returns": returns, "volume": volumes}


def cap_weight_vector(tickers: list[str]) -> pd.Series:
    missing = [t for t in tickers if t not in CAP_WEIGHT_PROXY]
    remaining = max(0.0, 1.0 - sum(CAP_WEIGHT_PROXY.get(t, 0.0) for t in tickers))
    default = remaining / max(len(missing), 1)
    weights = pd.Series({t: CAP_WEIGHT_PROXY.get(t, default) for t in tickers}, dtype=float)
    weights = weights.clip(lower=0)
    return weights / weights.sum()


def load_market_index_returns(
    cfg: ExperimentConfig,
    allow_download: bool = False,
) -> pd.Series | None:
    data = load_price_data(
        [cfg.market_index_ticker],
        cfg,
        cache_dir=RAW_DATA_DIR,
        allow_download=allow_download,
    )
    if cfg.market_index_ticker not in data:
        return None
    close = data[cfg.market_index_ticker]["Close"]
    return close.pct_change().dropna().rename("NIFTY50_Index")


def write_data_manifest(tickers: list[str], cfg: ExperimentConfig) -> None:
    manifest = {
        "universe": tickers,
        "data_start": cfg.start,
        "data_end_exclusive": cfg.end,
        "survivorship_note": (
            "The equity universe is a static research universe from available cached "
            "Yahoo/NSE tickers. Point-in-time NIFTY constituent history is not "
            "available in this repository; real ^NSEI index returns are used as a "
            "separate benchmark when cached/downloaded."
        ),
        "costs": {
            "transaction_cost_bps": cfg.costs.transaction_cost_bps,
            "slippage_bps": cfg.costs.slippage_bps,
            "brokerage_bps": cfg.costs.brokerage_bps,
        },
    }
    path = RESULTS_DIR / "data_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def default_universe(n_tickers: int | None = None) -> list[str]:
    tickers = list(dict.fromkeys(NIFTY_RESEARCH_UNIVERSE))
    return tickers if n_tickers is None else tickers[:n_tickers]
