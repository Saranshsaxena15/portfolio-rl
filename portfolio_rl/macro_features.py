"""Causal macro and market-regime proxy features."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import MACRO_PROXY_TICKERS, RAW_DATA_DIR, ExperimentConfig
from data_pipeline import load_price_data


def load_macro_proxy_prices(
    cfg: ExperimentConfig,
    allow_download: bool = False,
) -> pd.DataFrame:
    data = load_price_data(
        list(MACRO_PROXY_TICKERS.values()),
        cfg,
        cache_dir=RAW_DATA_DIR,
        allow_download=allow_download,
    )
    series = {}
    inv = {v: k for k, v in MACRO_PROXY_TICKERS.items()}
    for ticker, frame in data.items():
        name = inv.get(ticker, ticker.replace("^", "").replace("=", "_"))
        if "Close" in frame:
            series[name] = frame["Close"]
    if not series:
        return pd.DataFrame()
    return pd.DataFrame(series).sort_index()


def build_macro_state_features(
    macro_close: pd.DataFrame,
    target_index: pd.Index,
) -> pd.DataFrame:
    """Build lagged macro features aligned to Indian equity dates.

    All macro features are shifted by one row after alignment. This conservative
    lag avoids timezone look-ahead from US/global instruments whose same-date
    close may occur after Indian market close.
    """
    if macro_close.empty:
        return pd.DataFrame(index=target_index)
    aligned = macro_close.reindex(pd.DatetimeIndex(target_index).union(macro_close.index)).sort_index().ffill()
    aligned = aligned.reindex(target_index).ffill()
    ret = aligned.pct_change()
    features = pd.DataFrame(index=aligned.index)

    for col in aligned.columns:
        level = aligned[col]
        r = ret[col]
        features[f"macro_{col}_ret_1"] = r
        features[f"macro_{col}_ret_5"] = level.pct_change(5)
        features[f"macro_{col}_ret_20"] = level.pct_change(20)
        vol_20 = r.rolling(20, min_periods=10).std()
        features[f"macro_{col}_vol_20"] = vol_20
        level_mean = level.rolling(63, min_periods=20).mean()
        level_std = level.rolling(63, min_periods=20).std()
        features[f"macro_{col}_z_63"] = (level - level_mean) / (level_std + 1e-12)

    if {"india_vix", "nifty_bank"}.issubset(aligned.columns):
        features["macro_vix_bank_interaction"] = (
            aligned["india_vix"].pct_change(5)
            * aligned["nifty_bank"].pct_change(20)
        )
    if {"usd_inr", "crude_wti"}.issubset(aligned.columns):
        features["macro_import_pressure"] = (
            aligned["usd_inr"].pct_change(20)
            + aligned["crude_wti"].pct_change(20)
        )
    if {"sp500", "nifty_bank"}.issubset(aligned.columns):
        features["macro_global_vs_bank"] = (
            aligned["sp500"].pct_change(20)
            - aligned["nifty_bank"].pct_change(20)
        )

    features = features.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return features.shift(1).fillna(0.0)

