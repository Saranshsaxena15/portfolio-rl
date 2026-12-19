"""Causal features, train-only scaling, and regime state inputs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "ret_1",
    "mom_5",
    "mom_20",
    "vol_20",
    "rsi_14",
    "drawdown_20",
    "close_to_sma_20",
    "vol_z_60",
]


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window, min_periods=window).mean()
    return 100.0 - 100.0 / (1.0 + gain / (loss + 1e-12))


def build_asset_features(close: pd.DataFrame, returns: pd.DataFrame) -> dict[str, pd.DataFrame]:
    features: dict[str, pd.DataFrame] = {}
    for ticker in returns.columns:
        c = close[ticker].reindex(returns.index)
        r = returns[ticker]
        sma20 = c.rolling(20, min_periods=20).mean()
        vol20 = r.rolling(20, min_periods=20).std()
        vol60 = r.rolling(60, min_periods=20).std()
        frame = pd.DataFrame(index=returns.index)
        frame["ret_1"] = r
        frame["mom_5"] = c.pct_change(5)
        frame["mom_20"] = c.pct_change(20)
        frame["vol_20"] = vol20
        frame["rsi_14"] = _rsi(c)
        frame["drawdown_20"] = c / c.rolling(20, min_periods=20).max() - 1.0
        frame["close_to_sma_20"] = c / (sma20 + 1e-12) - 1.0
        frame["vol_z_60"] = (vol20 - vol60) / (vol60 + 1e-12)
        features[ticker] = frame[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return features


@dataclass
class CausalFeatureScaler:
    mean_: pd.Series | None = None
    std_: pd.Series | None = None

    def fit(
        self,
        features: dict[str, pd.DataFrame],
        train_index: pd.Index,
    ) -> "CausalFeatureScaler":
        samples = []
        for frame in features.values():
            samples.append(frame.reindex(train_index)[FEATURE_COLUMNS])
        stacked = pd.concat(samples, axis=0)
        self.mean_ = stacked.mean()
        self.std_ = stacked.std().replace(0, 1.0)
        return self

    def transform(self, features: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("CausalFeatureScaler must be fit before transform")
        out = {}
        for ticker, frame in features.items():
            x = (frame[FEATURE_COLUMNS] - self.mean_) / (self.std_ + 1e-12)
            out[ticker] = x.fillna(0.0).clip(-10.0, 10.0)
        return out


def feature_tensor(
    features: dict[str, pd.DataFrame],
    tickers: list[str],
    index: pd.Index,
) -> np.ndarray:
    arrays = [features[t].reindex(index)[FEATURE_COLUMNS].fillna(0.0).values for t in tickers]
    return np.stack(arrays, axis=1).astype(np.float32)


def market_state_features(returns: pd.DataFrame) -> pd.DataFrame:
    """Causal state features available at each close for next-session decisions."""
    mkt = returns.mean(axis=1)
    wealth = (1.0 + mkt).cumprod()
    feats = pd.DataFrame(index=returns.index)
    feats["mkt_ret_1"] = mkt
    feats["mkt_mom_5"] = wealth.pct_change(5)
    feats["mkt_mom_20"] = wealth.pct_change(20)
    feats["vol_20"] = mkt.rolling(20, min_periods=10).std()
    feats["vol_60"] = mkt.rolling(60, min_periods=20).std()
    feats["drawdown_60"] = wealth / wealth.rolling(60, min_periods=20).max() - 1.0
    feats["trend_50"] = wealth / wealth.rolling(50, min_periods=20).mean() - 1.0

    avg_corr = []
    arr = returns.values
    for i in range(len(returns)):
        hist = arr[max(0, i - 60 + 1) : i + 1]
        if hist.shape[0] < 10:
            avg_corr.append(0.0)
            continue
        c = np.corrcoef(hist.T)
        mask = ~np.eye(c.shape[0], dtype=bool)
        avg_corr.append(float(np.nanmean(np.abs(c[mask]))))
    feats["avg_corr_60"] = avg_corr
    return feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)

