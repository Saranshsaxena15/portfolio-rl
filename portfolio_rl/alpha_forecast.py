"""Cross-sectional alpha forecasting and HRP-constrained tilting.

The model here answers a different question than the earlier allocator:
"Can we rank stocks by future residual return?"  It is trained only on each
fold's training window and then converted into low-turnover HRP tilts.
"""
from __future__ import annotations

from dataclasses import dataclass

import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from advanced_experts import (
    _rebalance_dates,
    _rolling_corr_mean,
    build_factor_scores,
    graph_adjust_score,
)
from config import ExperimentConfig


@dataclass(frozen=True)
class AlphaModelConfig:
    horizon: int = 5
    hidden: int = 32
    epochs: int = 80
    lr: float = 1e-3
    batch_dates: int = 32
    target_temperature: float = 0.03
    seed: int = 42


def _rolling_beta(returns: pd.DataFrame, window: int = 126) -> pd.DataFrame:
    market = returns.mean(axis=1)
    beta = pd.DataFrame(index=returns.index, columns=returns.columns, dtype=float)
    mvar = market.rolling(window, min_periods=40).var()
    for col in returns.columns:
        cov = returns[col].rolling(window, min_periods=40).cov(market)
        beta[col] = cov / (mvar + 1e-12)
    return beta.replace([np.inf, -np.inf], np.nan).fillna(1.0)


def _corr_centrality(returns: pd.DataFrame, window: int = 126) -> pd.DataFrame:
    rows = []
    arr = returns.values
    for i, date in enumerate(returns.index):
        if i < 40:
            rows.append(pd.Series(0.0, index=returns.columns, name=date))
            continue
        hist = arr[max(0, i - window + 1) : i + 1]
        corr = np.nan_to_num(np.corrcoef(hist.T), nan=0.0)
        np.fill_diagonal(corr, 0.0)
        rows.append(pd.Series(np.abs(corr).mean(axis=1), index=returns.columns, name=date))
    return pd.DataFrame(rows)


def _rank(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rank(axis=1, pct=True).sub(0.5).fillna(0.0)


def build_alpha_feature_cube(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    volume: pd.DataFrame | None,
) -> tuple[np.ndarray, list[str], pd.Index, list[str]]:
    scores = build_factor_scores(close, returns, volume)
    graph_mom = graph_adjust_score(scores["momentum"], returns)
    beta = _rolling_beta(returns)
    corr_cent = _corr_centrality(returns)
    vol_20 = returns.rolling(20, min_periods=10).std()
    vol_63 = returns.rolling(63, min_periods=20).std()
    downside = returns.clip(upper=0).rolling(63, min_periods=20).std()
    idio = returns.sub(returns.mean(axis=1), axis=0).rolling(63, min_periods=20).std()
    liquidity = pd.DataFrame(0.0, index=returns.index, columns=returns.columns)
    if volume is not None:
        dollar_vol = (close * volume.reindex_like(close).fillna(0.0)).replace(0, np.nan)
        liquidity = np.log(dollar_vol.rolling(20, min_periods=10).median()).replace([np.inf, -np.inf], np.nan)
    breadth = pd.DataFrame(
        np.repeat(((returns > 0).mean(axis=1)).values[:, None], returns.shape[1], axis=1),
        index=returns.index,
        columns=returns.columns,
    )
    avg_corr = _rolling_corr_mean(returns)
    avg_corr_frame = pd.DataFrame(
        np.repeat(avg_corr.values[:, None], returns.shape[1], axis=1),
        index=returns.index,
        columns=returns.columns,
    )
    feature_frames = {
        "factor_momentum": scores["momentum"],
        "factor_reversal": scores["mean_reversion"],
        "factor_low_vol": scores["low_vol"],
        "factor_trend": scores["trend_breakout"],
        "graph_momentum": graph_mom,
        "beta_rank": _rank(-beta),
        "corr_centrality_rank": _rank(-corr_cent),
        "vol_20_rank": _rank(-vol_20),
        "vol_63_rank": _rank(-vol_63),
        "downside_rank": _rank(-downside),
        "idio_rank": _rank(-idio),
        "liquidity_rank": _rank(liquidity),
        "breadth_state": breadth,
        "avg_corr_state": avg_corr_frame,
    }
    dropped = {n.strip() for n in os.environ.get("ALPHA_DROP_FEATURES", "").split(",") if n.strip()}
    unknown = dropped - set(feature_frames)
    if unknown:
        raise ValueError(f"ALPHA_DROP_FEATURES names no such feature: {sorted(unknown)}")
    names = [n for n in feature_frames if n not in dropped]
    cube = np.stack(
        [feature_frames[name].reindex(returns.index).fillna(0.0).values for name in names],
        axis=2,
    ).astype(np.float32)
    cube = np.nan_to_num(cube, nan=0.0, posinf=0.0, neginf=0.0)
    return cube, names, returns.index, list(returns.columns)


class CrossSectionalRanker(nn.Module):
    def __init__(self, n_features: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_predict_alpha(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    volume: pd.DataFrame | None,
    train_index: pd.Index,
    cfg: AlphaModelConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    cfg = cfg or AlphaModelConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    cube, names, index, tickers = build_alpha_feature_cube(close, returns, volume)
    horizon = cfg.horizon
    future = close.shift(-horizon) / close - 1.0
    residual = future.sub(future.mean(axis=1), axis=0)
    y_rank = residual.rank(axis=1, pct=True).sub(0.5).fillna(0.0)

    train_set = set(pd.DatetimeIndex(train_index))
    train_rows = []
    for i, date in enumerate(index):
        if i + horizon >= len(index):
            continue
        if date not in train_set or index[i + horizon] not in train_set:
            continue
        train_rows.append(i)
    if len(train_rows) < 80:
        fallback = pd.DataFrame(cube[:, :, 0], index=index, columns=tickers)
        return fallback, {"train_dates": float(len(train_rows)), "fallback": 1.0}

    x_train = cube[train_rows]
    y_train = y_rank.iloc[train_rows].values.astype(np.float32)
    mean = x_train.reshape(-1, x_train.shape[-1]).mean(axis=0)
    std = x_train.reshape(-1, x_train.shape[-1]).std(axis=0)
    std[std < 1e-6] = 1.0

    x_all = (cube - mean) / std
    x_train = x_all[train_rows]
    x_t = torch.tensor(x_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)

    model = CrossSectionalRanker(len(names), cfg.hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-3)
    n_dates = x_t.shape[0]
    for _ in range(cfg.epochs):
        order = torch.randperm(n_dates)
        for start in range(0, n_dates, cfg.batch_dates):
            idx = order[start : start + cfg.batch_dates]
            pred = model(x_t[idx])
            target = torch.softmax(y_t[idx] / cfg.target_temperature, dim=1)
            loss = -(target * torch.log_softmax(pred, dim=1)).sum(dim=1).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    with torch.no_grad():
        all_scores = model(torch.tensor(x_all, dtype=torch.float32)).numpy()
    pred = pd.DataFrame(all_scores, index=index, columns=tickers)
    pred = pred.rank(axis=1, pct=True).sub(0.5).fillna(0.0)

    train_pred = pred.iloc[train_rows]
    train_target = y_rank.iloc[train_rows]
    ic_vals = []
    for date in train_pred.index:
        ic_vals.append(train_pred.loc[date].corr(train_target.loc[date], method="spearman"))
    diag = {
        "train_dates": float(len(train_rows)),
        "train_spearman_ic": float(np.nanmean(ic_vals)),
        "fallback": 0.0,
    }
    return pred.ewm(alpha=0.25, adjust=False).mean(), diag


def alpha_ic_summary(
    alpha: pd.DataFrame,
    close: pd.DataFrame,
    dates: pd.Index,
    horizon: int = 5,
) -> dict[str, float]:
    """Cross-sectional Spearman IC for diagnostics, never for model fitting."""
    future = close.shift(-horizon) / close - 1.0
    residual = future.sub(future.mean(axis=1), axis=0)
    target = residual.rank(axis=1, pct=True).sub(0.5)
    idx = pd.DatetimeIndex(dates).intersection(alpha.index).intersection(target.index)
    vals = []
    for date in idx:
        a = alpha.loc[date].replace([np.inf, -np.inf], np.nan)
        y = target.loc[date].replace([np.inf, -np.inf], np.nan)
        valid = a.notna() & y.notna()
        if int(valid.sum()) < 5:
            continue
        vals.append(float(a[valid].corr(y[valid], method="spearman")))
    if not vals:
        return {
            "IC Mean": float("nan"),
            "IC Std": float("nan"),
            "IC IR": float("nan"),
            "IC Positive Fraction": float("nan"),
            "IC Observations": 0.0,
        }
    arr = np.asarray(vals, dtype=float)
    return {
        "IC Mean": float(np.nanmean(arr)),
        "IC Std": float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "IC IR": float(np.nanmean(arr) / (np.nanstd(arr, ddof=1) + 1e-12)) if len(arr) > 1 else float("nan"),
        "IC Positive Fraction": float(np.nanmean(arr > 0.0)),
        "IC Observations": float(len(arr)),
    }


def alpha_to_sparse_weights(
    alpha: pd.DataFrame,
    returns: pd.DataFrame,
    cfg: ExperimentConfig,
    top_frac: float = 0.25,
    max_weight: float = 0.10,
    smoothing: float = 0.20,
    no_trade_band: float = 0.12,
) -> pd.DataFrame:
    rebalance_dates = _rebalance_dates(returns.index, "2W-FRI")
    n = returns.shape[1]
    top_k = max(5, int(np.ceil(n * top_frac)))
    vol = returns.rolling(63, min_periods=20).std()
    current = pd.Series(1.0 / n, index=returns.columns)
    rows = []
    for i, date in enumerate(returns.index):
        if date in rebalance_dates and i >= cfg.min_history:
            s = alpha.loc[date].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            chosen = s.sort_values(ascending=False).head(top_k).index
            raw = (s[chosen] - s[chosen].min()).clip(lower=0.0) + 1e-5
            inv_vol = 1.0 / (vol.loc[date, chosen].fillna(vol.loc[date].median()) + 1e-12)
            raw = raw * inv_vol
            target = pd.Series(0.0, index=returns.columns)
            target[chosen] = raw / raw.sum()
            target = target.clip(upper=max_weight)
            target = target / max(target.sum(), 1e-12)
            blended = (1.0 - smoothing) * current + smoothing * target
            blended = blended / max(blended.sum(), 1e-12)
            if float(np.abs(blended - current).sum()) >= no_trade_band:
                current = blended
        rows.append(current.rename(date))
    return pd.DataFrame(rows)


def hrp_alpha_tilt_weights(
    hrp_weights: pd.DataFrame,
    alpha: pd.DataFrame,
    returns: pd.DataFrame,
    cfg: ExperimentConfig,
    tilt_strength: float = 0.70,
    max_weight: float = 0.16,
    smoothing: float = 0.25,
    no_trade_band: float = 0.10,
) -> pd.DataFrame:
    rebalance_dates = _rebalance_dates(returns.index, "2W-FRI")
    current = hrp_weights.iloc[0].reindex(returns.columns).fillna(1.0 / returns.shape[1])
    current = current / current.sum()
    rows = []
    for i, date in enumerate(returns.index):
        if date in rebalance_dates and i >= cfg.min_history:
            base = hrp_weights.loc[date].reindex(returns.columns).fillna(0.0)
            base = base / max(base.sum(), 1e-12)
            s = alpha.loc[date].reindex(returns.columns).fillna(0.0)
            z = (s - s.mean()) / (s.std() + 1e-12)
            raw = base * np.exp(tilt_strength * z.clip(-2.0, 2.0))
            raw = raw.clip(upper=max_weight)
            target = raw / max(raw.sum(), 1e-12)
            blended = (1.0 - smoothing) * current + smoothing * target
            blended = blended / max(blended.sum(), 1e-12)
            if float(np.abs(blended - current).sum()) >= no_trade_band:
                current = blended
        rows.append(current.rename(date))
    return pd.DataFrame(rows)
