"""Single leakage-free net-of-cost backtest engine for all strategies."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import CostConfig, ExperimentConfig


@dataclass
class BacktestResult:
    strategy: str
    fold_id: str
    returns: pd.Series
    gross_returns: pd.Series
    costs: pd.Series
    turnover: pd.Series
    weights: pd.DataFrame


def normalize_weights(weights: pd.DataFrame) -> pd.DataFrame:
    w = weights.copy().astype(float)
    w[w < 0] = 0.0
    denom = w.sum(axis=1).replace(0, np.nan)
    return w.div(denom, axis=0).fillna(1.0 / w.shape[1])


def add_cash_column(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    cfg: ExperimentConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    r = returns.copy()
    w = weights.copy()
    if cfg.allow_cash:
        if cfg.cash_name not in r.columns:
            r[cfg.cash_name] = cfg.cash_rate_annual / 252.0
        if cfg.cash_name not in w.columns:
            w[cfg.cash_name] = 0.0
    return normalize_weights(w.reindex(columns=r.columns).fillna(0.0)), r


def run_backtest(
    strategy: str,
    fold_id: str,
    asset_returns: pd.DataFrame,
    target_weights: pd.DataFrame,
    test_index: pd.Index,
    cfg: ExperimentConfig,
) -> BacktestResult:
    """Evaluate target weights with close-to-close next-day execution.

    Weights dated t are decisions made after close t using information available
    at or before t. They earn returns on t+1. Trading cost is charged on the same
    realized t+1 return.
    """
    target_weights, returns = add_cash_column(target_weights, asset_returns, cfg)
    target_weights = target_weights.reindex(returns.index).ffill().bfill()
    target_weights = normalize_weights(target_weights)

    test_dates = set(pd.DatetimeIndex(test_index))
    prev_actual = pd.Series(0.0, index=returns.columns)
    risky_cols = [c for c in returns.columns if c != cfg.cash_name]
    prev_actual[risky_cols] = 1.0 / max(len(risky_cols), 1)

    rows = []
    stored_weights = []
    for i in range(1, len(returns)):
        trade_date = returns.index[i - 1]
        realized_date = returns.index[i]
        desired = target_weights.loc[trade_date].reindex(returns.columns).fillna(0.0)
        desired = desired / max(float(desired.sum()), 1e-12)

        turnover = float(np.abs(desired - prev_actual).sum())
        cost = cfg.costs.proportional_rate * turnover + cfg.costs.fixed_rate
        ret_vec = returns.iloc[i].reindex(returns.columns).fillna(0.0)
        gross = float(np.dot(desired.values, ret_vec.values))
        net = gross - cost

        denom = max(1.0 + gross, 1e-12)
        prev_actual = desired * (1.0 + ret_vec) / denom
        prev_actual = prev_actual / max(float(prev_actual.sum()), 1e-12)

        if realized_date in test_dates:
            rows.append((realized_date, net, gross, cost, turnover))
            stored_weights.append(desired.rename(realized_date))

    if not rows:
        empty = pd.Series(dtype=float)
        return BacktestResult(strategy, fold_id, empty, empty, empty, empty, pd.DataFrame())
    df = pd.DataFrame(rows, columns=["date", "net", "gross", "cost", "turnover"]).set_index("date")
    weights = pd.DataFrame(stored_weights)
    return BacktestResult(
        strategy=strategy,
        fold_id=fold_id,
        returns=df["net"].rename(strategy),
        gross_returns=df["gross"].rename(strategy),
        costs=df["cost"].rename(strategy),
        turnover=df["turnover"].rename(strategy),
        weights=weights,
    )

