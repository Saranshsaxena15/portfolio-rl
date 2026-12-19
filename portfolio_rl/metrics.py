"""Publication-grade performance metrics."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


TRADING_DAYS = 252


def max_drawdown(returns: pd.Series) -> tuple[float, pd.Series]:
    wealth = (1.0 + returns.fillna(0.0)).cumprod()
    peak = wealth.cummax()
    dd = wealth / peak - 1.0
    return float(dd.min()), dd


def stability_r2(returns: pd.Series) -> float:
    wealth = np.log((1.0 + returns.fillna(0.0)).cumprod().clip(lower=1e-12))
    if len(wealth) < 5:
        return float("nan")
    x = np.arange(len(wealth), dtype=float)
    y = wealth.values
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def compute_metrics(
    returns: pd.Series,
    turnover: pd.Series | None = None,
    benchmark: pd.Series | None = None,
    rf_annual: float = 0.065,
) -> dict[str, float]:
    r = returns.dropna().astype(float)
    if r.empty:
        return {}
    rf_daily = rf_annual / TRADING_DAYS
    n_years = len(r) / TRADING_DAYS
    wealth = (1.0 + r).cumprod()
    total_return = float(wealth.iloc[-1] - 1.0)
    cagr = float(wealth.iloc[-1] ** (1.0 / max(n_years, 1e-12)) - 1.0)
    vol = float(r.std(ddof=1) * math.sqrt(TRADING_DAYS))
    excess = r - rf_daily
    sharpe = float(math.sqrt(TRADING_DAYS) * excess.mean() / max(r.std(ddof=1), 1e-12))
    downside = r[r < rf_daily]
    sortino = float(math.sqrt(TRADING_DAYS) * excess.mean() / max(downside.std(ddof=1), 1e-12)) if len(downside) > 1 else float("nan")
    mdd, _ = max_drawdown(r)
    calmar = float(cagr / abs(mdd)) if mdd < 0 else float("nan")
    gains = np.clip(r.values, 0, None)
    losses = np.clip(-r.values, 0, None)
    omega = float(gains.sum() / max(losses.sum(), 1e-12))
    var_95 = float(np.percentile(r, 5))
    cvar_95 = float(r[r <= var_95].mean())
    tail_ratio = float(np.percentile(r, 95) / max(abs(np.percentile(r, 5)), 1e-12))
    hit_ratio = float((r > 0).mean())
    avg_turnover = float(turnover.reindex(r.index).mean()) if turnover is not None and len(turnover) else 0.0
    turnover_adjusted_sharpe = float(sharpe / (1.0 + avg_turnover))

    info_ratio = float("nan")
    active_return = float("nan")
    if benchmark is not None:
        b = benchmark.reindex(r.index).dropna()
        rr = r.reindex(b.index)
        active = rr - b
        active_return = float(active.mean() * TRADING_DAYS)
        info_ratio = float(math.sqrt(TRADING_DAYS) * active.mean() / max(active.std(ddof=1), 1e-12))

    return {
        "Total Return": total_return,
        "CAGR": cagr,
        "Annual Vol": vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Calmar": calmar,
        "Omega": omega,
        "Information Ratio": info_ratio,
        "Active Return": active_return,
        "Max Drawdown": mdd,
        "VaR 95": var_95,
        "CVaR 95": cvar_95,
        "Tail Ratio": tail_ratio,
        "Hit Ratio": hit_ratio,
        "Avg Turnover": avg_turnover,
        "Turnover Adjusted Sharpe": turnover_adjusted_sharpe,
        "Stability R2": stability_r2(r),
        "Observations": float(len(r)),
    }


def metrics_table(
    returns: dict[str, pd.Series],
    turnovers: dict[str, pd.Series] | None = None,
    benchmark: pd.Series | None = None,
    rf_annual: float = 0.065,
) -> pd.DataFrame:
    rows = []
    turnovers = turnovers or {}
    for name, series in returns.items():
        row = compute_metrics(series, turnovers.get(name), benchmark, rf_annual)
        row["Strategy"] = name
        rows.append(row)
    return pd.DataFrame(rows).set_index("Strategy").sort_values("Sharpe", ascending=False)


def bootstrap_ci(
    returns: pd.Series,
    metric_fn,
    n_boot: int = 1000,
    block: int = 20,
    seed: int = 42,
) -> tuple[float, float]:
    r = returns.dropna().values
    if len(r) < block + 5:
        val = metric_fn(pd.Series(r))
        return float(val), float(val)
    rng = np.random.default_rng(seed)
    vals = []
    starts = np.arange(0, len(r) - block + 1)
    n_blocks = int(np.ceil(len(r) / block))
    for _ in range(n_boot):
        sample = np.concatenate([r[s : s + block] for s in rng.choice(starts, n_blocks)])
        vals.append(metric_fn(pd.Series(sample[: len(r)])))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

