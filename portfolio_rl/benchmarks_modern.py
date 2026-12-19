"""Fair benchmark implementations using only causal historical data."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform

from config import ExperimentConfig
from data_pipeline import cap_weight_vector


def _schedule(index: pd.Index, rebalance: str) -> set[pd.Timestamp]:
    s = pd.Series(1, index=pd.DatetimeIndex(index))
    dates = s.resample(rebalance).last().dropna().index
    nearest = set()
    idx = pd.DatetimeIndex(index)
    for d in dates:
        pos = idx.searchsorted(d, side="right") - 1
        if pos >= 0:
            nearest.add(idx[pos])
    return nearest


def _clean_cov(hist: pd.DataFrame, shrink: bool = False) -> np.ndarray:
    cov = np.cov(hist.values.T)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    cov = np.nan_to_num(cov, nan=0.0)
    if shrink:
        diag = np.diag(np.diag(cov))
        cov = 0.6 * cov + 0.4 * diag
    cov = cov + np.eye(cov.shape[0]) * 1e-8
    return cov


def _solve_weights(
    mu: np.ndarray,
    cov: np.ndarray,
    objective: str,
    rf_daily: float,
    max_weight: float,
) -> np.ndarray:
    n = len(mu)
    x0 = np.ones(n) / n
    bounds = [(0.0, max_weight)] * n
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]

    def obj(w: np.ndarray) -> float:
        port_mu = float(w @ mu)
        port_var = float(w @ cov @ w)
        if objective == "min_var":
            return port_var
        if objective == "max_sharpe":
            return -(port_mu - rf_daily) / max(np.sqrt(port_var), 1e-12)
        if objective == "mean_var":
            return -(port_mu - 5.0 * port_var)
        return -port_mu

    res = minimize(obj, x0=x0, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 200, "ftol": 1e-9})
    if res.success and np.isfinite(res.x).all():
        w = np.clip(res.x, 0.0, max_weight)
        return w / max(w.sum(), 1e-12)
    return x0


def _risk_parity(hist: pd.DataFrame) -> np.ndarray:
    vol = hist.std().replace(0, np.nan).fillna(hist.stack().std()).values
    inv = 1.0 / np.maximum(vol, 1e-12)
    return inv / inv.sum()


def _momentum(hist: pd.DataFrame, skip: int = 21, lookback: int = 252) -> np.ndarray:
    n = hist.shape[1]
    if len(hist) <= skip + 20:
        return np.ones(n) / n
    sample = hist.iloc[max(0, len(hist) - lookback - skip) : len(hist) - skip]
    scores = (1.0 + sample).prod() - 1.0
    ranks = scores.rank(ascending=False, method="first")
    top = ranks <= max(1, n // 3)
    pos = scores.where(top, 0.0).clip(lower=0.0)
    if pos.sum() <= 0:
        w = top.astype(float)
        return (w / w.sum()).values
    return (pos / pos.sum()).values


def _hrp(hist: pd.DataFrame) -> np.ndarray:
    cov = pd.DataFrame(_clean_cov(hist, shrink=True), index=hist.columns, columns=hist.columns)
    corr = hist.corr().fillna(0.0).clip(-0.999, 0.999)
    dist = np.sqrt((1.0 - corr) / 2.0)
    condensed = squareform(dist.values, checks=False)
    link = linkage(condensed, method="single")

    def quasi_diag(linkage_matrix: np.ndarray) -> list[int]:
        linkage_matrix = linkage_matrix.astype(int)
        sort_ix = [linkage_matrix[-1, 0], linkage_matrix[-1, 1]]
        num_items = linkage_matrix[-1, 3]
        while max(sort_ix) >= num_items:
            sort_ix = [
                int(i)
                for j in sort_ix
                for i in (
                    (linkage_matrix[j - int(num_items), 0], linkage_matrix[j - int(num_items), 1])
                    if j >= num_items
                    else (j,)
                )
            ]
        return sort_ix

    def cluster_var(items: list[str]) -> float:
        sub = cov.loc[items, items].values
        ivp = 1.0 / np.diag(sub)
        ivp = ivp / ivp.sum()
        return float(ivp @ sub @ ivp)

    ordered = [hist.columns[i] for i in quasi_diag(link)]
    weights = pd.Series(1.0, index=ordered)
    clusters = [ordered]
    while clusters:
        cluster = clusters.pop(0)
        if len(cluster) <= 1:
            continue
        split = len(cluster) // 2
        left, right = cluster[:split], cluster[split:]
        v_left, v_right = cluster_var(left), cluster_var(right)
        alpha = 1.0 - v_left / max(v_left + v_right, 1e-12)
        weights[left] *= alpha
        weights[right] *= 1.0 - alpha
        clusters.extend([left, right])
    weights = weights.reindex(hist.columns).fillna(0.0)
    return (weights / weights.sum()).values


def _black_litterman(hist: pd.DataFrame, cap_w: pd.Series, rf_daily: float, max_weight: float) -> np.ndarray:
    cols = hist.columns
    cov = _clean_cov(hist, shrink=True)
    cap = cap_w.reindex(cols).fillna(1.0 / len(cols)).values
    cap = cap / cap.sum()
    delta = 2.5
    prior = delta * cov @ cap
    views = hist.tail(min(126, len(hist))).mean().values
    posterior = 0.75 * prior + 0.25 * views
    return _solve_weights(posterior, cov, "max_sharpe", rf_daily, max_weight)


def _rolling_strategy(
    returns: pd.DataFrame,
    cfg: ExperimentConfig,
    fn: Callable[[pd.DataFrame], np.ndarray],
    initial: pd.Series | None = None,
) -> pd.DataFrame:
    dates = pd.DatetimeIndex(returns.index)
    rebalance_dates = _schedule(dates, cfg.rebalance)
    if initial is None:
        current = pd.Series(1.0 / returns.shape[1], index=returns.columns)
    else:
        current = initial.reindex(returns.columns).fillna(0.0)
        current = current / current.sum()
    rows = []
    for i, date in enumerate(dates):
        if date in rebalance_dates and i >= cfg.min_history:
            hist = returns.iloc[max(0, i - cfg.rolling_window + 1) : i + 1]
            try:
                w = fn(hist)
                current = pd.Series(w, index=returns.columns).clip(0.0, cfg.max_weight)
                current = current / max(current.sum(), 1e-12)
            except Exception:
                pass
        rows.append(current.rename(date))
    return pd.DataFrame(rows)


def generate_classical_benchmark_weights(
    returns: pd.DataFrame,
    cfg: ExperimentConfig,
) -> OrderedDict[str, pd.DataFrame]:
    rf_daily = cfg.risk_free_rate_annual / 252.0
    cap_w = cap_weight_vector(list(returns.columns))
    out: OrderedDict[str, pd.DataFrame] = OrderedDict()
    out["Equal Weight"] = pd.DataFrame(1.0 / returns.shape[1], index=returns.index, columns=returns.columns)
    out["Cap-Weighted Proxy"] = pd.DataFrame([cap_w] * len(returns), index=returns.index)
    out["Markowitz MVO"] = _rolling_strategy(
        returns, cfg, lambda h: _solve_weights(h.mean().values, _clean_cov(h), "mean_var", rf_daily, cfg.max_weight)
    )
    out["Shrinkage MVO"] = _rolling_strategy(
        returns, cfg, lambda h: _solve_weights(h.mean().values, _clean_cov(h, shrink=True), "mean_var", rf_daily, cfg.max_weight)
    )
    out["Minimum Variance"] = _rolling_strategy(
        returns, cfg, lambda h: _solve_weights(h.mean().values, _clean_cov(h, shrink=True), "min_var", rf_daily, cfg.max_weight)
    )
    out["Risk Parity"] = _rolling_strategy(returns, cfg, _risk_parity)
    out["Maximum Sharpe"] = _rolling_strategy(
        returns, cfg, lambda h: _solve_weights(h.mean().values, _clean_cov(h, shrink=True), "max_sharpe", rf_daily, cfg.max_weight)
    )
    out["Momentum"] = _rolling_strategy(returns, cfg, _momentum)
    out["HRP"] = _rolling_strategy(returns, cfg, _hrp)
    out["Black-Litterman"] = _rolling_strategy(returns, cfg, lambda h: _black_litterman(h, cap_w, rf_daily, cfg.max_weight))
    return out


@dataclass
class TorchAllocatorConfig:
    kind: str
    lookback: int = 20
    epochs: int = 8
    lr: float = 1e-3
    hidden: int = 32
    risk_penalty: float = 2.0


def deep_allocator_weights(
    features: np.ndarray,
    returns: pd.DataFrame,
    train_mask: pd.Series,
    val_mask: pd.Series,
    cfg: TorchAllocatorConfig,
) -> pd.DataFrame:
    """Small supervised allocation baselines: LSTM, GRU, Transformer, EIIE-style."""
    import torch
    import torch.nn as nn

    torch.manual_seed(123)
    n_assets = returns.shape[1]
    n_feat = features.shape[2]
    lookback = cfg.lookback

    class Allocator(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if cfg.kind == "LSTM":
                self.seq = nn.LSTM(n_assets * n_feat, cfg.hidden, batch_first=True)
                out_dim = cfg.hidden
            elif cfg.kind == "GRU":
                self.seq = nn.GRU(n_assets * n_feat, cfg.hidden, batch_first=True)
                out_dim = cfg.hidden
            elif cfg.kind == "Vanilla Transformer":
                self.proj = nn.Linear(n_assets * n_feat, cfg.hidden)
                enc_layer = nn.TransformerEncoderLayer(cfg.hidden, 4, batch_first=True, dropout=0.0)
                self.seq = nn.TransformerEncoder(enc_layer, 1)
                out_dim = cfg.hidden
            else:
                self.seq = nn.Conv1d(n_assets * n_feat, cfg.hidden, kernel_size=3, padding=1)
                out_dim = cfg.hidden
            self.head = nn.Linear(out_dim, n_assets)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b = x.shape[0]
            x = x.reshape(b, lookback, -1)
            if cfg.kind in ("LSTM", "GRU"):
                y, _ = self.seq(x)
                h = y[:, -1]
            elif cfg.kind == "Vanilla Transformer":
                h = self.seq(self.proj(x))[:, -1]
            else:
                h = self.seq(x.transpose(1, 2)).mean(dim=-1)
            return torch.softmax(self.head(h), dim=-1)

    X, y, dates = [], [], []
    r_values = returns.values.astype(np.float32)
    for i in range(lookback, len(returns) - 1):
        X.append(features[i - lookback + 1 : i + 1])
        y.append(r_values[i + 1])
        dates.append(returns.index[i])
    X_t = torch.tensor(np.array(X), dtype=torch.float32)
    y_t = torch.tensor(np.array(y), dtype=torch.float32)
    date_index = pd.DatetimeIndex(dates)
    train_sel = train_mask.reindex(date_index).fillna(False).values
    val_sel = val_mask.reindex(date_index).fillna(False).values
    fit_sel = train_sel | val_sel
    if fit_sel.sum() < 50:
        return pd.DataFrame(1.0 / n_assets, index=returns.index, columns=returns.columns)

    model = Allocator()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    for _ in range(cfg.epochs):
        perm = torch.randperm(int(fit_sel.sum()))
        X_fit, y_fit = X_t[fit_sel], y_t[fit_sel]
        for start in range(0, len(perm), 128):
            idx = perm[start : start + 128]
            w = model(X_fit[idx])
            port = (w * y_fit[idx]).sum(dim=1)
            loss = -port.mean() + cfg.risk_penalty * port.var(unbiased=False)
            opt.zero_grad()
            loss.backward()
            opt.step()

    weights = pd.DataFrame(1.0 / n_assets, index=returns.index, columns=returns.columns)
    with torch.no_grad():
        pred = model(X_t).numpy()
    pred_df = pd.DataFrame(pred, index=date_index, columns=returns.columns)
    weights.update(pred_df)
    return weights.ffill().fillna(1.0 / n_assets)

