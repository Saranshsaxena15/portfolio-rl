"""Causal factor, graph, and risk-control portfolio experts.

These are deliberately transparent. They try to add real information content:
cross-sectional stock ranking, dynamic correlation structure, and turnover-aware
portfolio construction. No test outcomes are used to fit or tune them.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from config import ExperimentConfig, SECTOR_MAP


def _cs_rank(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rank(axis=1, pct=True).sub(0.5).fillna(0.0)


def _safe_div(a: pd.DataFrame, b: pd.DataFrame | pd.Series | float) -> pd.DataFrame:
    return a / (b + 1e-12)


def _sector_relative(frame: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    sector = pd.Series({t: SECTOR_MAP.get(t, "Other") for t in tickers})
    out = frame.copy()
    for sec in sector.unique():
        cols = [t for t in tickers if sector[t] == sec]
        if len(cols) > 1:
            out[cols] = frame[cols].sub(frame[cols].mean(axis=1), axis=0)
    return out.fillna(0.0)


def build_factor_scores(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    volume: pd.DataFrame | None,
) -> dict[str, pd.DataFrame]:
    tickers = list(returns.columns)
    volume = volume.reindex_like(close).fillna(0.0) if volume is not None else pd.DataFrame(0.0, index=close.index, columns=tickers)
    dollar_vol = (close * volume).replace(0, np.nan)

    mom_1m = close.pct_change(21)
    mom_3m = close.pct_change(63)
    mom_6m = close.pct_change(126)
    mom_12_1 = close.shift(21) / close.shift(252) - 1.0
    reversal = -close.pct_change(5)
    vol_20 = returns.rolling(20, min_periods=10).std()
    downside_vol = returns.clip(upper=0).rolling(63, min_periods=20).std()
    vol_of_vol = vol_20.rolling(63, min_periods=20).std()
    ma_20 = close / close.rolling(20, min_periods=10).mean() - 1.0
    ma_50 = close / close.rolling(50, min_periods=20).mean() - 1.0
    ma_200 = close / close.rolling(200, min_periods=80).mean() - 1.0
    hi_63 = close.rolling(63, min_periods=20).max()
    lo_63 = close.rolling(63, min_periods=20).min()
    breakout = (close - lo_63) / (hi_63 - lo_63 + 1e-12) - 0.5
    vol_shock = np.log(_safe_div(volume, volume.rolling(63, min_periods=20).median())).replace([np.inf, -np.inf], np.nan)
    liquidity = np.log(dollar_vol.rolling(20, min_periods=10).median()).replace([np.inf, -np.inf], np.nan)

    mom_sector = _sector_relative(mom_3m, tickers)
    momentum = (
        0.18 * _cs_rank(mom_1m)
        + 0.22 * _cs_rank(mom_3m)
        + 0.18 * _cs_rank(mom_6m)
        + 0.24 * _cs_rank(mom_12_1)
        + 0.10 * _cs_rank(mom_sector)
        + 0.08 * _cs_rank(ma_50)
        - 0.10 * _cs_rank(vol_20)
    )
    mean_reversion = (
        0.55 * _cs_rank(reversal)
        + 0.15 * _cs_rank(-vol_20)
        + 0.15 * _cs_rank(liquidity)
        - 0.15 * _cs_rank(ma_20)
    )
    low_vol = (
        0.40 * _cs_rank(-vol_20)
        + 0.25 * _cs_rank(-downside_vol)
        + 0.15 * _cs_rank(-vol_of_vol)
        + 0.10 * _cs_rank(ma_50)
        + 0.10 * _cs_rank(liquidity)
    )
    trend_breakout = (
        0.25 * _cs_rank(ma_20)
        + 0.25 * _cs_rank(ma_50)
        + 0.20 * _cs_rank(ma_200)
        + 0.20 * _cs_rank(breakout)
        + 0.10 * _cs_rank(vol_shock)
    )
    return {
        "momentum": momentum.fillna(0.0),
        "mean_reversion": mean_reversion.fillna(0.0),
        "low_vol": low_vol.fillna(0.0),
        "trend_breakout": trend_breakout.fillna(0.0),
    }


def graph_adjust_score(score: pd.DataFrame, returns: pd.DataFrame, window: int = 126) -> pd.DataFrame:
    rows = []
    arr = returns.values
    for i, date in enumerate(returns.index):
        s = score.iloc[i].fillna(0.0).values
        if i < 40:
            rows.append(pd.Series(s, index=returns.columns, name=date))
            continue
        hist = arr[max(0, i - window + 1) : i + 1]
        corr = np.nan_to_num(np.corrcoef(hist.T), nan=0.0)
        np.fill_diagonal(corr, 0.0)
        positive = np.clip(corr, 0.0, None)
        denom = np.maximum(positive.sum(axis=1), 1e-12)
        neighbor = positive @ s / denom
        adjusted = 0.72 * s + 0.28 * neighbor
        rows.append(pd.Series(adjusted, index=returns.columns, name=date))
    return pd.DataFrame(rows).fillna(0.0)


def ml_factor_score(
    scores: dict[str, pd.DataFrame],
    close: pd.DataFrame,
    fit_index: pd.Index,
    horizon: int = 5,
) -> pd.DataFrame:
    factors = list(scores)
    next_return = close.pct_change(horizon).shift(-horizon)
    rows, y = [], []
    idx_pairs = []
    fit_set = set(pd.DatetimeIndex(fit_index))
    for date in close.index:
        if date not in fit_set:
            continue
        if date not in next_return.index:
            continue
        label = next_return.loc[date]
        if label.isna().all():
            continue
        label_rank = label.rank(pct=True).sub(0.5)
        for ticker in close.columns:
            x = [scores[f].at[date, ticker] if date in scores[f].index else 0.0 for f in factors]
            if not np.isfinite(x).all() or not np.isfinite(label_rank.get(ticker, np.nan)):
                continue
            rows.append(x)
            y.append(float(label_rank[ticker]))
            idx_pairs.append((date, ticker))
    if len(rows) < 100:
        return sum(scores.values()) / max(len(scores), 1)

    scaler = StandardScaler().fit(np.asarray(rows))
    model = Ridge(alpha=25.0)
    model.fit(scaler.transform(np.asarray(rows)), np.asarray(y))

    pred = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for date in close.index:
        x_rows = []
        cols = []
        for ticker in close.columns:
            x = [scores[f].at[date, ticker] if date in scores[f].index else 0.0 for f in factors]
            x_rows.append(x)
            cols.append(ticker)
        p = model.predict(scaler.transform(np.asarray(x_rows)))
        pred.loc[date, cols] = p
    return pred.fillna(0.0)


def score_to_weights(
    score: pd.DataFrame,
    returns: pd.DataFrame,
    cfg: ExperimentConfig,
    top_frac: float = 0.30,
    max_weight: float = 0.12,
    smoothing: float = 0.35,
    threshold: float = 0.08,
    inverse_vol: bool = True,
) -> pd.DataFrame:
    rebalance_dates = _rebalance_dates(returns.index, cfg.rebalance)
    n = returns.shape[1]
    top_k = max(3, int(np.ceil(n * top_frac)))
    current = pd.Series(1.0 / n, index=returns.columns)
    rows = []
    vol = returns.rolling(63, min_periods=20).std()
    for i, date in enumerate(returns.index):
        if date in rebalance_dates and i >= cfg.min_history:
            s = score.loc[date].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            chosen = s.sort_values(ascending=False).head(top_k).index
            raw = s[chosen] - s[chosen].min()
            raw = raw.clip(lower=0.0) + 1e-6
            if inverse_vol:
                iv = 1.0 / (vol.loc[date, chosen].fillna(vol.loc[date].median()) + 1e-12)
                raw = raw * iv
            target = pd.Series(0.0, index=returns.columns)
            target[chosen] = raw / raw.sum()
            target = target.clip(upper=max_weight)
            target = target / max(target.sum(), 1e-12)
            blended = (1.0 - smoothing) * current + smoothing * target
            blended = blended / max(blended.sum(), 1e-12)
            if float(np.abs(blended - current).sum()) >= threshold:
                current = blended
        rows.append(current.rename(date))
    return pd.DataFrame(rows)


def _rebalance_dates(index: pd.Index, rule: str) -> set[pd.Timestamp]:
    dates = pd.Series(1.0, index=pd.DatetimeIndex(index)).resample(rule).last().dropna().index
    idx = pd.DatetimeIndex(index)
    out = set()
    for date in dates:
        pos = idx.searchsorted(date, side="right") - 1
        if pos >= 0:
            out.add(idx[pos])
    return out


def apply_risk_overlay(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    cfg: ExperimentConfig,
    target_vol: float = 0.16,
) -> pd.DataFrame:
    mkt = returns.mean(axis=1)
    wealth = (1.0 + mkt).cumprod()
    vol = mkt.rolling(20, min_periods=10).std() * np.sqrt(252)
    dd = wealth / wealth.rolling(126, min_periods=30).max() - 1.0
    exposure = (target_vol / (vol + 1e-12)).clip(0.35, 1.0).fillna(1.0)
    exposure = exposure.where(dd > -0.10, exposure * 0.75)
    exposure = exposure.where(dd > -0.20, exposure * 0.55)
    out = weights.mul(exposure, axis=0)
    out[cfg.cash_name] = 1.0 - out.sum(axis=1)
    return out.fillna(0.0)


def factor_state_features(scores: dict[str, pd.DataFrame], returns: pd.DataFrame) -> pd.DataFrame:
    state = pd.DataFrame(index=returns.index)
    for name, score in scores.items():
        state[f"{name}_dispersion"] = score.std(axis=1)
        state[f"{name}_top_breadth"] = (score.rank(axis=1, pct=True) > 0.70).mean(axis=1)
    mkt = returns.mean(axis=1)
    state["market_vol_20"] = mkt.rolling(20, min_periods=10).std()
    state["market_mom_63"] = (1.0 + mkt).cumprod().pct_change(63)
    state["corr_dispersion_63"] = _rolling_corr_mean(returns)
    return state.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _rolling_corr_mean(returns: pd.DataFrame, window: int = 63) -> pd.Series:
    vals = []
    arr = returns.values
    for i in range(len(returns)):
        hist = arr[max(0, i - window + 1) : i + 1]
        if hist.shape[0] < 20:
            vals.append(0.0)
            continue
        corr = np.corrcoef(hist.T)
        mask = ~np.eye(corr.shape[0], dtype=bool)
        vals.append(float(np.nanmean(np.abs(corr[mask]))))
    return pd.Series(vals, index=returns.index)


def generate_advanced_experts(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    volume: pd.DataFrame | None,
    train_index: pd.Index,
    val_index: pd.Index,
    cfg: ExperimentConfig,
) -> tuple[OrderedDict[str, pd.DataFrame], pd.DataFrame]:
    scores = build_factor_scores(close, returns, volume)
    scores["graph_momentum"] = graph_adjust_score(scores["momentum"], returns)
    fit_index = pd.DatetimeIndex(train_index).union(pd.DatetimeIndex(val_index))
    scores["ml_factor_ranker"] = ml_factor_score(scores, close, fit_index)

    experts: OrderedDict[str, pd.DataFrame] = OrderedDict()
    experts["Factor Momentum"] = score_to_weights(scores["momentum"], returns, cfg, top_frac=0.28, max_weight=0.12)
    experts["Factor Reversal"] = score_to_weights(scores["mean_reversion"], returns, cfg, top_frac=0.25, max_weight=0.10, smoothing=0.25)
    experts["Factor LowVol"] = score_to_weights(scores["low_vol"], returns, cfg, top_frac=0.35, max_weight=0.10, smoothing=0.25)
    experts["Trend Breakout"] = score_to_weights(scores["trend_breakout"], returns, cfg, top_frac=0.30, max_weight=0.12)
    experts["Graph Momentum"] = score_to_weights(scores["graph_momentum"], returns, cfg, top_frac=0.28, max_weight=0.12)
    experts["ML Factor Ranker"] = score_to_weights(scores["ml_factor_ranker"], returns, cfg, top_frac=0.25, max_weight=0.12)
    experts["Crisis Defense"] = apply_risk_overlay(experts["Factor LowVol"], returns, cfg)

    state = factor_state_features(scores, returns)
    return experts, state

