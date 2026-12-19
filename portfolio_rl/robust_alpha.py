"""Robust residual alpha ranking with meta-label confidence filtering.

This module is designed as the high-probability improvement path over plain
HRP Alpha Tilt:

- keep HRP as the permanent risk backbone;
- predict cross-sectional residual ranks, not raw returns;
- use meta-labeling to decide whether the alpha signal is trustworthy;
- apply small, turnover-aware, volatility-aware tilts.

All fitting is restricted to the training fold. Validation and test are used
only for diagnostics/backtesting by the outer evaluator.
"""
from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from advanced_experts import _rebalance_dates, _rolling_corr_mean
from alpha_forecast import _corr_centrality, _rolling_beta
from config import ExperimentConfig, SECTOR_MAP, TABLE_DIR


@dataclass(frozen=True)
class RobustMetaAlphaConfig:
    horizon: int = 21
    epochs: int = 90
    lr: float = 1e-3
    batch_dates: int = 48
    rank_temperature: float = 0.06
    seed: int = 101
    rebalance: str = "W-FRI"
    tilt_strength: float = 0.32
    smoothing: float = 0.18
    no_trade_band: float = 0.10
    max_weight: float = 0.15
    sector_cap: float = 0.36
    target_vol: float = 0.17
    min_exposure: float = 0.72


def _cs_rank(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rank(axis=1, pct=True).sub(0.5).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _sector_neutral(frame: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    out = frame.copy()
    sectors = pd.Series({ticker: SECTOR_MAP.get(ticker, "Other") for ticker in tickers})
    for sector in sectors.unique():
        cols = [ticker for ticker in tickers if sectors[ticker] == sector]
        if len(cols) > 1:
            out[cols] = frame[cols].sub(frame[cols].mean(axis=1), axis=0)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _market_state(returns: pd.DataFrame) -> pd.DataFrame:
    mkt = returns.mean(axis=1)
    wealth = (1.0 + mkt).cumprod()
    state = pd.DataFrame(index=returns.index)
    state["market_mom_21"] = wealth.pct_change(21)
    state["market_mom_63"] = wealth.pct_change(63)
    state["market_vol_20"] = mkt.rolling(20, min_periods=10).std()
    state["market_vol_63"] = mkt.rolling(63, min_periods=20).std()
    state["downside_vol_63"] = mkt.clip(upper=0.0).rolling(63, min_periods=20).std()
    state["breadth_20"] = (returns > 0.0).rolling(20, min_periods=10).mean().mean(axis=1)
    state["avg_corr_63"] = _rolling_corr_mean(returns, window=63)
    state["drawdown_126"] = wealth / wealth.rolling(126, min_periods=30).max() - 1.0
    stress = (
        state["market_vol_20"].rank(pct=True)
        + state["avg_corr_63"].rank(pct=True)
        - state["breadth_20"].rank(pct=True)
        - state["market_mom_21"].rank(pct=True)
    )
    state["stress_score"] = ((stress - stress.min()) / (stress.max() - stress.min() + 1e-12)).clip(0.0, 1.0)
    return state.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def build_residual_factor_features(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    volume: pd.DataFrame | None,
) -> tuple[np.ndarray, list[str], pd.Index, list[str], dict[str, pd.DataFrame], pd.DataFrame]:
    tickers = list(returns.columns)
    beta = _rolling_beta(returns)
    market_wealth = (1.0 + returns.mean(axis=1)).cumprod()
    volume = volume.reindex_like(close).fillna(0.0) if volume is not None else pd.DataFrame(0.0, index=close.index, columns=tickers)
    dollar_vol = (close * volume).replace(0, np.nan)

    def beta_adjusted_mom(days: int) -> pd.DataFrame:
        stock = close.pct_change(days)
        market = market_wealth.pct_change(days)
        return stock.sub(beta.mul(market, axis=0), axis=0)

    mom_1m = close.pct_change(21)
    mom_3m = close.pct_change(63)
    mom_6m = close.pct_change(126)
    mom_12_1 = close.shift(21) / close.shift(252) - 1.0
    residual_mom_3m = beta_adjusted_mom(63)
    residual_mom_6m = beta_adjusted_mom(126)
    sector_mom_3m = _sector_neutral(mom_3m, tickers)
    reversal_1w = -close.pct_change(5)

    ma_20 = close / close.rolling(20, min_periods=10).mean() - 1.0
    ma_50 = close / close.rolling(50, min_periods=20).mean() - 1.0
    ma_200 = close / close.rolling(200, min_periods=80).mean() - 1.0
    trend_slope = close.pct_change(63) / (returns.rolling(63, min_periods=20).std() * np.sqrt(63) + 1e-12)
    hi_126 = close.rolling(126, min_periods=40).max()
    lo_126 = close.rolling(126, min_periods=40).min()
    breakout = (close - lo_126) / (hi_126 - lo_126 + 1e-12) - 0.5
    rolling_z = (close - close.rolling(63, min_periods=20).mean()) / (close.rolling(63, min_periods=20).std() + 1e-12)

    vol_20 = returns.rolling(20, min_periods=10).std()
    vol_63 = returns.rolling(63, min_periods=20).std()
    downside = returns.clip(upper=0.0).rolling(63, min_periods=20).std()
    vol_of_vol = vol_20.rolling(63, min_periods=20).std()
    vol_compression = -(vol_20 / (vol_63 + 1e-12))
    corr_cent = _corr_centrality(returns, window=126)
    avg_corr = _rolling_corr_mean(returns, window=63)
    avg_corr_frame = pd.DataFrame(np.repeat(avg_corr.values[:, None], len(tickers), axis=1), index=returns.index, columns=tickers)
    breadth = (returns > 0.0).rolling(20, min_periods=10).mean()
    sector_breadth = pd.DataFrame(0.0, index=returns.index, columns=tickers)
    sectors = pd.Series({ticker: SECTOR_MAP.get(ticker, "Other") for ticker in tickers})
    for sector in sectors.unique():
        cols = [ticker for ticker in tickers if sectors[ticker] == sector]
        sector_signal = (returns[cols] > 0.0).rolling(20, min_periods=10).mean().mean(axis=1)
        for col in cols:
            sector_breadth[col] = sector_signal

    volume_shock = np.log((volume + 1.0) / (volume.rolling(63, min_periods=20).median() + 1.0)).replace([np.inf, -np.inf], np.nan)
    liquidity = np.log(dollar_vol.rolling(20, min_periods=10).median()).replace([np.inf, -np.inf], np.nan)
    liquidity_stability = -liquidity.rolling(63, min_periods=20).std()

    frames = {
        "mom_1m": _cs_rank(mom_1m),
        "mom_3m": _cs_rank(mom_3m),
        "mom_6m": _cs_rank(mom_6m),
        "mom_12_1": _cs_rank(mom_12_1),
        "residual_mom_3m": _cs_rank(residual_mom_3m),
        "residual_mom_6m": _cs_rank(residual_mom_6m),
        "sector_neutral_mom_3m": _cs_rank(sector_mom_3m),
        "reversal_1w": _cs_rank(reversal_1w),
        "ma_20": _cs_rank(ma_20),
        "ma_50": _cs_rank(ma_50),
        "ma_200": _cs_rank(ma_200),
        "trend_slope": _cs_rank(trend_slope),
        "breakout": _cs_rank(breakout),
        "rolling_z": _cs_rank(rolling_z),
        "low_vol_20": _cs_rank(-vol_20),
        "low_vol_63": _cs_rank(-vol_63),
        "low_downside": _cs_rank(-downside),
        "low_vol_of_vol": _cs_rank(-vol_of_vol),
        "vol_compression": _cs_rank(vol_compression),
        "low_beta": _cs_rank(-beta),
        "low_corr_centrality": _cs_rank(-corr_cent),
        "breadth": _cs_rank(breadth),
        "sector_breadth": _cs_rank(sector_breadth),
        "avg_corr_state": -avg_corr_frame.rank(pct=True).fillna(0.5).sub(0.5),
        "liquidity": _cs_rank(liquidity),
        "volume_shock": _cs_rank(volume_shock),
        "liquidity_stability": _cs_rank(liquidity_stability),
    }
    names = list(frames)
    cube = np.stack([frames[name].reindex(returns.index).fillna(0.0).values for name in names], axis=2).astype(np.float32)
    cube = np.nan_to_num(cube, nan=0.0, posinf=0.0, neginf=0.0)
    return cube, names, returns.index, tickers, frames, _market_state(returns)


def residual_rank_target(close: pd.DataFrame, returns: pd.DataFrame, horizon: int) -> pd.DataFrame:
    tickers = list(returns.columns)
    future = close.shift(-horizon) / close - 1.0
    beta = _rolling_beta(returns)
    market_future = future.mean(axis=1)
    residual = future.sub(beta.mul(market_future, axis=0), axis=0)
    residual = _sector_neutral(residual, tickers)
    residual = residual.sub(residual.mean(axis=1), axis=0)
    return residual.rank(axis=1, pct=True).sub(0.5).replace([np.inf, -np.inf], np.nan).fillna(0.0)


class LinearRanker(nn.Module):
    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


def _fit_scale_cube(cube: np.ndarray, index: pd.Index, train_index: pd.Index) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_dates = set(pd.DatetimeIndex(train_index))
    rows = [i for i, date in enumerate(index) if date in train_dates]
    flat = cube[rows].reshape(-1, cube.shape[-1])
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std[std < 1e-6] = 1.0
    scaled = (cube - mean) / std
    return np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), mean, std


def _train_ranker(
    cube: np.ndarray,
    target: pd.DataFrame,
    index: pd.Index,
    train_index: pd.Index,
    cfg: RobustMetaAlphaConfig,
) -> tuple[pd.DataFrame, dict[str, float], np.ndarray]:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    train_dates = set(pd.DatetimeIndex(train_index))
    rows = [
        i
        for i, date in enumerate(index)
        if date in train_dates and i + cfg.horizon < len(index) and index[i + cfg.horizon] in train_dates
    ]
    if len(rows) < 100:
        fallback = pd.DataFrame(cube[:, :, 0], index=index, columns=target.columns)
        return fallback, {"ranker_fallback": 1.0, "train_dates": float(len(rows))}, np.zeros(cube.shape[-1])

    x_scaled, _, _ = _fit_scale_cube(cube, index, train_index)
    x_train = torch.tensor(x_scaled[rows], dtype=torch.float32)
    y_train = torch.tensor(target.iloc[rows].values.astype(np.float32), dtype=torch.float32)
    model = LinearRanker(cube.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=5e-3)
    n = len(rows)
    losses = []
    for _ in range(cfg.epochs):
        order = torch.randperm(n)
        for start in range(0, n, cfg.batch_dates):
            idx = order[start : start + cfg.batch_dates]
            pred = model(x_train[idx])
            tgt = torch.softmax(y_train[idx] / cfg.rank_temperature, dim=1)
            loss = -(tgt * torch.log_softmax(pred, dim=1)).sum(dim=1).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))

    with torch.no_grad():
        scores = model(torch.tensor(x_scaled, dtype=torch.float32)).numpy()
    alpha = pd.DataFrame(scores, index=index, columns=target.columns)
    alpha = alpha.rank(axis=1, pct=True).sub(0.5).ewm(alpha=0.20, adjust=False).mean().fillna(0.0)

    ic_vals = []
    train_pred = alpha.iloc[rows]
    train_tgt = target.iloc[rows]
    for date in train_pred.index:
        ic_vals.append(train_pred.loc[date].corr(train_tgt.loc[date], method="spearman"))
    coef = model.linear.weight.detach().numpy().reshape(-1)
    diag = {
        "ranker_fallback": 0.0,
        "train_dates": float(len(rows)),
        "train_rank_ic": float(np.nanmean(ic_vals)),
        "final_rank_loss": float(np.nanmean(losses[-max(1, min(len(losses), 20)) :])),
    }
    return alpha, diag, coef


def _causal_ic_history(alpha: pd.DataFrame, target: pd.DataFrame, horizon: int, window: int = 63) -> pd.Series:
    realized = []
    idx = pd.DatetimeIndex(alpha.index)
    for i, date in enumerate(idx):
        usable = []
        start = max(0, i - window - horizon)
        end = max(0, i - horizon)
        for j in range(start, end):
            a = alpha.iloc[j]
            y = target.iloc[j]
            if a.std() > 1e-12 and y.std() > 1e-12:
                usable.append(a.corr(y, method="spearman"))
        realized.append(float(np.nanmean(usable)) if usable else 0.0)
    return pd.Series(realized, index=idx, name="causal_ic_63").fillna(0.0)


def _top_bottom_spread(alpha_row: pd.Series, target_row: pd.Series, frac: float = 0.25) -> float:
    n = len(alpha_row)
    k = max(3, int(round(n * frac)))
    top = alpha_row.nlargest(k).index
    bottom = alpha_row.nsmallest(k).index
    return float(target_row[top].mean() - target_row[bottom].mean())


def _fit_meta_model(
    alpha: pd.DataFrame,
    target: pd.DataFrame,
    state: pd.DataFrame,
    train_index: pd.Index,
    cfg: RobustMetaAlphaConfig,
) -> tuple[pd.Series, dict[str, float]]:
    idx = alpha.index
    ic_hist = _causal_ic_history(alpha, target, cfg.horizon)
    feat = pd.DataFrame(index=idx)
    feat["signal_dispersion"] = alpha.std(axis=1)
    feat["top_bottom_alpha_spread"] = alpha.apply(lambda row: row.nlargest(max(3, len(row) // 4)).mean() - row.nsmallest(max(3, len(row) // 4)).mean(), axis=1)
    feat["signal_turnover"] = alpha.diff().abs().mean(axis=1).fillna(0.0)
    feat["causal_ic_63"] = ic_hist
    for col in ["market_vol_20", "market_vol_63", "breadth_20", "avg_corr_63", "drawdown_126", "stress_score"]:
        feat[col] = state[col].reindex(idx).fillna(0.0)

    train_dates = set(pd.DatetimeIndex(train_index))
    rows = []
    labels = []
    for i, date in enumerate(idx):
        if date not in train_dates or i + cfg.horizon >= len(idx) or idx[i + cfg.horizon] not in train_dates:
            continue
        spread = _top_bottom_spread(alpha.loc[date], target.loc[date])
        rows.append(date)
        labels.append(1 if spread > 0.0 else 0)
    if len(rows) < 80 or len(set(labels)) < 2:
        dispersion = feat["signal_dispersion"].rank(pct=True).fillna(0.5)
        return dispersion.clip(0.25, 0.75).rename("meta_confidence"), {"meta_fallback": 1.0, "meta_train_dates": float(len(rows))}

    scaler = StandardScaler().fit(feat.loc[rows].values)
    model = LogisticRegression(C=0.75, penalty="l2", solver="lbfgs", max_iter=500, random_state=cfg.seed)
    model.fit(scaler.transform(feat.loc[rows].values), np.asarray(labels))
    prob = model.predict_proba(scaler.transform(feat.values))[:, 1]
    confidence = pd.Series(prob, index=idx, name="meta_confidence").ewm(alpha=0.20, adjust=False).mean().clip(0.05, 0.95)
    train_pred = pd.Series(model.predict_proba(scaler.transform(feat.loc[rows].values))[:, 1], index=rows)
    diag = {
        "meta_fallback": 0.0,
        "meta_train_dates": float(len(rows)),
        "meta_train_positive_rate": float(np.mean(labels)),
        "meta_train_mean_probability": float(train_pred.mean()),
        "meta_train_probability_spread": float(train_pred.std()),
    }
    return confidence, diag


def _enforce_sector_cap(weights: pd.Series, cap: float) -> pd.Series:
    out = weights.clip(lower=0.0).copy()
    sectors = pd.Series({ticker: SECTOR_MAP.get(ticker, "Other") for ticker in out.index})
    for _ in range(4):
        changed = False
        for sector in sectors.unique():
            cols = [ticker for ticker in out.index if sectors[ticker] == sector]
            total = float(out[cols].sum())
            if total > cap:
                out[cols] *= cap / max(total, 1e-12)
                changed = True
        if not changed:
            break
        residual = 1.0 - float(out.sum())
        if residual > 1e-12:
            room = pd.Series(0.0, index=out.index)
            for sector in sectors.unique():
                cols = [ticker for ticker in out.index if sectors[ticker] == sector]
                room[cols] = max(cap - float(out[cols].sum()), 0.0)
            if room.sum() > 0:
                out += residual * room / room.sum()
    return out / max(float(out.sum()), 1e-12)


def robust_meta_hrp_tilt_weights(
    hrp_weights: pd.DataFrame,
    alpha: pd.DataFrame,
    confidence: pd.Series,
    state: pd.DataFrame,
    returns: pd.DataFrame,
    exp_cfg: ExperimentConfig,
    cfg: RobustMetaAlphaConfig,
) -> pd.DataFrame:
    rebalance_dates = _rebalance_dates(returns.index, cfg.rebalance)
    current = hrp_weights.iloc[0].reindex(returns.columns).fillna(1.0 / returns.shape[1])
    current = current / current.sum()
    rows = []
    mkt = returns.mean(axis=1)
    realized_vol = (mkt.rolling(20, min_periods=10).std() * np.sqrt(252)).fillna(cfg.target_vol)
    for i, date in enumerate(returns.index):
        if date in rebalance_dates and i >= exp_cfg.min_history:
            base = hrp_weights.loc[date].reindex(returns.columns).fillna(0.0)
            base = base / max(float(base.sum()), 1e-12)
            s = alpha.loc[date].reindex(returns.columns).fillna(0.0)
            z = (s - s.mean()) / (s.std() + 1e-12)
            conf = float(confidence.reindex([date]).fillna(0.5).iloc[0])
            meta_scale = float(np.clip((conf - 0.45) / 0.35, 0.0, 1.0))
            stress = float(state["stress_score"].reindex([date]).fillna(0.5).iloc[0])
            tilt = cfg.tilt_strength * meta_scale * (1.0 - 0.35 * stress)
            raw = base * np.exp(tilt * z.clip(-2.0, 2.0))
            raw = raw.clip(upper=cfg.max_weight)
            target = raw / max(float(raw.sum()), 1e-12)
            target = _enforce_sector_cap(target, cfg.sector_cap)
            exposure = min(1.0, cfg.target_vol / max(float(realized_vol.loc[date]), 1e-12))
            exposure *= 1.0 - 0.12 * stress
            exposure = float(np.clip(exposure, cfg.min_exposure, 1.0))
            target = target * exposure
            if exp_cfg.allow_cash:
                target[exp_cfg.cash_name] = 1.0 - float(target.sum())
            blended = (1.0 - cfg.smoothing) * current.reindex(target.index).fillna(0.0) + cfg.smoothing * target
            blended = blended / max(float(blended.sum()), 1e-12)
            if float(np.abs(blended - current.reindex(blended.index).fillna(0.0)).sum()) >= cfg.no_trade_band:
                current = blended
        rows.append(current.rename(date))
    return pd.DataFrame(rows).fillna(0.0)


def generate_robust_meta_alpha_weights(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    volume: pd.DataFrame | None,
    hrp_weights: pd.DataFrame,
    train_index: pd.Index,
    val_index: pd.Index,
    fold_id: str,
    exp_cfg: ExperimentConfig,
    cfg: RobustMetaAlphaConfig | None = None,
) -> tuple[OrderedDict[str, pd.DataFrame], dict[str, float]]:
    cfg = cfg or RobustMetaAlphaConfig()
    cube, names, index, tickers, frames, state = build_residual_factor_features(close, returns, volume)
    target = residual_rank_target(close, returns, cfg.horizon)
    alpha, rank_diag, coef = _train_ranker(cube, target, index, train_index, cfg)
    confidence, meta_diag = _fit_meta_model(alpha, target, state, train_index, cfg)

    weights = OrderedDict()
    weights["Robust Meta Alpha Tilt"] = robust_meta_hrp_tilt_weights(
        hrp_weights.reindex(index),
        alpha,
        confidence,
        state,
        returns.reindex(index),
        exp_cfg,
        cfg,
    )

    coef_series = pd.Series(coef, index=names).sort_values(key=lambda s: s.abs(), ascending=False)
    val_dates = pd.DatetimeIndex(val_index).intersection(index)
    val_ic = []
    for date in val_dates:
        if alpha.loc[date].std() > 1e-12 and target.loc[date].std() > 1e-12:
            val_ic.append(alpha.loc[date].corr(target.loc[date], method="spearman"))
    diag = {
        **rank_diag,
        **meta_diag,
        "validation_rank_ic": float(np.nanmean(val_ic)) if val_ic else float("nan"),
        "avg_meta_confidence": float(confidence.mean()),
        "avg_meta_scale": float(np.clip((confidence - 0.45) / 0.35, 0.0, 1.0).mean()),
        "n_features": float(len(names)),
        **{f"cfg_{k}": float(v) if isinstance(v, (int, float, bool)) else str(v) for k, v in asdict(cfg).items()},
    }
    alpha.to_csv(TABLE_DIR / f"{fold_id}_robust_meta_alpha_scores.csv")
    confidence.to_csv(TABLE_DIR / f"{fold_id}_robust_meta_confidence.csv")
    coef_series.to_csv(TABLE_DIR / f"{fold_id}_robust_meta_feature_coefficients.csv")
    (TABLE_DIR / f"{fold_id}_robust_meta_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    return weights, diag
