"""Residual momentum alpha engine with multi-horizon fusion and sparse conviction tilting.

Research question:
  Can cross-sectional residual momentum (returns orthogonalized to market and
  sector betas) produce more stable, lower-turnover alpha than raw momentum?

Architecture:
  1. Compute market-beta and sector-neutral residual returns (causal, rolling).
  2. Build residual momentum features across five horizons (5d–252d).
  3. Select feature weights by Spearman IC on the validation fold only.
  4. Train a small neural cross-sectional ranker on the training fold.
  5. Blend neural output with IC-weighted feature fusion for robustness.
  6. Tilt HRP weights using only high-conviction signals (sparse).
  7. Scale portfolio exposure via realized-volatility targeting.

No test-fold data is used at any fitting step.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from advanced_experts import _rebalance_dates, _rolling_corr_mean
from config import ExperimentConfig, SECTOR_MAP


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HORIZONS: list[int] = [5, 21, 63, 126, 252]  # 1w, 1m, 3m, 6m, 12m


# ---------------------------------------------------------------------------
# 1.  Residual return computation
# ---------------------------------------------------------------------------

def _cs_rank(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rank(axis=1, pct=True).sub(0.5).fillna(0.0)


def compute_market_residual_returns(
    returns: pd.DataFrame,
    window: int = 126,
    min_periods: int = 40,
) -> pd.DataFrame:
    """Rolling OLS market-beta neutralization.

    At each date, beta = cov(stock, market) / var(market) computed over a
    trailing window. The residual is r_stock - beta * r_market. Beta is
    clipped to [-3, 3] to guard against numerical outliers.
    """
    market = returns.mean(axis=1)
    mvar = market.rolling(window, min_periods=min_periods).var()
    residuals = returns.copy().astype(float)
    for col in returns.columns:
        cov = returns[col].rolling(window, min_periods=min_periods).cov(market)
        beta = (cov / (mvar + 1e-12)).clip(-3.0, 3.0).fillna(1.0)
        residuals[col] = returns[col] - beta * market
    return residuals.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def compute_sector_residual_returns(
    market_residuals: pd.DataFrame,
) -> pd.DataFrame:
    """Cross-sectional sector demeaning applied to already-market-neutralized residuals.

    For each date, subtract the equal-weighted sector mean from each stock
    in that sector. Sectors with a single stock are left unchanged.
    This isolates stock-specific alpha beyond both market and sector trends.
    """
    sector_series = pd.Series({t: SECTOR_MAP.get(t, "Other") for t in market_residuals.columns})
    out = market_residuals.copy()
    for sec in sector_series.unique():
        cols = [t for t in market_residuals.columns if sector_series[t] == sec]
        if len(cols) >= 2:
            sec_mean = market_residuals[cols].mean(axis=1)
            out[cols] = market_residuals[cols].sub(sec_mean, axis=0)
    return out.fillna(0.0)


# ---------------------------------------------------------------------------
# 2.  Multi-horizon residual momentum features
# ---------------------------------------------------------------------------

def _cumulative_residual(residuals: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Cumulative residual return over `horizon` days using log-sum for stability."""
    min_p = max(int(horizon * 0.50), 5)
    log_res = np.log1p(residuals.clip(-0.50, 2.0))
    return np.expm1(log_res.rolling(horizon, min_periods=min_p).sum())


def build_residual_momentum_features(
    close: pd.DataFrame,
    returns: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build the full residual momentum feature set.

    All features are cross-sectionally ranked to [−0.5, +0.5].

    Residual features:
      res_mom_{H}d      — cumulative residual return over H days, CS-ranked
      res_mom_12_1      — 12m residual minus last-month (skip-month momentum)
      res_trend_persist — fraction of positive-residual days over 63d
      res_sharpe_63     — 63-day residual Sharpe (annualized), CS-ranked
      res_low_vol       — negative 63d residual vol (low-vol tilt)

    Raw features (for ablation / IC comparison):
      raw_mom_{H}d      — raw price momentum over H days, CS-ranked
      raw_reversal_5d   — 5-day raw reversal signal
    """
    mkt_res = compute_market_residual_returns(returns)
    sec_res = compute_sector_residual_returns(mkt_res)

    feats: dict[str, pd.DataFrame] = {}

    # --- Residual momentum horizons ---
    for h in HORIZONS:
        feats[f"res_mom_{h}d"] = _cs_rank(_cumulative_residual(sec_res, h))

    # --- Skip-month (12-1) residual ---
    log_res = np.log1p(sec_res.clip(-0.50, 2.0))
    cum_12m = log_res.rolling(252, min_periods=150).sum()
    cum_1m = log_res.rolling(21, min_periods=10).sum()
    feats["res_mom_12_1"] = _cs_rank(np.expm1(cum_12m.shift(21) - cum_1m))

    # --- Trend persistence ---
    persist = sec_res.rolling(63, min_periods=20).apply(
        lambda x: float((x > 0).mean()), raw=True
    )
    feats["res_trend_persist"] = _cs_rank(persist)

    # --- Residual Sharpe (63d) ---
    r_mean = sec_res.rolling(63, min_periods=20).mean()
    r_std = sec_res.rolling(63, min_periods=20).std()
    feats["res_sharpe_63"] = _cs_rank((r_mean / (r_std + 1e-12)) * np.sqrt(252))

    # --- Residual low-vol ---
    feats["res_low_vol"] = _cs_rank(-r_std)

    # --- Raw momentum (for comparison / blending) ---
    for h in HORIZONS:
        feats[f"raw_mom_{h}d"] = _cs_rank(close.pct_change(h))
    feats["raw_reversal_5d"] = _cs_rank(-close.pct_change(5))

    return {k: v.fillna(0.0) for k, v in feats.items()}


# ---------------------------------------------------------------------------
# 3.  Validation-IC feature weighting
# ---------------------------------------------------------------------------

def _compute_feature_val_ic(
    features: dict[str, pd.DataFrame],
    close: pd.DataFrame,
    val_index: pd.Index,
    horizon: int,
) -> dict[str, float]:
    """Spearman IC for each feature against future cross-sectional residual return.

    Uses only validation dates where the horizon-ahead date also falls within
    the validation (or earlier) period, preventing any look-ahead into the test
    fold even at the boundary.
    """
    val_dates = sorted(pd.DatetimeIndex(val_index))
    # Drop last `horizon` dates to avoid boundary leakage
    safe_val_dates = set(val_dates[:-horizon]) if len(val_dates) > horizon else set(val_dates)

    future_raw = close.pct_change(horizon).shift(-horizon)
    future_residual = future_raw.sub(future_raw.mean(axis=1), axis=0)
    target = future_residual.rank(axis=1, pct=True).sub(0.5)

    ic_by_feature: dict[str, float] = {}
    for name, feat in features.items():
        ics: list[float] = []
        for date in feat.index:
            if date not in safe_val_dates:
                continue
            if date not in target.index:
                continue
            f_row = feat.loc[date].replace([np.inf, -np.inf], np.nan)
            t_row = target.loc[date].replace([np.inf, -np.inf], np.nan)
            valid = f_row.notna() & t_row.notna()
            if int(valid.sum()) < 5:
                continue
            ics.append(float(f_row[valid].corr(t_row[valid], method="spearman")))
        ic_by_feature[name] = float(np.nanmean(ics)) if ics else 0.0

    return ic_by_feature


def _ic_weighted_fusion(
    features: dict[str, pd.DataFrame],
    ic_weights: dict[str, float],
    feature_names: list[str],
) -> pd.DataFrame:
    """Combine features using positive-IC weights (softmax-normalized)."""
    weights = np.array(
        [max(ic_weights.get(name, 0.0), 0.0) for name in feature_names],
        dtype=float,
    )
    if weights.sum() < 1e-8:
        weights = np.ones(len(feature_names))
    weights /= weights.sum()

    first = features[feature_names[0]]
    result = pd.DataFrame(0.0, index=first.index, columns=first.columns)
    for w, name in zip(weights, feature_names):
        if name in features:
            result += w * features[name].fillna(0.0)
    return result.fillna(0.0)


# ---------------------------------------------------------------------------
# 4.  Neural cross-sectional ranker
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ResidualAlphaConfig:
    """Configuration for the residual alpha model."""
    residual_feature_names: tuple[str, ...] = (
        "res_mom_5d", "res_mom_21d", "res_mom_63d", "res_mom_126d", "res_mom_252d",
        "res_mom_12_1", "res_trend_persist", "res_sharpe_63", "res_low_vol",
        "raw_mom_21d", "raw_mom_63d", "raw_reversal_5d",
    )
    hidden: int = 48
    epochs: int = 100
    lr: float = 8e-4
    batch_dates: int = 32
    target_temperature: float = 0.03
    horizon: int = 21
    dropout: float = 0.10
    weight_decay: float = 2e-3
    neural_blend: float = 0.55   # fraction of neural vs IC-weighted fusion
    ewm_alpha: float = 0.20      # EWM smoothing on output predictions
    seed: int = 42


class ResidualCrossSectionalRanker(nn.Module):
    def __init__(self, n_features: int, hidden: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# 5.  Main training function
# ---------------------------------------------------------------------------

def train_residual_alpha(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    train_index: pd.Index,
    val_index: pd.Index,
    cfg: ResidualAlphaConfig | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Train the residual alpha model on the training fold.

    Steps:
      1. Build residual momentum feature cube.
      2. Compute per-feature Spearman IC on validation fold → IC weights.
      3. Build IC-weighted feature fusion (deterministic baseline).
      4. Train neural ranker on training fold with horizon-ahead residual target.
      5. Blend neural output (cfg.neural_blend) with IC-weighted fusion.
      6. Apply EWM smoothing to reduce turnover on predictions.

    Returns (alpha_scores, diagnostics). alpha_scores is a DataFrame indexed
    by the full date range; only use test-fold rows in production.
    """
    cfg = cfg or ResidualAlphaConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    features = build_residual_momentum_features(close, returns)
    feature_names = [n for n in cfg.residual_feature_names if n in features]

    # Step 2: IC weights from validation fold
    val_ic = _compute_feature_val_ic(features, close, val_index, cfg.horizon)

    # Step 3: IC-weighted fusion (no neural, pure interpretable baseline)
    fused_signal = _ic_weighted_fusion(features, val_ic, feature_names)
    fused_ranked = fused_signal.rank(axis=1, pct=True).sub(0.5).fillna(0.0)

    # Step 4: Neural model
    index = returns.index
    tickers = list(returns.columns)
    cube = np.stack(
        [features[name].reindex(index).fillna(0.0).values for name in feature_names],
        axis=2,
    ).astype(np.float32)
    cube = np.nan_to_num(cube, nan=0.0, posinf=0.0, neginf=0.0)

    future_raw = close.shift(-cfg.horizon) / close - 1.0
    residual_future = future_raw.sub(future_raw.mean(axis=1), axis=0)
    y_rank = residual_future.rank(axis=1, pct=True).sub(0.5).fillna(0.0)

    train_set = set(pd.DatetimeIndex(train_index))
    train_rows = [
        i for i, date in enumerate(index)
        if i + cfg.horizon < len(index)
        and date in train_set
        and index[i + cfg.horizon] in train_set
    ]

    if len(train_rows) < 80:
        diag = {
            "train_dates": float(len(train_rows)),
            "fallback": 1.0,
            "val_ic_by_feature": val_ic,
        }
        return fused_ranked.ewm(alpha=cfg.ewm_alpha, adjust=False).mean(), diag

    # Normalize using training statistics only
    x_train = cube[train_rows]
    mean = x_train.reshape(-1, x_train.shape[-1]).mean(axis=0)
    std = x_train.reshape(-1, x_train.shape[-1]).std(axis=0)
    std[std < 1e-6] = 1.0
    x_all = (cube - mean) / std

    x_t = torch.tensor(x_all[train_rows], dtype=torch.float32)
    y_t = torch.tensor(y_rank.iloc[train_rows].values.astype(np.float32), dtype=torch.float32)

    model = ResidualCrossSectionalRanker(len(feature_names), cfg.hidden, cfg.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.1)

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
        scheduler.step()

    with torch.no_grad():
        neural_raw = model(torch.tensor(x_all, dtype=torch.float32)).numpy()

    neural_pred = pd.DataFrame(neural_raw, index=index, columns=tickers)
    neural_pred = neural_pred.rank(axis=1, pct=True).sub(0.5).fillna(0.0)

    # Diagnostics: train IC
    train_ics = []
    for i in train_rows:
        date = index[i]
        a = neural_pred.loc[date]
        t = y_rank.iloc[i]
        valid = a.notna() & t.notna()
        if int(valid.sum()) >= 5:
            train_ics.append(float(a[valid].corr(t[valid], method="spearman")))

    # Step 5: Blend neural with IC-weighted fusion
    blend = cfg.neural_blend
    final_pred = blend * neural_pred + (1.0 - blend) * fused_ranked
    final_pred = final_pred.rank(axis=1, pct=True).sub(0.5).fillna(0.0)

    top_features = sorted(val_ic.items(), key=lambda x: -abs(x[1]))[:5]
    diag = {
        "train_dates": float(len(train_rows)),
        "train_ic_mean": float(np.nanmean(train_ics)) if train_ics else float("nan"),
        "val_ic_by_feature": val_ic,
        "top_features_by_val_ic": top_features,
        "neural_blend": blend,
        "fallback": 0.0,
    }

    return final_pred.ewm(alpha=cfg.ewm_alpha, adjust=False).mean(), diag


# ---------------------------------------------------------------------------
# 6.  Sparse conviction tilting
# ---------------------------------------------------------------------------

def sparse_conviction_tilt(
    hrp_weights: pd.DataFrame,
    alpha_scores: pd.DataFrame,
    returns: pd.DataFrame,
    cfg: ExperimentConfig,
    top_k: int = 10,
    tilt_strength: float = 0.55,
    confidence_threshold: float = 0.50,
    max_weight: float = 0.15,
    smoothing: float = 0.20,
    no_trade_band: float = 0.08,
    rebalance_rule: str = "W-FRI",
) -> pd.DataFrame:
    """Tilt HRP weights only where alpha conviction is high.

    Algorithm at each rebalance date:
      1. Compute cross-sectional z-score of alpha signal.
      2. Identify high-conviction stocks: |z| > confidence_threshold.
      3. Among high-conviction stocks, select the top_k by |z|.
      4. Apply exponential tilting: w_i = w_hrp_i * exp(tilt_strength * z_i).
      5. Stocks outside the selected set stay at their HRP weights.
      6. Clip, normalize, apply allocation inertia, and enforce no-trade band.

    Result: only high-signal names are actively tilted; the rest ride HRP.
    This reduces noise and turnover compared to full cross-sectional tilting.
    """
    rebalance_dates = _rebalance_dates(returns.index, rebalance_rule)
    n = returns.shape[1]
    current = hrp_weights.iloc[0].reindex(returns.columns).fillna(1.0 / n)
    current = current / current.sum()
    rows = []

    for i, date in enumerate(returns.index):
        if date in rebalance_dates and i >= cfg.min_history:
            base = hrp_weights.loc[date].reindex(returns.columns).fillna(0.0)
            base = base / max(float(base.sum()), 1e-12)

            s = alpha_scores.loc[date].reindex(returns.columns).fillna(0.0)
            mu, sigma = float(s.mean()), float(s.std())

            if sigma < 1e-6:
                target = base.copy()
            else:
                z = (s - mu) / sigma
                conviction_mask = z.abs() > confidence_threshold
                n_convicted = int(conviction_mask.sum())

                if n_convicted < 2:
                    # Too few conviction names: apply light full-universe tilt
                    z_clipped = z.clip(-2.0, 2.0)
                    raw = base * np.exp(tilt_strength * 0.5 * z_clipped)
                else:
                    # Select top_k by absolute z within high-conviction set
                    top_names = z[conviction_mask].abs().sort_values(ascending=False).head(top_k).index
                    raw = base.copy()
                    z_sel = z[top_names].clip(-2.5, 2.5)
                    raw[top_names] = base[top_names] * np.exp(tilt_strength * z_sel)

                raw = raw.clip(lower=0.0, upper=max_weight)
                target = raw / max(float(raw.sum()), 1e-12)

            blended = (1.0 - smoothing) * current + smoothing * target
            blended = blended / max(float(blended.sum()), 1e-12)
            if float(np.abs(blended - current).sum()) >= no_trade_band:
                current = blended

        rows.append(current.rename(date))

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 7.  Volatility targeting
# ---------------------------------------------------------------------------

def volatility_targeted_weights(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    cfg: ExperimentConfig,
    target_vol: float = 0.14,
    realized_vol_window: int = 21,
    min_exposure: float = 0.30,
    max_exposure: float = 1.00,
    correlation_threshold: float = 0.65,
    breadth_threshold: float = 0.40,
    corr_window: int = 42,
) -> pd.DataFrame:
    """Scale portfolio aggressiveness using realized volatility.

    Three overlays (applied multiplicatively to the risky-asset exposure):
      1. Vol targeting: exposure = clip(target_vol / realized_vol, min, max).
      2. Correlation spike (avg pairwise corr > threshold): reduce by 15%.
      3. Breadth collapse (fraction positive < threshold): reduce by 10%.

    The scaling factor is EWM-smoothed to avoid whipsaw rebalancing.
    Cash absorbs the difference to keep weights summing to 1.
    """
    mkt = returns.mean(axis=1)
    realized_vol = mkt.rolling(realized_vol_window, min_periods=10).std() * np.sqrt(252)
    exposure = (target_vol / (realized_vol + 1e-12)).clip(min_exposure, max_exposure).fillna(1.0)

    avg_corr = _rolling_corr_mean(returns, window=corr_window)
    exposure = exposure.where(avg_corr < correlation_threshold, exposure * 0.85)

    breadth = (returns > 0).mean(axis=1).rolling(10, min_periods=5).mean()
    exposure = exposure.where(breadth > breadth_threshold, exposure * 0.90)

    # Smooth to dampen noise in the scaling signal
    exposure = exposure.ewm(alpha=0.25, adjust=False).mean().clip(min_exposure, max_exposure)

    risky_cols = [c for c in weights.columns if c != cfg.cash_name]
    out = weights.copy()
    out[cfg.cash_name] = 0.0  # ensure cash column exists before the loop
    for date in weights.index:
        if date not in exposure.index:
            continue
        scale = float(exposure.loc[date])
        out.loc[date, risky_cols] = weights.loc[date, risky_cols] * scale
        out.loc[date, cfg.cash_name] = max(1.0 - float(out.loc[date, risky_cols].sum()), 0.0)

    return out.fillna(0.0)


# ---------------------------------------------------------------------------
# 8.  IC diagnostic (for attribution, never for fitting)
# ---------------------------------------------------------------------------

def residual_alpha_ic_summary(
    alpha: pd.DataFrame,
    close: pd.DataFrame,
    dates: pd.Index,
    horizon: int = 21,
) -> dict[str, float]:
    """Cross-sectional Spearman IC on specified dates. Diagnostic only."""
    future_raw = close.shift(-horizon) / close - 1.0
    residual = future_raw.sub(future_raw.mean(axis=1), axis=0)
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
        return {"IC Mean": float("nan"), "IC Std": float("nan"),
                "IC IR": float("nan"), "IC Positive Fraction": float("nan"),
                "IC Observations": 0.0}
    arr = np.asarray(vals, dtype=float)
    return {
        "IC Mean": float(np.nanmean(arr)),
        "IC Std": float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "IC IR": float(np.nanmean(arr) / (np.nanstd(arr, ddof=1) + 1e-12)) if len(arr) > 1 else float("nan"),
        "IC Positive Fraction": float(np.nanmean(arr > 0.0)),
        "IC Observations": float(len(arr)),
    }


# ---------------------------------------------------------------------------
# 9.  Main entrypoint
# ---------------------------------------------------------------------------

def generate_residual_alpha_weights(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    volume: pd.DataFrame | None,
    hrp_weights: pd.DataFrame,
    train_index: pd.Index,
    val_index: pd.Index,
    fold_id: str,
    cfg: ExperimentConfig,
    alpha_cfg: ResidualAlphaConfig | None = None,
    seeds: tuple[int, ...] = (42, 137, 271),
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Build residual alpha strategies. Returns weight dict and diagnostics.

    Strategies produced:
      "Residual Alpha Tilt"       — residual alpha + full HRP tilt (standard)
      "Sparse Conviction Tilt"    — sparse top-K conviction tilt only
      "Residual Alpha Vol Target" — residual alpha tilt + volatility targeting
      "Sparse Conv Vol Target"    — sparse tilt + volatility targeting

    Each seed variant trains independently; their alpha predictions are averaged
    for ensemble stability before constructing weights. This avoids single-seed
    fragility without making the model materially more complex.
    """
    from alpha_forecast import hrp_alpha_tilt_weights

    alpha_cfg = alpha_cfg or ResidualAlphaConfig()

    # Ensemble over seeds to reduce single-seed fragility
    alpha_list: list[pd.DataFrame] = []
    diags: list[dict] = []
    for seed in seeds:
        seed_cfg = ResidualAlphaConfig(
            **{k: (seed if k == "seed" else getattr(alpha_cfg, k))
               for k in alpha_cfg.__dataclass_fields__}
        )
        a, d = train_residual_alpha(close, returns, train_index, val_index, seed_cfg)
        alpha_list.append(a)
        diags.append(d)

    # Average and re-rank across seeds
    alpha_avg = sum(alpha_list) / len(alpha_list)
    alpha_scores = alpha_avg.rank(axis=1, pct=True).sub(0.5).fillna(0.0)

    # Merge diagnostics (take first seed as representative, note ensemble)
    diag = diags[0]
    diag["ensemble_seeds"] = list(seeds)
    diag["n_seeds"] = len(seeds)

    # Strategy 1: Full HRP tilt with residual alpha
    residual_tilt = hrp_alpha_tilt_weights(
        hrp_weights, alpha_scores, returns, cfg,
        tilt_strength=0.65, max_weight=0.16, smoothing=0.22, no_trade_band=0.09,
    )

    # Strategy 2: Sparse conviction tilt (top-10 only)
    sparse_tilt = sparse_conviction_tilt(
        hrp_weights, alpha_scores, returns, cfg,
        top_k=10, tilt_strength=0.55, confidence_threshold=0.50,
        max_weight=0.15, smoothing=0.20, no_trade_band=0.08,
    )

    # Strategy 3: Residual alpha tilt + vol targeting
    res_vol_target = volatility_targeted_weights(
        residual_tilt, returns, cfg, target_vol=0.14,
    )

    # Strategy 4: Sparse + vol targeting
    sparse_vol_target = volatility_targeted_weights(
        sparse_tilt, returns, cfg, target_vol=0.14,
    )

    weights = {
        "Residual Alpha Tilt": residual_tilt,
        "Sparse Conviction Tilt": sparse_tilt,
        "Residual Alpha Vol Target": res_vol_target,
        "Sparse Conv Vol Target": sparse_vol_target,
    }

    return weights, diag
