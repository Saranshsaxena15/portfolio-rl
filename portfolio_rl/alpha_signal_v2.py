"""Enhanced alpha signal v2 — focused GBT ranker.

Attribution analysis of the residual alpha model (phase 6) showed:
  - 126d residual momentum: IC = +0.033, IC-IR = 0.36, positive 62.7% of folds
  - 63d momentum (raw and residual): IC = -0.076 to -0.096 — actively harmful
  - All short/medium horizon signals are near zero or negative on average
  - The existing model is being hurt by including harmful 63d features

Design principles:
  1. Focus on the one signal that consistently works: 126d residual momentum.
  2. Add genuinely new orthogonal signals not in the current model:
       - 52-week high ratio (George & Hwang 2004 anchoring effect)
       - Amihud illiquidity (Amihud 2002 liquidity risk premium)
       - Return skewness / max-return (lottery demand, Conrad et al. 2013)
  3. Use validation-IC filtering with threshold >= 0 to automatically exclude
     harmful features (e.g. 63d momentum) each fold.
  4. Replace the MLP with HistGradientBoostingRegressor, which handles
     feature interactions and is more robust on small tabular data.
  5. Keep the architecture simple — no ensembles, graphs, or regime models.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from advanced_experts import _cs_rank, _rebalance_dates, build_factor_scores
from alpha_forecast import _rolling_beta, hrp_alpha_tilt_weights
from config import ExperimentConfig
from residual_alpha import (
    _compute_feature_val_ic,
    _cumulative_residual,
    compute_market_residual_returns,
    compute_sector_residual_returns,
    sparse_conviction_tilt,
    volatility_targeted_weights,
)


# ---------------------------------------------------------------------------
# 1.  Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EnhancedAlphaConfig:
    horizon: int = 21          # prediction target horizon (days)
    n_estimators: int = 500    # max GBT trees (early stopping usually cuts this)
    max_depth: int = 4
    learning_rate: float = 0.02
    min_samples_leaf: int = 8
    l2_regularization: float = 2.0
    ic_threshold: float = 0.0  # drop features with validation IC below this
    ic_blend: float = 0.35     # weight of IC-weighted fusion in final blend
    ewm_alpha: float = 0.20
    seed: int = 42


# ---------------------------------------------------------------------------
# 2.  Feature engineering
# ---------------------------------------------------------------------------

def _rank_cs(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rank(axis=1, pct=True).sub(0.5).fillna(0.0)


def build_v2_features(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    volume: pd.DataFrame | None,
) -> dict[str, pd.DataFrame]:
    """Extended feature set combining existing factors with new signals.

    Groups:
      A. Existing composite factor scores (momentum, reversal, low-vol, trend)
      B. Residual momentum at horizons shown to have positive IC (126d, 12-1)
      C. 52-week high/low ratio — price anchoring, new signal
      D. Amihud illiquidity — liquidity risk premium, new signal
      E. Return higher moments — lottery demand (skewness, max return), new
      F. Volume momentum — dollar volume trend, new signal
      G. Beta (low-beta tilt)
    """
    feats: dict[str, pd.DataFrame] = {}

    # --- A. Composite factor scores (regime-blended) ---
    scores = build_factor_scores(close, returns, volume)
    feats["factor_momentum"] = scores["momentum"]
    feats["factor_reversal"] = scores["mean_reversion"]
    feats["factor_low_vol"] = scores["low_vol"]
    feats["factor_trend"] = scores["trend_breakout"]

    # --- B. Residual momentum (market + sector neutralized) ---
    mkt_res = compute_market_residual_returns(returns)
    sec_res = compute_sector_residual_returns(mkt_res)

    # 126d: highest IC from attribution analysis
    feats["res_mom_126d"] = _cs_rank(_cumulative_residual(sec_res, 126))

    # skip-month (12-1): second best IC from attribution
    log_r = np.log1p(sec_res.clip(-0.50, 2.0))
    cum_12m = log_r.rolling(252, min_periods=150).sum()
    cum_1m = log_r.rolling(21, min_periods=10).sum()
    feats["res_mom_12_1"] = _cs_rank(np.expm1(cum_12m.shift(21) - cum_1m))

    # raw 5d: slightly positive IC on average
    feats["raw_mom_5d"] = _cs_rank(close.pct_change(5))

    # 5d reversal: orthogonal to momentum
    feats["raw_reversal_5d"] = _cs_rank(-close.pct_change(5))

    # --- C. 52-week high / low ratio (George & Hwang 2004) ---
    high_252 = close.rolling(252, min_periods=120).max()
    low_252 = close.rolling(252, min_periods=120).min()
    # Near 52w high → positive anchoring momentum
    feats["ratio_52w_high"] = _cs_rank(close / (high_252 + 1e-12))
    # Distance from 52w low → recovery / mean-reversion signal
    feats["dist_52w_low"] = _cs_rank(
        (close - low_252) / (high_252 - low_252 + 1e-12)
    )

    # --- D. Amihud illiquidity (Amihud 2002) ---
    if volume is not None:
        dv = (close * volume.reindex_like(close).fillna(0.0)).replace(0, np.nan)
        amihud = (returns.abs() / (dv + 1e-12)).rolling(21, min_periods=10).mean()
        feats["amihud_low_illiquidity"] = _cs_rank(-amihud)  # low illiquidity = better
        log_dv_fast = np.log(dv.rolling(5, min_periods=3).mean().replace(0, np.nan) + 1e-12)
        log_dv_slow = np.log(dv.rolling(63, min_periods=20).mean().replace(0, np.nan) + 1e-12)
        feats["volume_momentum"] = _cs_rank(log_dv_fast - log_dv_slow)
    else:
        feats["amihud_low_illiquidity"] = pd.DataFrame(
            0.0, index=returns.index, columns=returns.columns
        )
        feats["volume_momentum"] = pd.DataFrame(
            0.0, index=returns.index, columns=returns.columns
        )

    # --- E. Return higher moments (lottery demand) ---
    # Max single-day return in 21d: high = lottery, predicts underperformance
    feats["max_ret_21d"] = _cs_rank(-returns.rolling(21, min_periods=10).max())
    # 63d return skewness: negative skew → risk premium → higher expected return
    feats["return_skew_63d"] = _cs_rank(-returns.rolling(63, min_periods=20).skew())

    # --- F. Beta (low-beta premium) ---
    beta = _rolling_beta(returns)
    feats["beta_rank"] = _rank_cs(-beta)

    return {
        k: v.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        for k, v in feats.items()
    }


# ---------------------------------------------------------------------------
# 3.  Validation-IC feature selection
# ---------------------------------------------------------------------------

def _select_features_by_ic(
    features: dict[str, pd.DataFrame],
    val_ic: dict[str, float],
    threshold: float,
) -> list[str]:
    """Return feature names with val IC >= threshold, sorted by descending IC."""
    selected = [
        (name, ic) for name, ic in val_ic.items()
        if name in features and ic >= threshold
    ]
    selected.sort(key=lambda x: -x[1])
    names = [name for name, _ in selected]
    if len(names) < 3:
        # fallback: keep all features rather than have too few
        names = list(features.keys())
    return names


# ---------------------------------------------------------------------------
# 4.  Training (GBT + IC-weighted fusion)
# ---------------------------------------------------------------------------

def train_v2_alpha(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    volume: pd.DataFrame | None,
    train_index: pd.Index,
    val_index: pd.Index,
    cfg: EnhancedAlphaConfig | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Train the v2 alpha model.

    Steps:
      1. Build the v2 feature set.
      2. Compute per-feature Spearman IC on validation fold (causal, no test data).
      3. Keep only features with IC >= cfg.ic_threshold.
      4. Build IC-weighted feature fusion using selected features.
      5. Train HistGradientBoostingRegressor on training fold.
      6. Blend GBT (1 - ic_blend) with IC-fusion (ic_blend) for robustness.
      7. EWM-smooth predictions to reduce turnover.

    The validation IC step removes harmful features (like 63d momentum) each fold,
    adapting to the current regime without using test data.
    """
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.preprocessing import QuantileTransformer
        _has_hist_gbt = True
    except ImportError:
        from sklearn.ensemble import GradientBoostingRegressor
        _has_hist_gbt = False

    cfg = cfg or EnhancedAlphaConfig()
    np.random.seed(cfg.seed)

    features = build_v2_features(close, returns, volume)
    all_names = list(features.keys())

    # Step 2: validation-IC feature selection
    val_ic = _compute_feature_val_ic(features, close, val_index, cfg.horizon)
    selected = _select_features_by_ic(features, val_ic, cfg.ic_threshold)
    dropped = [n for n in all_names if n not in selected]

    # Step 3: IC-weighted fusion on selected features
    ic_pos = {n: max(val_ic.get(n, 0.0), 1e-6) for n in selected}
    w_sum = sum(ic_pos.values())
    ic_weights = np.array([ic_pos[n] / w_sum for n in selected])
    ic_fused = sum(w * features[n].fillna(0.0) for w, n in zip(ic_weights, selected))
    ic_fused_ranked = ic_fused.rank(axis=1, pct=True).sub(0.5).fillna(0.0)

    # Build feature cube for selected features
    index = returns.index
    tickers = list(returns.columns)
    cube = np.stack(
        [features[n].reindex(index).fillna(0.0).values for n in selected],
        axis=2,
    ).astype(np.float32)  # (n_dates, n_stocks, n_features)

    # Training target: cross-sectional rank of horizon-ahead residual return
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

    if len(train_rows) < 60:
        diag = {
            "fallback": 1.0, "train_dates": float(len(train_rows)),
            "selected_features": selected, "val_ic": val_ic,
        }
        return ic_fused_ranked.ewm(alpha=cfg.ewm_alpha, adjust=False).mean(), diag

    # Flatten to (n_train_obs * n_stocks, n_features)
    X = np.concatenate([cube[i] for i in train_rows], axis=0)
    y = np.concatenate([y_rank.iloc[i].values for i in train_rows], axis=0)
    valid_mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[valid_mask], y[valid_mask]

    # Quantile-transform features for better GBT splits
    qt = QuantileTransformer(output_distribution="normal", random_state=cfg.seed, n_quantiles=min(500, len(X)))
    X_scaled = qt.fit_transform(X)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if _has_hist_gbt:
            gbt = HistGradientBoostingRegressor(
                max_iter=cfg.n_estimators,
                max_depth=cfg.max_depth,
                learning_rate=cfg.learning_rate,
                min_samples_leaf=cfg.min_samples_leaf,
                l2_regularization=cfg.l2_regularization,
                random_state=cfg.seed,
                early_stopping=True,
                validation_fraction=0.10,
                n_iter_no_change=25,
                verbose=0,
            )
        else:
            from sklearn.ensemble import GradientBoostingRegressor
            gbt = GradientBoostingRegressor(
                n_estimators=min(cfg.n_estimators, 200),
                max_depth=cfg.max_depth,
                learning_rate=cfg.learning_rate,
                min_samples_leaf=cfg.min_samples_leaf,
                subsample=0.70,
                random_state=cfg.seed,
            )
        gbt.fit(X_scaled, y)

    # Predict on all dates
    n_dates, n_stocks, n_feats = cube.shape
    X_all = cube.reshape(n_dates * n_stocks, n_feats)
    X_all_scaled = qt.transform(X_all)
    gbt_flat = gbt.predict(X_all_scaled)
    gbt_scores = pd.DataFrame(
        gbt_flat.reshape(n_dates, n_stocks),
        index=index, columns=tickers,
    )
    gbt_ranked = gbt_scores.rank(axis=1, pct=True).sub(0.5).fillna(0.0)

    # Blend: (1 - ic_blend) * GBT + ic_blend * IC-fusion
    final_pred = (1.0 - cfg.ic_blend) * gbt_ranked + cfg.ic_blend * ic_fused_ranked
    final_pred = final_pred.rank(axis=1, pct=True).sub(0.5).fillna(0.0)

    # Diagnostics: training IC
    train_ics = []
    for i in train_rows:
        date = index[i]
        a = gbt_ranked.loc[date]
        t = y_rank.iloc[i]
        valid = a.notna() & t.notna()
        if int(valid.sum()) >= 5:
            train_ics.append(float(a[valid].corr(t[valid], method="spearman")))

    # Feature importance (HistGradientBoostingRegressor doesn't expose
    # feature_importances_ directly; fall back to uniform weights)
    raw_importances = getattr(gbt, "feature_importances_", None)
    if raw_importances is None:
        raw_importances = np.ones(len(selected)) / len(selected)
    feat_imp = dict(zip(selected, raw_importances))
    top_feats = sorted(feat_imp.items(), key=lambda x: -x[1])[:8]

    n_iter = getattr(gbt, "n_iter_", getattr(gbt, "n_estimators_", cfg.n_estimators))
    diag = {
        "fallback": 0.0,
        "train_dates": float(len(train_rows)),
        "n_selected_features": len(selected),
        "selected_features": selected,
        "dropped_features": dropped,
        "train_ic_mean": float(np.nanmean(train_ics)) if train_ics else float("nan"),
        "val_ic_by_feature": {k: round(v, 4) for k, v in val_ic.items()},
        "feature_importance_top8": top_feats,
        "gbt_n_iter": n_iter,
    }
    return final_pred.ewm(alpha=cfg.ewm_alpha, adjust=False).mean(), diag


# ---------------------------------------------------------------------------
# 5.  Main entrypoint
# ---------------------------------------------------------------------------

def generate_v2_alpha_weights(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    volume: pd.DataFrame | None,
    hrp_weights: pd.DataFrame,
    train_index: pd.Index,
    val_index: pd.Index,
    fold_id: str,
    cfg: ExperimentConfig,
    alpha_cfg: EnhancedAlphaConfig | None = None,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Build v2 enhanced alpha strategies.

    Strategies produced:
      "V2 Alpha Tilt"        — GBT alpha + HRP tilt (primary comparison vs HRP Alpha Tilt)
      "V2 Sparse Tilt"       — GBT alpha + sparse conviction top-10
      "V2 Alpha Vol Target"  — GBT alpha + 14% vol targeting
    """
    alpha_cfg = alpha_cfg or EnhancedAlphaConfig()
    alpha_scores, diag = train_v2_alpha(
        close, returns, volume, train_index, val_index, alpha_cfg
    )

    v2_tilt = hrp_alpha_tilt_weights(
        hrp_weights, alpha_scores, returns, cfg,
        tilt_strength=0.65, max_weight=0.16, smoothing=0.22, no_trade_band=0.09,
    )
    v2_sparse = sparse_conviction_tilt(
        hrp_weights, alpha_scores, returns, cfg,
        top_k=10, tilt_strength=0.55, confidence_threshold=0.50,
        max_weight=0.15, smoothing=0.20, no_trade_band=0.08,
    )
    v2_vol_target = volatility_targeted_weights(
        v2_tilt, returns, cfg, target_vol=0.14,
    )

    return {
        "V2 Alpha Tilt": v2_tilt,
        "V2 Sparse Tilt": v2_sparse,
        "V2 Alpha Vol Target": v2_vol_target,
    }, diag
