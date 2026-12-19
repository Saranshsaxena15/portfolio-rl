"""Consolidated rerun: real GBT feature importance, cost-sensitivity sweep,
and survivorship-bias leave-one-out sensitivity.

These three fixes all require regenerating strategy weights fold-by-fold
(the expensive part), so they are combined into a single walk-forward pass
to avoid paying that cost three times.

Fix 1 — real feature importance: `alpha_signal_v2.train_v2_alpha` silently
falls back to UNIFORM feature weights because sklearn's
HistGradientBoostingRegressor does not expose `.feature_importances_`. The
deck implies the GBT "learns" which features matter; that was never actually
measured. Here we refit the same GBT with the same data per fold and compute
real permutation importance on the held-out validation fold.

Fix 2 — cost sensitivity: turnover is fixed by the target weights, not by
the cost assumption, so gross returns + turnover are captured ONCE per fold
and net returns at other cost levels (5/11/20/30/50 bps total) are derived
ex-post without re-simulating.

Fix 3 — survivorship sensitivity: reruns the same strategies on a universe
with IDEA.NS (Vodafone Idea — >90% peak-to-trough drawdown, solvency risk
during the sample) removed, as a bounding exercise for how much a single
distressed name that a true point-in-time index would likely have dropped
is propping up the results. This is NOT a full point-in-time reconstruction
(that requires licensed NSE constituent history this environment does not
have) — it is a worst-single-name sensitivity bound.
"""
from __future__ import annotations

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alpha_forecast import hrp_alpha_tilt_weights, train_predict_alpha
from alpha_signal_v2 import (
    EnhancedAlphaConfig,
    _select_features_by_ic,
    build_v2_features,
)
from backtest_engine import run_backtest
from benchmarks_modern import generate_classical_benchmark_weights
from config import ExperimentConfig, RAW_DATA_DIR, TABLE_DIR, ensure_dirs
from data_pipeline import build_panel, default_universe, load_market_index_returns, load_price_data
from metrics import compute_metrics
from residual_alpha import _compute_feature_val_ic as _residual_val_ic  # unused, kept for parity
from walk_forward import make_walk_forward_folds

OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "tables"
PLOT_OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "plots"

TARGET_STRATEGIES = ["Equal Weight", "HRP"]  # from classical generator; alpha strategies added separately
COST_GRID_BPS = [5.0, 11.0, 20.0, 30.0, 50.0]  # total proportional cost (txn+slip+brokerage)


def _fit_gbt_and_importance(close, returns, volume, train_index, val_index):
    """Reimplements the fit portion of train_v2_alpha but keeps the fitted
    estimator so we can compute real (permutation) feature importance on the
    validation fold instead of the silent uniform-weight fallback."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.preprocessing import QuantileTransformer

    cfg = EnhancedAlphaConfig()
    features = build_v2_features(close, returns, volume)
    val_ic = _compute_feature_val_ic_local(features, close, val_index, cfg.horizon)
    selected = _select_features_by_ic(features, val_ic, cfg.ic_threshold)

    index = returns.index
    tickers = list(returns.columns)
    cube = np.stack([features[n].reindex(index).fillna(0.0).values for n in selected], axis=2).astype(np.float32)

    future_raw = close.shift(-cfg.horizon) / close - 1.0
    residual_future = future_raw.sub(future_raw.mean(axis=1), axis=0)
    y_rank = residual_future.rank(axis=1, pct=True).sub(0.5).fillna(0.0)

    train_set = set(pd.DatetimeIndex(train_index))
    val_set = set(pd.DatetimeIndex(val_index))
    train_rows = [i for i, d in enumerate(index) if i + cfg.horizon < len(index) and d in train_set and index[i + cfg.horizon] in train_set]
    val_rows = [i for i, d in enumerate(index) if i + cfg.horizon < len(index) and d in val_set and index[i + cfg.horizon] in val_set]
    if len(train_rows) < 60 or len(val_rows) < 20:
        return {}, selected

    X_train = np.concatenate([cube[i] for i in train_rows], axis=0)
    y_train = np.concatenate([y_rank.iloc[i].values for i in train_rows], axis=0)
    valid = np.isfinite(X_train).all(axis=1) & np.isfinite(y_train)
    X_train, y_train = X_train[valid], y_train[valid]

    X_val = np.concatenate([cube[i] for i in val_rows], axis=0)
    y_val = np.concatenate([y_rank.iloc[i].values for i in val_rows], axis=0)
    valid_v = np.isfinite(X_val).all(axis=1) & np.isfinite(y_val)
    X_val, y_val = X_val[valid_v], y_val[valid_v]
    if len(X_val) < 20:
        return {}, selected

    qt = QuantileTransformer(output_distribution="normal", random_state=cfg.seed, n_quantiles=min(500, len(X_train)))
    X_train_s = qt.fit_transform(X_train)
    X_val_s = qt.transform(X_val)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gbt = HistGradientBoostingRegressor(
            max_iter=cfg.n_estimators, max_depth=cfg.max_depth, learning_rate=cfg.learning_rate,
            min_samples_leaf=cfg.min_samples_leaf, l2_regularization=cfg.l2_regularization,
            random_state=cfg.seed, early_stopping=True, validation_fraction=0.10, n_iter_no_change=25, verbose=0,
        )
        gbt.fit(X_train_s, y_train)
        pi = permutation_importance(gbt, X_val_s, y_val, n_repeats=8, random_state=cfg.seed, scoring="r2")
    return {name: float(imp) for name, imp in zip(selected, pi.importances_mean)}, selected


def _compute_feature_val_ic_local(features, close, val_index, horizon):
    from residual_alpha import _compute_feature_val_ic
    return _compute_feature_val_ic(features, close, val_index, horizon)


def main() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = ExperimentConfig()
    tickers = default_universe(None)
    raw = load_price_data(tickers, cfg, allow_download=False)
    tickers = [t for t in tickers if t in raw]
    panel_full = build_panel({t: raw[t] for t in tickers})

    drop_name = "IDEA.NS"
    tickers_no_idea = [t for t in tickers if t != drop_name]
    panel_noidea = build_panel({t: raw[t] for t in tickers_no_idea})

    folds = make_walk_forward_folds(panel_full["returns"].index, cfg.folds)
    print(f"{len(folds)} folds, full universe {len(tickers)} tickers, no-IDEA universe {len(tickers_no_idea)} tickers")

    gross_by_strategy: dict[str, list[pd.Series]] = {}
    turnover_by_strategy: dict[str, list[pd.Series]] = {}
    net_by_strategy: dict[str, list[pd.Series]] = {}
    noidea_net_by_strategy: dict[str, list[pd.Series]] = {}
    importance_rows = []

    for fold in folds:
        for panel, universe_tag, capture_importance, target_dict in (
            (panel_full, "full", True, None),
            (panel_noidea, "no_idea", False, None),
        ):
            idx = panel["returns"].index
            mask = (idx >= fold.train_start) & (idx <= fold.test_end)
            dates = idx[mask]
            seg_close = panel["close"].loc[dates]
            seg_returns = panel["returns"].loc[dates]
            seg_volume = panel["volume"].loc[dates] if panel["volume"] is not None else None

            train_mask, val_mask, test_mask = fold.masks(panel["returns"].index)
            train_idx = panel["returns"].index[train_mask.values]
            val_idx = panel["returns"].index[val_mask.values]
            test_idx = panel["returns"].index[test_mask.values]

            classical = generate_classical_benchmark_weights(seg_returns, cfg)
            weights = {"Equal Weight": classical["Equal Weight"], "HRP": classical["HRP"]}

            alpha_score, _ = train_predict_alpha(seg_close, seg_returns, seg_volume, train_idx)
            weights["HRP Alpha Tilt"] = hrp_alpha_tilt_weights(weights["HRP"], alpha_score, seg_returns, cfg)

            from alpha_signal_v2 import generate_v2_alpha_weights
            v2_weights, _ = generate_v2_alpha_weights(seg_close, seg_returns, seg_volume, weights["HRP"], train_idx, val_idx, fold.fold_id, cfg)
            weights["V2 Alpha Vol Target"] = v2_weights["V2 Alpha Vol Target"]

            if universe_tag == "full":
                for name, w in weights.items():
                    bt = run_backtest(name, fold.fold_id, seg_returns, w, test_idx, cfg)
                    gross_by_strategy.setdefault(name, []).append(bt.gross_returns)
                    turnover_by_strategy.setdefault(name, []).append(bt.turnover)
                    net_by_strategy.setdefault(name, []).append(bt.returns)

                if capture_importance:
                    imp, selected = _fit_gbt_and_importance(seg_close, seg_returns, seg_volume, train_idx, val_idx)
                    for feat, val in imp.items():
                        importance_rows.append({"Fold": fold.fold_id, "Feature": feat, "Permutation Importance (R2 drop)": val})
            else:
                for name, w in weights.items():
                    bt = run_backtest(name, fold.fold_id, seg_returns, w, test_idx, cfg)
                    noidea_net_by_strategy.setdefault(name, []).append(bt.returns)
        print(f"fold {fold.fold_id} done")

    # ---- Fix 1: real feature importance ----
    imp_df = pd.DataFrame(importance_rows)
    imp_df.to_csv(OUT_DIR / "v2_real_permutation_importance_by_fold.csv", index=False)
    agg = imp_df.groupby("Feature")["Permutation Importance (R2 drop)"].agg(["mean", "std", "count"]).sort_values("mean", ascending=False)
    agg.to_csv(OUT_DIR / "v2_real_permutation_importance_aggregate.csv")

    fig, ax = plt.subplots(figsize=(9, 6))
    top = agg.head(12).iloc[::-1]
    ax.barh(top.index, top["mean"], xerr=top["std"].fillna(0.0), color="#4c72b0")
    ax.set_xlabel("Mean permutation importance (validation R² drop), ± std across folds")
    ax.set_title("V2 GBT — REAL Feature Importance (replaces the silent uniform-weight fallback)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_OUT_DIR / "v2_real_feature_importance.png", dpi=180)
    plt.close()

    # ---- Fix 2: cost sensitivity (ex-post from captured gross+turnover) ----
    cost_rows = []
    for name in gross_by_strategy:
        gross = pd.concat(gross_by_strategy[name]).sort_index()
        turnover = pd.concat(turnover_by_strategy[name]).sort_index()
        for bps in COST_GRID_BPS:
            net = gross - (bps / 10_000.0) * turnover
            m = compute_metrics(net)
            cost_rows.append({"Strategy": name, "Total Cost (bps)": bps, "Sharpe": m["Sharpe"], "CAGR": m["CAGR"], "Max Drawdown": m["Max Drawdown"]})
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(OUT_DIR / "cost_sensitivity_sweep.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name in cost_df["Strategy"].unique():
        sub = cost_df[cost_df["Strategy"] == name].sort_values("Total Cost (bps)")
        ax.plot(sub["Total Cost (bps)"], sub["Sharpe"], marker="o", label=name)
    ax.axvline(11.0, color="gray", linestyle="--", linewidth=1, label="Cost actually used (11bps)")
    ax.set_xlabel("Total round-trip proportional cost (bps): txn + slippage + brokerage")
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("Cost Sensitivity: Sharpe vs Assumed Transaction Cost")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_OUT_DIR / "cost_sensitivity_sweep.png", dpi=180)
    plt.close()

    # ---- Fix 3: survivorship leave-one-out ----
    surv_rows = []
    for name in net_by_strategy:
        full_net = pd.concat(net_by_strategy[name]).sort_index()
        full_m = compute_metrics(full_net)
        row = {"Strategy": name, "Sharpe (full universe)": full_m["Sharpe"], "CAGR (full universe)": full_m["CAGR"]}
        if name in noidea_net_by_strategy:
            noidea_net = pd.concat(noidea_net_by_strategy[name]).sort_index()
            noidea_m = compute_metrics(noidea_net)
            row["Sharpe (IDEA.NS excluded)"] = noidea_m["Sharpe"]
            row["CAGR (IDEA.NS excluded)"] = noidea_m["CAGR"]
            row["Sharpe Delta"] = noidea_m["Sharpe"] - full_m["Sharpe"]
            row["CAGR Delta"] = noidea_m["CAGR"] - full_m["CAGR"]
        surv_rows.append(row)
    surv_df = pd.DataFrame(surv_rows)
    surv_df.to_csv(OUT_DIR / "survivorship_leave_one_out_idea.csv", index=False)

    print("\n=== Feature importance (aggregate) ===")
    print(agg.head(12))
    print("\n=== Cost sensitivity ===")
    print(cost_df.pivot(index="Strategy", columns="Total Cost (bps)", values="Sharpe"))
    print("\n=== Survivorship leave-one-out (IDEA.NS) ===")
    print(surv_df)


if __name__ == "__main__":
    main()
