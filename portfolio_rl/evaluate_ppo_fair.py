"""Fairly evaluate the properly-retrained PPO models (100k timesteps/fold,
all 6 folds) against HRP / Equal Weight / HRP Alpha Tilt / V2 Alpha Vol
Target on the same OOS test windows, using the same backtest engine.

The original claim ("PPO underperformed, high turnover, abandoned") was based
on a model trained for 128 timesteps on a single fold — not a real training
run. This script produces the fair comparison that claim should have been
based on.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest_engine import run_backtest
from config import ExperimentConfig, MODEL_DIR, TABLE_DIR, ensure_dirs
from data_pipeline import build_panel, default_universe, load_price_data
from feature_engineering import CausalFeatureScaler, build_asset_features, feature_tensor
from metrics import compute_metrics
from stat_tests import newey_west_ttest, paired_block_bootstrap
from walk_forward import make_walk_forward_folds

OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "tables"
PLOT_OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "plots"


def main() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        from stable_baselines3 import PPO
        from train_rl import CostAwarePortfolioEnv
    except Exception as exc:
        raise SystemExit(f"stable-baselines3 required: {exc}")

    cfg = ExperimentConfig()
    tickers = default_universe(None)
    raw = load_price_data(tickers, cfg, allow_download=False)
    tickers = [t for t in tickers if t in raw]
    panel = build_panel({t: raw[t] for t in tickers})
    raw_features = build_asset_features(panel["close"], panel["returns"])
    folds = make_walk_forward_folds(panel["returns"].index, cfg.folds)

    ppo_returns = []
    trained_folds = []
    for fold in folds:
        model_path = MODEL_DIR / f"{fold.fold_id}_ppo.zip"
        if not model_path.exists():
            print(f"No PPO model for {fold.fold_id}, skipping")
            continue
        train_mask, val_mask, test_mask = fold.masks(panel["returns"].index)
        train_idx = panel["returns"].index[train_mask.values]
        test_idx = panel["returns"].index[test_mask.values]

        idx = panel["returns"].index
        seg_mask = (idx >= fold.train_start) & (idx <= fold.test_end)
        seg_dates = idx[seg_mask]
        seg_returns = panel["returns"].loc[seg_dates]

        scaler = CausalFeatureScaler().fit(raw_features, train_idx)
        scaled = scaler.transform(raw_features)
        seg_features = feature_tensor(scaled, tickers, seg_dates)

        model = PPO.load(model_path)
        env = CostAwarePortfolioEnv(seg_returns.values, seg_features, cfg.costs, lookback=20, cash_rate_daily=cfg.cash_rate_annual / 252.0)
        rows = []
        obs, _ = env.reset()
        done = False
        while not done:
            date = seg_returns.index[env.t]
            action, _ = model.predict(obs, deterministic=True)
            action = np.clip(np.asarray(action, dtype=float), 0.0, None)
            if action.sum() <= 1e-12:
                action = np.r_[np.ones(seg_returns.shape[1]) / seg_returns.shape[1], 0.0]
            action = action / action.sum()
            row = pd.Series(action[:-1], index=seg_returns.columns, name=date)
            row[cfg.cash_name] = action[-1]
            rows.append(row)
            obs, _, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
        if not rows:
            continue
        w = pd.DataFrame(rows).reindex(seg_returns.index).ffill().bfill()
        bt = run_backtest("PPO (retrained, 100k steps)", fold.fold_id, seg_returns, w, test_idx, cfg)
        ppo_returns.append(bt.returns)
        trained_folds.append(fold.fold_id)
        print(f"{fold.fold_id}: PPO Sharpe (fold) = {compute_metrics(bt.returns)['Sharpe']:.3f}, avg turnover = {bt.turnover.mean():.4f}")

    if not ppo_returns:
        raise SystemExit("No PPO folds evaluated — check MODEL_DIR for wf_*_ppo.zip files.")

    ppo_series = pd.concat(ppo_returns).sort_index()
    ppo_series.name = "PPO (retrained, 100k steps)"

    baseline_returns = pd.read_csv(TABLE_DIR / "walk_forward_net_returns.csv", index_col=0, parse_dates=True)
    compare = baseline_returns.reindex(ppo_series.index).copy()
    compare[ppo_series.name] = ppo_series

    rows = []
    for name in [ppo_series.name, "HRP", "Equal Weight", "HRP Alpha Tilt", "V2 Alpha Vol Target", "Real NIFTY50 Index"]:
        if name not in compare.columns:
            continue
        m = compute_metrics(compare[name].dropna())
        rows.append({"Strategy": name, "Sharpe": m["Sharpe"], "CAGR": m["CAGR"], "Max Drawdown": m["Max Drawdown"], "Folds Covered": len(trained_folds) if name == ppo_series.name else "all 6"})
    summary = pd.DataFrame(rows)

    nw_rows = []
    for baseline in ["HRP", "Equal Weight", "Real NIFTY50 Index"]:
        if baseline not in compare.columns:
            continue
        aligned = compare[[ppo_series.name, baseline]].dropna()
        diff = aligned[ppo_series.name] - aligned[baseline]
        nw = newey_west_ttest(diff)
        boot = paired_block_bootstrap(aligned[ppo_series.name], aligned[baseline], n_boot=2000)
        nw_rows.append({"Baseline": baseline, "Newey-West t": nw["t"], "Newey-West p": nw["p_approx"], "Bootstrap p": boot["p_value_one_sided"], "Observations": len(aligned)})
    sig = pd.DataFrame(nw_rows)

    summary.to_csv(OUT_DIR / "ppo_retrained_fair_comparison.csv", index=False)
    sig.to_csv(OUT_DIR / "ppo_retrained_significance.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(summary["Strategy"], summary["Sharpe"], color="#4c72b0")
    ax.set_ylabel("Sharpe")
    ax.set_title(f"PPO fairly retrained (100k timesteps x {len(trained_folds)} folds) vs baselines")
    plt.xticks(rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_OUT_DIR / "ppo_retrained_fair_comparison.png", dpi=180)
    plt.close()

    print("\n", summary)
    print("\n", sig)
    print(f"\nPPO covered {len(trained_folds)}/{len(folds)} folds: {trained_folds}")


if __name__ == "__main__":
    main()
