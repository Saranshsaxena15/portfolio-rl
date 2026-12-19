"""Complete the factorial design: proven alpha x proven risk overlay.

MOTIVATION (pre-specified, not a search):
The existing experiment grid has a missing cell.

                        | no overlay          | + vol targeting
    --------------------|---------------------|--------------------------
    IC-fusion alpha     | HRP Alpha Tilt      | *** NEVER RUN ***
    (statistically      | Sharpe 0.937        |
     significant)       | SIGNIFICANT vs NIFTY|
    --------------------|---------------------|--------------------------
    GBT alpha           | V2 Alpha Tilt       | V2 Alpha Vol Target
    (not significant)   | Sharpe 0.912        | Sharpe 0.955, NOT sig.

Volatility targeting (which demonstrably halves drawdown) was only ever
applied on top of the GBT alpha, which the ablation chain showed adds
nothing. It was never applied to the ONE alpha signal that actually carries
statistically significant excess return.

This script runs exactly that one missing cell, with NO parameter search:
- alpha = train_predict_alpha (identical to HRP Alpha Tilt's alpha)
- tilt  = hrp_alpha_tilt_weights with its existing default parameters
- overlay = volatility_targeted_weights with target_vol=0.14, identical to
  the settings already used by V2 Alpha Vol Target

Every parameter is inherited from already-published runs. Nothing is tuned
here. The result is reported honestly whether it wins or loses.

HONESTY CONTROL: this adds exactly 1 new strategy to the trial count. The
Deflated Sharpe Ratio is recomputed with the incremented trial count so the
new strategy is penalised for having been tried, exactly like the others.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alpha_forecast import hrp_alpha_tilt_weights, train_predict_alpha
from backtest_engine import run_backtest
from benchmarks_modern import generate_classical_benchmark_weights
from config import ExperimentConfig, TABLE_DIR, ensure_dirs
from data_pipeline import build_panel, default_universe, load_price_data
from metrics import compute_metrics
from residual_alpha import volatility_targeted_weights
from stat_tests import (
    deflated_sharpe_ratio,
    newey_west_ttest,
    paired_block_bootstrap,
    probability_of_backtest_overfitting,
    spa_test,
    white_reality_check,
)

OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "tables"
PLOT_OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "plots"

NEW_NAME = "HRP Alpha Tilt + Vol Target"


def build_new_strategy() -> pd.Series:
    from walk_forward import make_walk_forward_folds

    cfg = ExperimentConfig()
    tickers = default_universe(None)
    raw = load_price_data(tickers, cfg, allow_download=False)
    tickers = [t for t in tickers if t in raw]
    panel = build_panel({t: raw[t] for t in tickers})
    folds = make_walk_forward_folds(panel["returns"].index, cfg.folds)

    pieces = []
    turnovers = []
    for fold in folds:
        idx = panel["returns"].index
        mask = (idx >= fold.train_start) & (idx <= fold.test_end)
        dates = idx[mask]
        seg_close = panel["close"].loc[dates]
        seg_returns = panel["returns"].loc[dates]
        seg_volume = panel["volume"].loc[dates]

        train_mask, _, test_mask = fold.masks(panel["returns"].index)
        train_idx = panel["returns"].index[train_mask.values]
        test_idx = panel["returns"].index[test_mask.values]

        classical = generate_classical_benchmark_weights(seg_returns, cfg)
        hrp = classical["HRP"]

        alpha_score, _ = train_predict_alpha(seg_close, seg_returns, seg_volume, train_idx)
        tilt = hrp_alpha_tilt_weights(hrp, alpha_score, seg_returns, cfg)
        combined = volatility_targeted_weights(tilt, seg_returns, cfg, target_vol=0.14)

        bt = run_backtest(NEW_NAME, fold.fold_id, seg_returns, combined, test_idx, cfg)
        pieces.append(bt.returns)
        turnovers.append(bt.turnover)
        print(f"  {fold.fold_id}: Sharpe={compute_metrics(bt.returns)['Sharpe']:.3f}")

    series = pd.concat(pieces).sort_index()
    series.name = NEW_NAME
    turn = pd.concat(turnovers).sort_index()
    return series, turn


def main() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Building missing factorial cell: {NEW_NAME}")
    new_series, new_turn = build_new_strategy()

    returns = pd.read_csv(TABLE_DIR / "walk_forward_net_returns.csv", index_col=0, parse_dates=True)
    returns[NEW_NAME] = new_series.reindex(returns.index)

    # ---- Head-to-head vs the two parents and all baselines ----
    parents = ["HRP Alpha Tilt", "V2 Alpha Vol Target"]
    all_baselines = [c for c in returns.columns if c != NEW_NAME]

    new_metrics = compute_metrics(returns[NEW_NAME].dropna(), new_turn)
    print(f"\n{NEW_NAME}: Sharpe={new_metrics['Sharpe']:.4f}, CAGR={new_metrics['CAGR']*100:.2f}%, "
          f"MaxDD={new_metrics['Max Drawdown']*100:.2f}%, Calmar={new_metrics['Calmar']:.3f}")

    rows = []
    for baseline in all_baselines:
        aligned = returns[[NEW_NAME, baseline]].dropna()
        if aligned.empty:
            continue
        diff = aligned[NEW_NAME] - aligned[baseline]
        nw = newey_west_ttest(diff)
        boot = paired_block_bootstrap(aligned[NEW_NAME], aligned[baseline], n_boot=3000)
        bm = compute_metrics(returns[baseline].dropna())
        rows.append({
            "Baseline": baseline,
            "New Sharpe": new_metrics["Sharpe"],
            "Baseline Sharpe": bm["Sharpe"],
            "Sharpe Diff": new_metrics["Sharpe"] - bm["Sharpe"],
            "New CAGR": new_metrics["CAGR"],
            "Baseline CAGR": bm["CAGR"],
            "CAGR Diff": new_metrics["CAGR"] - bm["CAGR"],
            "New MaxDD": new_metrics["Max Drawdown"],
            "Baseline MaxDD": bm["Max Drawdown"],
            "Newey-West t": nw["t"],
            "Newey-West p": nw["p_approx"],
            "Bootstrap p": boot["p_value_one_sided"],
        })
    tests = pd.DataFrame(rows).sort_values("Newey-West p")
    tests.to_csv(OUT_DIR / "combined_strategy_vs_all.csv", index=False)

    # ---- Honest multiple-testing accounting: trial count INCREMENTED ----
    candidates = [c for c in returns.columns if c != "Real NIFTY50 Index"]
    n_trials = len(candidates)  # now includes the new strategy
    dsr = deflated_sharpe_ratio(returns[NEW_NAME].dropna(), n_trials=n_trials, rf_daily=0.065 / 252.0)
    pbo = probability_of_backtest_overfitting(returns[candidates].dropna(axis=0, how="any"), n_splits=8, rf_daily=0.065 / 252.0)
    rc = white_reality_check(returns[candidates], returns["Real NIFTY50 Index"], n_boot=1000)
    spa = spa_test(returns[candidates], returns["Real NIFTY50 Index"], n_boot=1000)
    diagnostics = {
        "deflated_sharpe": dsr,
        "pbo": pbo,
        "white_reality_check_vs_nifty": rc,
        "spa_vs_nifty": spa,
        "n_trials_including_new_strategy": n_trials,
    }
    (OUT_DIR / "combined_strategy_diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")

    # ---- Dominance check ----
    ranked = []
    for c in returns.columns:
        m = compute_metrics(returns[c].dropna())
        ranked.append({"Strategy": c, "Sharpe": m["Sharpe"], "CAGR": m["CAGR"], "Max Drawdown": m["Max Drawdown"], "Calmar": m["Calmar"], "Sortino": m["Sortino"]})
    rank_df = pd.DataFrame(ranked).sort_values("Sharpe", ascending=False)
    rank_df.to_csv(OUT_DIR / "combined_strategy_full_ranking.csv", index=False)

    best_sharpe = rank_df.iloc[0]
    best_cagr = rank_df.sort_values("CAGR", ascending=False).iloc[0]
    best_calmar = rank_df.sort_values("Calmar", ascending=False).iloc[0]

    print("\n=== FULL RANKING (top 10 by Sharpe) ===")
    print(rank_df.head(10).to_string(index=False))
    print(f"\nBest Sharpe : {best_sharpe['Strategy']} ({best_sharpe['Sharpe']:.4f})")
    print(f"Best CAGR   : {best_cagr['Strategy']} ({best_cagr['CAGR']*100:.2f}%)")
    print(f"Best Calmar : {best_calmar['Strategy']} ({best_calmar['Calmar']:.3f})")

    print("\n=== NEW STRATEGY vs PARENTS ===")
    print(tests[tests["Baseline"].isin(parents)].to_string(index=False))
    print("\n=== NEW STRATEGY vs CORE BASELINES ===")
    core = ["HRP", "Equal Weight", "Risk Parity", "Minimum Variance", "Real NIFTY50 Index"]
    print(tests[tests["Baseline"].isin(core)].to_string(index=False))
    print(f"\nDeflated Sharpe p (n_trials={n_trials}): {dsr['deflated_sharpe_p']:.4f}")
    print(f"PBO: {pbo['pbo']:.3f}")
    print(f"White RC vs NIFTY p: {rc['p_value']:.3f} (best: {rc['best_strategy']})")
    print(f"SPA vs NIFTY p: {spa['p_value']:.3f} (best: {spa['best_strategy']})")

    # ---- Plot: risk-return scatter showing frontier position ----
    fig, ax = plt.subplots(figsize=(10, 7))
    for _, r in rank_df.iterrows():
        is_new = r["Strategy"] == NEW_NAME
        is_key = r["Strategy"] in parents + ["Real NIFTY50 Index", "HRP", "Equal Weight"]
        ax.scatter(abs(r["Max Drawdown"]) * 100, r["CAGR"] * 100,
                   s=220 if is_new else (110 if is_key else 45),
                   c="#d62728" if is_new else ("#1f77b4" if is_key else "#c7c7c7"),
                   edgecolors="black" if is_new or is_key else "none",
                   linewidths=1.5 if is_new else 0.6, zorder=5 if is_new else 3)
        if is_new or is_key:
            ax.annotate(r["Strategy"], (abs(r["Max Drawdown"]) * 100, r["CAGR"] * 100),
                        fontsize=8, xytext=(6, 4), textcoords="offset points",
                        fontweight="bold" if is_new else "normal")
    ax.set_xlabel("Max Drawdown (%, lower is better) →")
    ax.set_ylabel("CAGR (%, higher is better) →")
    ax.set_title("Risk-Return Frontier: does the combined strategy dominate?\n(upper-LEFT is strictly better)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_OUT_DIR / "combined_strategy_frontier.png", dpi=180)
    plt.close()

    returns[[NEW_NAME]].to_csv(OUT_DIR / "combined_strategy_returns.csv")
    print(f"\nWrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
