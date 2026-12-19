"""Formal, statistically-tested ablation chain.

The deck narrates "what worked / what failed" in prose. This builds an actual
ablation table: each step adds exactly one modeling idea on top of the
previous step, using the SAME frozen walk-forward net returns already
computed for the strategies that exist in the repo (no retraining needed,
because each of these strategies was already built as a separate ladder rung
by the original pipeline). Each step reports Sharpe/CAGR/DD deltas plus
Newey-West and bootstrap significance of the incremental change.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import TABLE_DIR, ensure_dirs
from metrics import compute_metrics
from stat_tests import newey_west_ttest, paired_block_bootstrap

OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "tables"
PLOT_OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "plots"

# Each tuple: (step label, strategy column, what this step adds vs the previous row)
CHAIN = [
    ("0. No alpha (pure risk parity backbone)", "HRP", "baseline — hierarchical risk parity, no alpha signal"),
    ("1. + IC-fusion cross-sectional alpha tilt (Phase 4)", "HRP Alpha Tilt", "adds linear IC-weighted multi-horizon alpha tilt over HRP"),
    ("2. + Residual-momentum-focused alpha (Phase 6)", "Residual Alpha Tilt", "replaces raw-momentum features with market+sector-beta-neutralized residual momentum, adds validation-IC feature filter"),
    ("3. + GBT non-linear ranker (V2)", "V2 Alpha Tilt", "adds HistGBT ranker (65%) blended with IC-fusion (35%), plus 52w-high/Amihud/skew features"),
    ("4a. + Volatility targeting (V2 Vol Target)", "V2 Alpha Vol Target", "scales exposure to 14% target vol on top of step 3"),
    ("4b. Sparse top/bottom-10 conviction (V2 alt.)", "V2 Sparse Tilt", "alternative to step 4a: tilt only top/bottom 10 |z|>0.5 stocks instead of full cross-section"),
]


def main() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    returns = pd.read_csv(TABLE_DIR / "walk_forward_net_returns.csv", index_col=0, parse_dates=True)

    rows = []
    prev_col = None
    for label, col, note in CHAIN:
        if col not in returns.columns:
            continue
        m = compute_metrics(returns[col])
        row = {
            "Step": label,
            "Strategy": col,
            "What changed": note,
            "Sharpe": m["Sharpe"],
            "CAGR": m["CAGR"],
            "Max Drawdown": m["Max Drawdown"],
            "Avg Turnover": m.get("Avg Turnover", np.nan),
        }
        if prev_col is not None and prev_col in returns.columns:
            aligned = returns[[col, prev_col]].dropna()
            diff = aligned[col] - aligned[prev_col]
            nw = newey_west_ttest(diff)
            boot = paired_block_bootstrap(aligned[col], aligned[prev_col], n_boot=3000)
            row["Sharpe Delta vs prior step"] = m["Sharpe"] - compute_metrics(returns[prev_col])["Sharpe"]
            row["Mean Daily Excess vs prior step"] = nw["mean"]
            row["Newey-West t vs prior step"] = nw["t"]
            row["Newey-West p vs prior step"] = nw["p_approx"]
            row["Bootstrap p vs prior step"] = boot["p_value_one_sided"]
        else:
            row["Sharpe Delta vs prior step"] = np.nan
            row["Mean Daily Excess vs prior step"] = np.nan
            row["Newey-West t vs prior step"] = np.nan
            row["Newey-West p vs prior step"] = np.nan
            row["Bootstrap p vs prior step"] = np.nan
        rows.append(row)
        if not label.startswith("4b"):
            prev_col = col

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ablation_chain_with_significance.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(df))
    colors = ["#4c72b0" if p < 0.05 else "#bdbdbd" for p in df["Newey-West p vs prior step"].fillna(1.0)]
    ax.bar(x, df["Sharpe"], color=colors)
    for i, (s, p) in enumerate(zip(df["Sharpe"], df["Newey-West p vs prior step"])):
        label = "" if pd.isna(p) else (f"p={p:.3f}*" if p < 0.05 else f"p={p:.3f}")
        ax.text(i, s + 0.01, label, ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(df["Step"], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("Ablation Chain: Sharpe by Step (blue = significant step-over-step change, p<0.05)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_OUT_DIR / "ablation_chain_sharpe.png", dpi=180)
    plt.close()

    print(df.to_string(index=False))
    print(f"\nWrote {OUT_DIR / 'ablation_chain_with_significance.csv'}")


if __name__ == "__main__":
    main()
