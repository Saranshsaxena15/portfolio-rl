"""Cheap, data-already-exists deliverables:
  1. IC-by-horizon bar chart with error bars (from aggregate_attr_ic_by_horizon.csv)
  2. Per-fold (per-year) performance breakdown table + heatmap for top strategies
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import TABLE_DIR, ensure_dirs
from metrics import compute_metrics

OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "tables"
PLOT_OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "plots"


def ic_by_horizon_chart() -> None:
    df = pd.read_csv(TABLE_DIR / "aggregate_attr_ic_by_horizon.csv")
    df = df.sort_values("horizon_days")
    n_folds = 6.0
    df["sem"] = df["IC_std"] / np.sqrt(n_folds)
    df["t_stat_6fold"] = df["IC_mean"] / df["sem"]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    colors = ["#c44e52" if m < 0 else "#4c72b0" for m in df["IC_mean"]]
    ax.bar(df["horizon_days"].astype(str), df["IC_mean"], yerr=df["sem"], capsize=5, color=colors)
    ax.axhline(0, color="black", linewidth=0.8)
    for i, (m, t) in enumerate(zip(df["IC_mean"], df["t_stat_6fold"])):
        ax.text(i, m + (0.006 if m >= 0 else -0.012), f"t={t:.2f}\n(n=6 folds)", ha="center", fontsize=8)
    ax.set_xlabel("Momentum horizon (days, residual/beta-neutralized)")
    ax.set_ylabel("Mean cross-fold Spearman IC (± SEM across 6 folds)")
    ax.set_title("IC by Horizon — with honest cross-fold uncertainty (n=6 independent folds)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_OUT_DIR / "ic_by_horizon_with_error_bars.png", dpi=180)
    plt.close()
    df.to_csv(OUT_DIR / "ic_by_horizon_with_significance.csv", index=False)
    print(df[["horizon_days", "IC_mean", "sem", "t_stat_6fold", "IC_pos_frac"]])
    print("\nNote: t-stat uses n=6 non-independent, overlapping-history folds — treat as")
    print("suggestive, not a rigorous large-sample significance test.")


def per_fold_table() -> None:
    returns = pd.read_csv(TABLE_DIR / "walk_forward_net_returns.csv", index_col=0, parse_dates=True)
    fold_manifest = pd.read_csv(TABLE_DIR / "fold_manifest.csv")
    fold_windows = fold_manifest.drop_duplicates("Fold")[["Fold", "Test"]].set_index("Fold")["Test"]

    strategies = ["Equal Weight", "HRP", "HRP Alpha Tilt", "V2 Alpha Vol Target", "Real NIFTY50 Index"]
    strategies = [s for s in strategies if s in returns.columns]

    rows = []
    for fold_id, test_range in fold_windows.items():
        start_s, end_s = test_range.split(":")
        start, end = pd.Timestamp(start_s), pd.Timestamp(end_s)
        seg = returns.loc[(returns.index >= start) & (returns.index <= end)]
        for strat in strategies:
            if strat not in seg.columns or seg[strat].dropna().empty:
                continue
            m = compute_metrics(seg[strat])
            rows.append({"Fold": fold_id, "Test Year": start.year, "Strategy": strat, "Sharpe": m["Sharpe"], "CAGR": m["CAGR"], "Max Drawdown": m["Max Drawdown"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "per_fold_performance_breakdown.csv", index=False)

    pivot = df.pivot(index="Strategy", columns="Test Year", values="Sharpe").reindex(strategies)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(pivot.values, cmap="RdYlGn", vmin=-1.0, vmax=3.0, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Per-Fold (Per-Year) Sharpe — Consistency Across Regimes")
    plt.colorbar(im, ax=ax, label="Sharpe")
    plt.tight_layout()
    plt.savefig(PLOT_OUT_DIR / "per_fold_sharpe_heatmap.png", dpi=180)
    plt.close()
    print(pivot)


def main() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ic_by_horizon_chart()
    per_fold_table()


if __name__ == "__main__":
    main()
