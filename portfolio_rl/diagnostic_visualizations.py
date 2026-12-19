"""Visualize the two most important, and most easily hidden, diagnostics:
  1. White's Reality Check null distribution (bootstrapped "best of N tried
     strategies" excess-return distribution) vs the observed best strategy.
  2. PBO / CSCV logit-rank distribution (probability of backtest overfitting).

These reuse the exact same block-bootstrap / combinatorial-CV mechanics as
`stat_tests.py`, just keeping the raw simulated arrays instead of only the
summary p-value, so the test can be shown, not just asserted.
"""
from __future__ import annotations

import math
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import TABLE_DIR, ensure_dirs
from stat_tests import annualized_sharpe

OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "tables"
PLOT_OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "plots"


def reality_check_distribution(returns: pd.DataFrame, benchmark: pd.Series, n_boot=2000, block=20, seed=42):
    aligned = returns.join(benchmark.rename("__benchmark__"), how="inner").dropna()
    bench = aligned.pop("__benchmark__")
    excess = aligned.sub(bench, axis=0)
    means = excess.mean()
    best_name = str(means.idxmax())
    observed = float(means.max())
    centered = excess - means
    vals = centered.values
    rng = np.random.default_rng(seed)
    starts = np.arange(0, len(centered) - block + 1)
    n_blocks = int(np.ceil(len(centered) / block))
    boot_max = []
    for _ in range(n_boot):
        sample = np.concatenate([vals[s : s + block] for s in rng.choice(starts, n_blocks)], axis=0)
        boot_max.append(float(sample[: len(vals)].mean(axis=0).max()))
    boot_max = np.array(boot_max)
    p = float(np.mean(boot_max >= observed))
    return best_name, observed, boot_max, p


def pbo_logits(strategy_returns: pd.DataFrame, n_splits=8, rf_daily=0.065 / 252.0):
    data = strategy_returns.dropna(axis=0, how="any")
    blocks = np.array_split(np.arange(len(data)), n_splits)
    half = n_splits // 2
    logits = []
    for train_blocks in combinations(range(n_splits), half):
        train_idx = np.concatenate([blocks[i] for i in train_blocks])
        test_blocks = [i for i in range(n_splits) if i not in train_blocks]
        test_idx = np.concatenate([blocks[i] for i in test_blocks])
        train_perf = data.iloc[train_idx].apply(lambda s: annualized_sharpe(s, rf_daily))
        chosen = str(train_perf.idxmax())
        test_perf = data.iloc[test_idx].apply(lambda s: annualized_sharpe(s, rf_daily))
        ranks = test_perf.rank(method="average")
        relative_rank = float(ranks[chosen] / (len(ranks) + 1.0))
        relative_rank = min(max(relative_rank, 1e-6), 1.0 - 1e-6)
        logits.append(math.log(relative_rank / (1.0 - relative_rank)))
    return np.array(logits)


def main() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    returns = pd.read_csv(TABLE_DIR / "walk_forward_net_returns.csv", index_col=0, parse_dates=True)
    nifty = returns["Real NIFTY50 Index"]
    competitors = returns.drop(columns=["Real NIFTY50 Index"], errors="ignore")

    best_name, observed, boot_max, p = reality_check_distribution(competitors, nifty, n_boot=2000)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(boot_max * 252 * 100, bins=50, color="#8c8c8c", alpha=0.8, label="Null: best-of-N-strategies excess return\n(block-bootstrap, N=%d strategies)" % competitors.shape[1])
    ax.axvline(observed * 252 * 100, color="#c44e52", linewidth=2.2, label=f"Observed best strategy: {best_name}\n(ann. excess {observed*252*100:.2f}%)")
    for name, col in [("HRP Alpha Tilt", "#4c72b0"), ("V2 Alpha Vol Target", "#55a868")]:
        if name in competitors:
            obs_name = float((competitors[name] - nifty).mean()) * 252 * 100
            ax.axvline(obs_name, color=col, linewidth=1.6, linestyle="--", label=f"{name} (ann. excess {obs_name:.2f}%)")
    ax.set_xlabel("Annualized excess return over NIFTY50 (%)")
    ax.set_ylabel("Frequency (bootstrap resamples)")
    ax.set_title(f"White's Reality Check: is the BEST of {competitors.shape[1]} tried strategies lucky?\np = {p:.3f} (fraction of null draws >= observed best)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_OUT_DIR / "reality_check_null_distribution.png", dpi=180)
    plt.close()

    candidate_cols = [c for c in returns.columns if c != "Real NIFTY50 Index"]
    logits = pbo_logits(returns[candidate_cols], n_splits=8)
    pbo = float(np.mean(logits < 0.0))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(logits, bins=20, color="#4c72b0", alpha=0.85)
    ax.axvline(0.0, color="#c44e52", linewidth=2, label="Logit rank = 0\n(in-sample winner performs at OOS median)")
    ax.set_xlabel("Logit of out-of-sample relative rank of the in-sample-selected strategy")
    ax.set_ylabel("Count (CSCV train/test combinations)")
    ax.set_title(f"Probability of Backtest Overfitting (CSCV) = {pbo:.2f}\n(fraction of combinations left of the red line)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_OUT_DIR / "pbo_logit_rank_distribution.png", dpi=180)
    plt.close()

    pd.DataFrame({"boot_max_annualized_pct": boot_max * 252 * 100}).to_csv(OUT_DIR / "reality_check_null_draws.csv", index=False)
    pd.DataFrame({"logit_rank": logits}).to_csv(OUT_DIR / "pbo_logit_draws.csv", index=False)
    print(f"Reality check: best={best_name}, observed_ann_excess={observed*252*100:.2f}%, p={p:.3f}")
    print(f"PBO = {pbo:.3f} over {len(logits)} CSCV combinations")


if __name__ == "__main__":
    main()
