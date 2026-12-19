"""Cumulative wealth curve with block-bootstrap confidence bands.

The deck's wealth-growth chart (p.16) shows single point-estimate lines. A
Q1 reviewer will want to see how much of the visual separation between
curves could plausibly be resampling noise given serial correlation.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import TABLE_DIR, ensure_dirs

OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "plots"


def block_bootstrap_paths(returns: pd.Series, n_boot=500, block=20, seed=7) -> np.ndarray:
    r = returns.dropna().values
    n = len(r)
    rng = np.random.default_rng(seed)
    starts = np.arange(0, n - block + 1)
    n_blocks = int(np.ceil(n / block))
    paths = np.zeros((n_boot, n))
    for b in range(n_boot):
        sample = np.concatenate([r[s : s + block] for s in rng.choice(starts, n_blocks)])[:n]
        paths[b] = np.cumprod(1.0 + sample)
    return paths


def main() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    returns = pd.read_csv(TABLE_DIR / "walk_forward_net_returns.csv", index_col=0, parse_dates=True)

    fig, ax = plt.subplots(figsize=(12, 6.5))
    colors = {"HRP Alpha Tilt": "#4c72b0", "V2 Alpha Vol Target": "#55a868", "Real NIFTY50 Index": "#c44e52", "Equal Weight": "#8172b2"}
    for name, color in colors.items():
        if name not in returns.columns:
            continue
        series = returns[name].dropna()
        paths = block_bootstrap_paths(series, n_boot=500, block=20)
        lo, hi = np.percentile(paths, [5, 95], axis=0)
        point = np.cumprod(1.0 + series.values)
        dates = series.index
        ax.fill_between(dates, lo, hi, color=color, alpha=0.15)
        ax.plot(dates, point, color=color, linewidth=1.8, label=name)
    ax.set_title("Cumulative Wealth with 90% Block-Bootstrap Bands (block=20 trading days)")
    ax.set_ylabel("Growth of ₹1")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "wealth_with_bootstrap_bands.png", dpi=180)
    plt.close()
    print(f"Wrote {OUT_DIR / 'wealth_with_bootstrap_bands.png'}")


if __name__ == "__main__":
    main()
