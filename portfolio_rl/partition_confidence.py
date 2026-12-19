"""Interval estimates for the attribution partition of Study 2.

Referee point: the partition terms and the shares derived from them (for example
"the volatility rule reproduces three quarters of the excess") are reported as
point estimates with no measure of sampling uncertainty.  This script attaches
stationary block bootstrap intervals to every term of the substitution partition
and to the characteristic-control intercept, using the same resampling scheme as
the paired tests in the paper (Politis-Romano, geometric block lengths with a
mean of 20 trading days).

Each resample draws a full path of dates and recomputes every quantity on that
path, so the intervals for the shares account for the fact that numerator and
denominator move together.

Writes: results/fair_oos/broad_universe/partition_confidence.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from broad_universe_test import OUT, TRADING_DAYS

N_BOOT = 10_000
MEAN_BLOCK = 20
SEED = 20260927
RULES = ["RULE_vol", "RULE_small", "RULE_vol_small"]


def stationary_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap index path of length n."""
    p = 1.0 / MEAN_BLOCK
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(n)
    restart = rng.random(n) < p
    jumps = rng.integers(0, n, size=n)
    for i in range(1, n):
        idx[i] = jumps[i] if restart[i] else (idx[i - 1] + 1) % n
    return idx


def nw_se(resid: np.ndarray, X: np.ndarray, lag: int) -> np.ndarray:
    """Newey-West standard errors for an OLS fit (X already includes a constant)."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    S = (X * resid[:, None]).T @ (X * resid[:, None])
    for L in range(1, lag + 1):
        w = 1.0 - L / (lag + 1.0)
        A = (X[L:] * resid[L:, None]).T @ (X[:-L] * resid[:-L, None])
        S += w * (A + A.T)
    return np.sqrt(np.diag(XtX_inv @ S @ XtX_inv) * n / (n - k))


def ols_alpha(y: np.ndarray, F: np.ndarray) -> float:
    X = np.column_stack([np.ones(len(y)), F])
    return float(np.linalg.lstsq(X, y, rcond=None)[0][0])


def ci(draws: np.ndarray) -> dict:
    d = draws[np.isfinite(draws)]
    return {
        "mean": float(d.mean()),
        "sd": float(d.std(ddof=1)),
        "lo95": float(np.percentile(d, 2.5)),
        "hi95": float(np.percentile(d, 97.5)),
        "n_valid": int(d.size),
    }


def main() -> None:
    pooled = pd.read_csv(OUT / "pooled_daily_returns.csv", index_col=0, parse_dates=True)
    rules = pd.read_csv(OUT / "rule_comparison_daily_returns.csv", index_col=0, parse_dates=True)
    chars = pd.read_csv(OUT / "characteristic_portfolios.csv", index_col=0, parse_dates=True)

    df = pooled[["C1", "EW"]].join(rules[RULES], how="inner").join(chars, how="inner").dropna()
    n = len(df)
    ann = 100.0 * TRADING_DAYS

    excess = (df["C1"] - df["EW"]).to_numpy()
    rule_ex = {r: (df[r] - df["EW"]).to_numpy() for r in RULES}
    F = chars.reindex(df.index).to_numpy()

    point = {
        "n_days": n,
        "total_excess_pct_pa": float(excess.mean() * ann),
        "alpha_after_characteristics_pct_pa": float(ols_alpha(excess, F) * ann),
    }
    for r in RULES:
        point[f"{r}_excess_pct_pa"] = float(rule_ex[r].mean() * ann)
        point[f"{r}_residual_pct_pa"] = float((excess - rule_ex[r]).mean() * ann)
        point[f"{r}_share"] = float(rule_ex[r].mean() / excess.mean())

    keys = (["total_excess_pct_pa", "alpha_after_characteristics_pct_pa"]
            + [f"{r}_{s}" for r in RULES for s in ("excess_pct_pa", "residual_pct_pa", "share")])
    boot = {k: np.empty(N_BOOT) for k in keys}

    rng = np.random.default_rng(SEED)
    for b in range(N_BOOT):
        i = stationary_indices(n, rng)
        e = excess[i]
        me = e.mean()
        boot["total_excess_pct_pa"][b] = me * ann
        boot["alpha_after_characteristics_pct_pa"][b] = ols_alpha(e, F[i]) * ann
        for r in RULES:
            mr = rule_ex[r][i].mean()
            boot[f"{r}_excess_pct_pa"][b] = mr * ann
            boot[f"{r}_residual_pct_pa"][b] = (me - mr) * ann
            boot[f"{r}_share"][b] = mr / me if me != 0 else np.nan
        if (b + 1) % 2000 == 0:
            print(f"  {b + 1}/{N_BOOT} resamples", flush=True)

    out = {
        "settings": {"n_boot": N_BOOT, "mean_block_days": MEAN_BLOCK, "seed": SEED,
                     "scheme": "stationary block bootstrap (Politis-Romano)"},
        "point": point,
        "intervals": {k: ci(v) for k, v in boot.items()},
        "probabilities": {
            f"{r}_share_gt_half": float(np.mean(boot[f"{r}_share"] > 0.5)) for r in RULES
        },
    }
    out["probabilities"]["residual_vol_gt_zero"] = float(np.mean(boot["RULE_vol_residual_pct_pa"] > 0))
    out["probabilities"]["alpha_after_characteristics_gt_zero"] = float(
        np.mean(boot["alpha_after_characteristics_pct_pa"] > 0))

    (OUT / "partition_confidence.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n{n} common days, {N_BOOT} stationary bootstrap resamples, mean block {MEAN_BLOCK}d\n")
    print(f"{'quantity':<42}{'point':>9}{'95% CI':>22}")
    for k in keys:
        iv = out["intervals"][k]
        print(f"{k:<42}{point[k]:>9.3f}   [{iv['lo95']:>7.3f}, {iv['hi95']:>7.3f}]")
    print("\nP(share > 0.5):", {k: round(v, 3) for k, v in out["probabilities"].items()})


if __name__ == "__main__":
    main()
