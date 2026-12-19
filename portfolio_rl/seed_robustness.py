"""Are the paper's conclusions a property of seed 42?

Referee point: the ranker is trained with a single seed, and the central claims
concern what its scores encode, so the loadings, the information coefficient and the
substitution residual should be reported across seeds.

Six seeds, everything else frozen: the same folds, features, target, tilt strength,
cap, cadence, blending, band, cost and 1/N backbone. For each seed we report the
excess over equal weighting, the active weights' exposure to volatility and traded
value, the five-day information coefficient, and the paired difference against the
volatility rule.

Writes: results/fair_oos/broad_universe/seed_robustness.json
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from broad_universe_test import OUT, TRADING_DAYS, load_universe
from config import ExperimentConfig

SEEDS = (42, 1, 7, 13, 99, 2024)


def run_seed(seed: int) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import torch
    torch.set_num_threads(2)
    from alpha_forecast import AlphaModelConfig, hrp_alpha_tilt_weights, train_predict_alpha
    from backtest_engine import run_backtest
    from metrics import compute_metrics
    from stat_tests import newey_west_ttest
    from walk_forward import make_walk_forward_folds

    cfg = ExperimentConfig()
    acfg = AlphaModelConfig(seed=seed)
    panel = load_universe("2026-01-01")
    R, C, V = panel["returns"], panel["close"], panel["volume"]
    idx = R.index

    rets, weights, scores = [], [], []
    for f in make_walk_forward_folds(idx, cfg.folds):
        dates = idx[(idx >= f.train_start) & (idx <= f.test_end)]
        tr, _, te = f.masks(idx)
        sr = R.loc[dates]
        alpha, _ = train_predict_alpha(C.loc[dates], sr, V.loc[dates], idx[tr.values], acfg)
        ew = pd.DataFrame(1.0 / sr.shape[1], index=sr.index, columns=sr.columns)
        w = hrp_alpha_tilt_weights(ew, alpha, sr, cfg)
        test_idx = idx[te.values]
        res = run_backtest(f"S{seed}", f.fold_id, sr, w, test_idx, cfg)
        rets.append(res.returns)
        weights.append(res.weights)
        scores.append(alpha.loc[alpha.index.intersection(test_idx)])

    ret = pd.concat(rets).sort_index()
    W = pd.concat(weights).sort_index().reindex(columns=R.columns)
    alpha_oos = pd.concat(scores).sort_index()

    pooled = pd.read_csv(OUT / "pooled_daily_returns.csv", index_col=0, parse_dates=True)
    rules = pd.read_csv(OUT / "rule_comparison_daily_returns.csv", index_col=0, parse_dates=True)
    ret = ret.reindex(pooled.index).dropna()

    vol = R.rolling(63, min_periods=30).std()
    size = np.log((C * V).rolling(63, min_periods=30).median().replace(0, np.nan))
    active = W.sub(1.0 / W.shape[1])

    def spearman(X):
        cs = []
        for d in active.index[::5]:
            if d not in X.index:
                continue
            x, a = X.loc[d], active.loc[d]
            ok = x.notna() & a.notna()
            if ok.sum() > 20:
                cs.append(a[ok].corr(x[ok], method="spearman"))
        return float(np.mean(cs))

    load = []
    for d in active.index:
        if d not in vol.index:
            continue
        c = vol.loc[d].rank(pct=True) - 0.5
        a = active.loc[d]
        ok = c.notna() & a.notna()
        if ok.sum() < 30:
            continue
        cc = c[ok] - c[ok].mean()
        den = float((cc ** 2).sum())
        if den > 0:
            load.append(float((a[ok] * cc).sum() / den))

    fwd = C.shift(-5) / C - 1.0
    rr = fwd.sub(fwd.mean(axis=1), axis=0)
    ics = []
    for d in alpha_oos.index:
        if d not in rr.index:
            continue
        a, y = alpha_oos.loc[d], rr.loc[d]
        ok = a.notna() & y.notna()
        if ok.sum() > 20:
            ics.append(a[ok].corr(y[ok], method="spearman"))

    d_ew = newey_west_ttest((ret - pooled["EW"].reindex(ret.index)).dropna())
    d_rule = newey_west_ttest((ret - rules["RULE_vol"].reindex(ret.index)).dropna())
    out = {
        "seed": seed,
        "sharpe": compute_metrics(ret)["Sharpe"],
        "excess_over_EW_pct_pa": 100 * d_ew["mean"] * TRADING_DAYS, "t_vs_EW": d_ew["t"],
        "residual_over_rule_pct_pa": 100 * d_rule["mean"] * TRADING_DAYS, "t_vs_rule": d_rule["t"],
        "spearman_volatility": spearman(vol), "spearman_traded_value": spearman(size),
        "loading_on_volatility_rank": float(np.mean(load)),
        "ic_5d": float(np.mean(ics)),
    }
    print(f"  seed {seed:>5}: excess {out['excess_over_EW_pct_pa']:+.2f} (t {out['t_vs_EW']:.2f})  "
          f"vol corr {out['spearman_volatility']:+.3f}  IC {out['ic_5d']:+.4f}  "
          f"resid {out['residual_over_rule_pct_pa']:+.2f} (t {out['t_vs_rule']:.2f})", flush=True)
    return out


def main() -> None:
    workers = min(len(SEEDS), max(1, (os.cpu_count() or 2) // 3))
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(run_seed, list(SEEDS))
    rows = sorted(rows, key=lambda r: SEEDS.index(r["seed"]))
    df = pd.DataFrame(rows).set_index("seed")
    summary = {
        "seeds": list(SEEDS),
        "per_seed": rows,
        "range": {c: [float(df[c].min()), float(df[c].max())] for c in df.columns},
        "mean": {c: float(df[c].mean()) for c in df.columns},
        "sd": {c: float(df[c].std(ddof=1)) for c in df.columns},
    }
    (OUT / "seed_robustness.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + df.round(4).to_string())
    print(f"\nwritten {OUT / 'seed_robustness.json'}")


if __name__ == "__main__":
    main()
