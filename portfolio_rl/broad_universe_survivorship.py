"""Pre-registered control 3 for the broad-universe test: 20 random universes
dropping 10% of the names, ranker retrained on each; C1 (1/N + tilt) against
1/N of the same reduced universe, pooled over the six test folds."""
from __future__ import annotations

import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from broad_universe_test import OUT, TRADING_DAYS, load_universe
from config import ExperimentConfig

N_UNIVERSES, DROP_FRAC, SEED = 20, 0.10, 20260914


def run_universe(u):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import torch
    torch.set_num_threads(2)
    from alpha_forecast import hrp_alpha_tilt_weights, train_predict_alpha
    from backtest_engine import run_backtest
    from walk_forward import make_walk_forward_folds

    cfg = ExperimentConfig()
    panel = load_universe(end="2026-01-01")
    cols = panel["returns"].columns
    rng = np.random.default_rng([SEED, u])
    keep = sorted(rng.choice(cols, size=int(round(len(cols) * (1 - DROP_FRAC))), replace=False))
    close, returns, volume = panel["close"][keep], panel["returns"][keep], panel["volume"][keep]
    idx = returns.index
    c1, ew = [], []
    for fold in make_walk_forward_folds(idx, cfg.folds):
        dates = idx[(idx >= fold.train_start) & (idx <= fold.test_end)]
        train_mask, _, test_mask = fold.masks(idx)
        train_idx, test_idx = idx[train_mask.values], idx[test_mask.values]
        sc, sr, sv = close.loc[dates], returns.loc[dates], volume.loc[dates]
        eq = pd.DataFrame(1.0 / sr.shape[1], index=sr.index, columns=sr.columns)
        alpha, _ = train_predict_alpha(sc, sr, sv, train_idx)
        c1.append(run_backtest("C1", fold.fold_id, sr, hrp_alpha_tilt_weights(eq, alpha, sr, cfg), test_idx, cfg).returns)
        ew.append(run_backtest("EW", fold.fold_id, sr, eq, test_idx, cfg).returns)
    c1, ew = pd.concat(c1).sort_index(), pd.concat(ew).sort_index()
    print(f"  universe {u} (N={len(keep)}) done", flush=True)
    return u, len(keep), c1, ew


def main():
    from stat_tests import newey_west_ttest
    workers = max(1, (os.cpu_count() or 2) - 2)
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(run_universe, range(N_UNIVERSES))
    rows = []
    for u, n, c1, ew in res:
        nw = newey_west_ttest(c1 - ew)
        rows.append({"universe": u, "N": n, "excess_pct_pa": 100 * nw["mean"] * TRADING_DAYS, "nw_t": nw["t"],
                     "nw_p_one_sided": nw["p_approx"] / 2 if nw["t"] > 0 else 1 - nw["p_approx"] / 2})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "survivorship_subsets.csv", index=False)
    summ = {"n_universes": N_UNIVERSES, "drop_frac": DROP_FRAC, "excess_mean": float(df.excess_pct_pa.mean()),
            "excess_min": float(df.excess_pct_pa.min()), "excess_max": float(df.excess_pct_pa.max()),
            "positive_excess": int((df.excess_pct_pa > 0).sum()), "t_mean": float(df.nw_t.mean()),
            "t_min": float(df.nw_t.min()), "t_max": float(df.nw_t.max()), "t_above_1.645": int((df.nw_t > 1.645).sum()),
            "t_above_1.96": int((df.nw_t > 1.96).sum())}
    (OUT / "survivorship_subsets.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(df.round(3).to_string(index=False)); print(summ)


if __name__ == "__main__":
    main()
