"""Post hoc (not pre-registered): the same test inside the large-cap and the small-cap
terciles of the universe (terciles of median 2019 traded value, fixed before the
sample), to see whether the edge over 1/N is a breadth effect or a small-cap effect.
Ranker retrained inside each tercile; C1 = 1/N of the tercile + tilt; benchmark = 1/N
of the same tercile.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from broad_universe_test import OUT, RAW, TRADING_DAYS, load_universe
from config import ExperimentConfig


def job(args):
    group, i = args
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import torch
    torch.set_num_threads(2)
    from alpha_forecast import hrp_alpha_tilt_weights, train_predict_alpha
    from backtest_engine import run_backtest
    from walk_forward import make_walk_forward_folds
    cfg = ExperimentConfig()
    p = load_universe("2026-01-01")
    uni = pd.read_csv(RAW / "_universe.csv")
    uni = uni[uni.included].set_index("ticker")["median_traded_value_2019"].reindex(p["returns"].columns)
    q = pd.qcut(uni.rank(method="first"), 3, labels=["small", "mid", "large"])
    keep = sorted(q.index[q == group])
    close, returns, volume = p["close"][keep], p["returns"][keep], p["volume"][keep]
    idx = returns.index
    f = make_walk_forward_folds(idx, cfg.folds)[i]
    dates = idx[(idx >= f.train_start) & (idx <= f.test_end)]
    tr, _, te = f.masks(idx)
    sc, sr, sv = close.loc[dates], returns.loc[dates], volume.loc[dates]
    ew = pd.DataFrame(1.0 / sr.shape[1], index=sr.index, columns=sr.columns)
    alpha, _ = train_predict_alpha(sc, sr, sv, idx[tr.values])
    c1 = run_backtest("C1", f.fold_id, sr, hrp_alpha_tilt_weights(ew, alpha, sr, cfg), idx[te.values], cfg).returns
    e = run_backtest("EW", f.fold_id, sr, ew, idx[te.values], cfg).returns
    return group, len(keep), c1, e


if __name__ == "__main__":
    from metrics import compute_metrics
    from stat_tests import newey_west_ttest, paired_block_bootstrap
    jobs = [(g, i) for g in ("large", "small") for i in range(6)]
    with mp.get_context("spawn").Pool(min(len(jobs), max(1, (os.cpu_count() or 2) - 2))) as pool:
        res = pool.map(job, jobs)
    out = {}
    for g in ("large", "small"):
        rows = [r for r in res if r[0] == g]
        c1 = pd.concat([r[2] for r in rows]).sort_index()
        ew = pd.concat([r[3] for r in rows]).sort_index()
        pd.DataFrame({"C1": c1, "EW": ew}).to_csv(OUT / f"by_size_{g}_daily_returns.csv")
        nw = newey_west_ttest(c1 - ew)
        bt = paired_block_bootstrap(c1, ew, n_boot=3000, block=20, seed=123)
        out[g] = {"N": rows[0][1], "excess_pct_pa": 100 * nw["mean"] * TRADING_DAYS, "nw_t": nw["t"],
                  "nw_p_one_sided": nw["p_approx"] / 2 if nw["t"] > 0 else 1 - nw["p_approx"] / 2,
                  "boot_p_one_sided": bt["p_value_one_sided"],
                  "sharpe_C1": compute_metrics(c1)["Sharpe"], "sharpe_EW": compute_metrics(ew)["Sharpe"],
                  "cagr_C1_pct": 100 * compute_metrics(c1)["CAGR"], "cagr_EW_pct": 100 * compute_metrics(ew)["CAGR"]}
        o = out[g]
        print(f"{g:6s} N={o['N']}: C1 - 1/N {o['excess_pct_pa']:+.2f}% p.a.  NW t={o['nw_t']:.2f}  p1={o['nw_p_one_sided']:.3f}  boot p={o['boot_p_one_sided']:.3f} "
              f"| Sharpe {o['sharpe_C1']:.3f} vs {o['sharpe_EW']:.3f} | CAGR {o['cagr_C1_pct']:.2f} vs {o['cagr_EW_pct']:.2f}")
    (OUT / "by_size.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
