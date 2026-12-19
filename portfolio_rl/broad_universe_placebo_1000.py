"""1,000 within-date permutations per fold for the broad-universe study.

Same machinery as broad_universe_test.py; only the permutation count changes.
Work is parallelised over (fold, chunk) pairs so that all cores are used even
though each fold's permutations are sequential.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from broad_universe_test import OUT, PLACEBO_SEED, load_universe
from config import ExperimentConfig

N_PLACEBO = 1000
CHUNK = 125            # 8 chunks per fold, 48 jobs in total


def run_chunk(job):
    fold_index, lo, hi = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    from alpha_forecast import hrp_alpha_tilt_weights, train_predict_alpha
    from backtest_engine import run_backtest
    from walk_forward import make_walk_forward_folds

    cfg = ExperimentConfig()
    panel = load_universe(end="2026-01-01")
    idx = panel["returns"].index
    fold = make_walk_forward_folds(idx, cfg.folds)[fold_index]
    dates = idx[(idx >= fold.train_start) & (idx <= fold.test_end)]
    tr, _, te = fold.masks(idx)
    sr = panel["returns"].loc[dates]
    alpha, _ = train_predict_alpha(panel["close"].loc[dates], sr, panel["volume"].loc[dates], idx[tr.values])
    ew = pd.DataFrame(1.0 / sr.shape[1], index=sr.index, columns=sr.columns)
    test_idx = idx[te.values]

    # the permutation stream is reproduced from the start of the fold so that a
    # chunk draws exactly the permutations it would have drawn in a serial run
    rng = np.random.default_rng([PLACEBO_SEED, fold_index])
    av = alpha.values
    n_rows, n_cols = av.shape
    out = {}
    for i in range(hi):
        perms = [rng.permutation(n_cols) for _ in range(n_rows)]
        if i < lo:
            continue
        perm = np.empty_like(av)
        for r in range(n_rows):
            perm[r] = av[r][perms[r]]
        fake = pd.DataFrame(perm, index=alpha.index, columns=alpha.columns)
        w = hrp_alpha_tilt_weights(ew, fake, sr, cfg)
        out[i] = run_backtest(f"pl{i}", fold.fold_id, sr, w, test_idx, cfg).returns
    print(f"  fold {fold.fold_id} chunk {lo}-{hi} done", flush=True)
    return fold_index, out


def main():
    from metrics import compute_metrics
    jobs = [(f, lo, min(lo + CHUNK, N_PLACEBO)) for f in range(6) for lo in range(0, N_PLACEBO, CHUNK)]
    workers = max(1, (os.cpu_count() or 2) - 1)
    print(f"{len(jobs)} chunk jobs on {workers} workers, {N_PLACEBO} permutations per fold", flush=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        results = pool.map(run_chunk, jobs)
    byfold = {}
    for fold_index, out in results:
        byfold.setdefault(fold_index, {}).update(out)
    sharpes = []
    for i in range(N_PLACEBO):
        pooled = pd.concat([byfold[f][i] for f in range(6)]).sort_index()
        sharpes.append(compute_metrics(pooled)["Sharpe"])
    sharpes = np.array(sharpes)
    pd.DataFrame({"placebo_sharpe": sharpes}).to_csv(OUT / "placebo_draws_1000.csv", index=False)

    pooled_real = pd.read_csv(OUT / "pooled_daily_returns.csv", index_col=0, parse_dates=True)
    real = compute_metrics(pooled_real["C1"])["Sharpe"]
    bench = compute_metrics(pooled_real["EW"])["Sharpe"]
    k = int((sharpes >= real).sum())
    summ = {"n_permutations": N_PLACEBO, "placebo_mean": float(sharpes.mean()),
            "placebo_sd": float(sharpes.std(ddof=1)), "placebo_max": float(sharpes.max()),
            "placebo_p05": float(np.percentile(sharpes, 5)), "placebo_p95": float(np.percentile(sharpes, 95)),
            "real": real, "benchmark": bench, "n_ge_real": k,
            "p_value": (1 + k) / (1 + N_PLACEBO),
            "mechanical_term": float(sharpes.mean()) - bench,
            "score_specific_term": real - float(sharpes.mean()),
            "mc_se_of_mean": float(sharpes.std(ddof=1) / np.sqrt(N_PLACEBO))}
    (OUT / "placebo_1000_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
