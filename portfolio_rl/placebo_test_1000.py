"""1,000 within-date permutations for the 49-stock study (Study 1).

Same construction as placebo_test.py: HRP backbone, the same ranker, the same
tilt machinery. The single generator of the original is replaced by a per-fold
generator seeded by (BASE_SEED, fold index) so that folds can be parallelised;
the draws are therefore a different but equally valid sample from the same null.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from config import ExperimentConfig, TABLE_DIR

OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "tables"
N_PLACEBO = 1000
CHUNK = 125
BASE_SEED = 20260802


def _panel():
    from data_pipeline import build_panel, default_universe, load_price_data
    cfg = ExperimentConfig()
    tickers = default_universe(None)
    raw = load_price_data(tickers, cfg, allow_download=False)
    tickers = [t for t in tickers if t in raw]
    return cfg, build_panel({t: raw[t] for t in tickers})


def run_chunk(job):
    fold_index, lo, hi = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    from alpha_forecast import hrp_alpha_tilt_weights, train_predict_alpha
    from backtest_engine import run_backtest
    from benchmarks_modern import generate_classical_benchmark_weights
    from walk_forward import make_walk_forward_folds

    cfg, panel = _panel()
    idx = panel["returns"].index
    fold = make_walk_forward_folds(idx, cfg.folds)[fold_index]
    dates = idx[(idx >= fold.train_start) & (idx <= fold.test_end)]
    tr, _, te = fold.masks(idx)
    seg_returns = panel["returns"].loc[dates]
    hrp = generate_classical_benchmark_weights(seg_returns, cfg)["HRP"]
    alpha, _ = train_predict_alpha(panel["close"].loc[dates], seg_returns,
                                   panel["volume"].loc[dates], idx[tr.values])
    test_idx = idx[te.values]

    out = {}
    if lo == 0:  # the real and backbone series only need computing once per fold
        out["__real__"] = run_backtest("real", fold.fold_id, seg_returns,
                                       hrp_alpha_tilt_weights(hrp, alpha, seg_returns, cfg), test_idx, cfg).returns
        out["__hrp__"] = run_backtest("hrp", fold.fold_id, seg_returns, hrp, test_idx, cfg).returns

    rng = np.random.default_rng([BASE_SEED, fold_index])
    av = alpha.values
    n_rows, n_cols = av.shape
    for i in range(hi):
        perms = [rng.permutation(n_cols) for _ in range(n_rows)]
        if i < lo:
            continue
        perm = np.empty_like(av)
        for r in range(n_rows):
            perm[r] = av[r][perms[r]]
        fake = pd.DataFrame(perm, index=alpha.index, columns=alpha.columns)
        w = hrp_alpha_tilt_weights(hrp, fake, seg_returns, cfg)
        out[i] = run_backtest(f"pl{i}", fold.fold_id, seg_returns, w, test_idx, cfg).returns
    print(f"  fold {fold.fold_id} chunk {lo}-{hi} done", flush=True)
    return fold_index, out


def main():
    from metrics import compute_metrics
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(f, lo, min(lo + CHUNK, N_PLACEBO)) for f in range(6) for lo in range(0, N_PLACEBO, CHUNK)]
    workers = max(1, (os.cpu_count() or 2) - 1)
    print(f"{len(jobs)} chunk jobs on {workers} workers", flush=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        results = pool.map(run_chunk, jobs)
    byfold, real_p, hrp_p = {}, [], []
    for fold_index, out in results:
        for k, v in out.items():
            if k == "__real__":
                real_p.append(v)
            elif k == "__hrp__":
                hrp_p.append(v)
            else:
                byfold.setdefault(fold_index, {})[k] = v
    real = compute_metrics(pd.concat(real_p).sort_index())["Sharpe"]
    hrp = compute_metrics(pd.concat(hrp_p).sort_index())["Sharpe"]
    sh = np.array([compute_metrics(pd.concat([byfold[f][i] for f in range(6)]).sort_index())["Sharpe"]
                   for i in range(N_PLACEBO)])
    pd.DataFrame({"placebo_sharpe": sh}).to_csv(OUT_DIR / "placebo_draws_1000.csv", index=False)
    k = int((sh >= real).sum())
    summ = {"n_permutations": N_PLACEBO, "placebo_mean": float(sh.mean()), "placebo_sd": float(sh.std(ddof=1)),
            "placebo_max": float(sh.max()), "real": real, "backbone": hrp, "n_ge_real": k,
            "p_value": (1 + k) / (1 + N_PLACEBO),
            "mechanical_term": float(sh.mean()) - hrp, "score_specific_term": real - float(sh.mean()),
            "mechanical_share_pct": 100 * (float(sh.mean()) - hrp) / (real - hrp),
            "mc_se_of_mean": float(sh.std(ddof=1) / np.sqrt(N_PLACEBO))}
    (OUT_DIR / "placebo_1000_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
