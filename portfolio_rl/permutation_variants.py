"""Three permutation nulls for the broad-universe study.

The referee's point: a marginal within-date permutation destroys the score's
association with everything at once, including a rewarded characteristic, and
also destroys the score's temporal persistence. Two further nulls separate
those effects.

  marginal    independent within-date shuffle (the paper's current control)
  conditional shuffle within strata of trailing volatility, so the
              characteristic exposure is preserved and only the orthogonal
              content is destroyed. Phi_M - Phi_cond is then the identified
              "beyond the characteristic" quantity the substitution control
              only approximates.
  fixed       one relabelling per fold, applied to every date, so the score's
              temporal persistence (and hence turnover) is preserved.

Turnover is reported for each, because a null that raises turnover charges the
mechanical term a cost the real scores never pay.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from broad_universe_test import OUT, PLACEBO_SEED, TRADING_DAYS, load_universe
from config import ExperimentConfig

N_DRAWS = 200
N_STRATA = 5
CHUNK = 50


def run_chunk(job):
    kind, fold_index, lo, hi = job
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
    av = alpha.values
    n_rows, n_cols = av.shape

    # volatility strata, recomputed each date from past data only
    vol = sr.rolling(63, min_periods=30).std()
    strata = vol.rank(axis=1, pct=True).mul(N_STRATA).apply(np.ceil).clip(1, N_STRATA).fillna(1).values

    rng = np.random.default_rng([PLACEBO_SEED, fold_index, ord(kind[0])])
    out = {}
    for i in range(hi):
        if kind == "marginal":
            perms = [rng.permutation(n_cols) for _ in range(n_rows)]
        elif kind == "conditional":
            perms = []
            for r in range(n_rows):
                pm = np.arange(n_cols)
                for k in range(1, N_STRATA + 1):
                    m = np.where(strata[r] == k)[0]
                    if len(m) > 1:
                        pm[m] = m[rng.permutation(len(m))]
                perms.append(pm)
        else:  # fixed relabelling, identical on every date in the fold
            one = rng.permutation(n_cols)
            perms = [one] * n_rows
        if i < lo:
            continue
        perm = np.empty_like(av)
        for r in range(n_rows):
            perm[r] = av[r][perms[r]]
        fake = pd.DataFrame(perm, index=alpha.index, columns=alpha.columns)
        res = run_backtest(f"{kind}{i}", fold.fold_id, sr,
                           hrp_alpha_tilt_weights(ew, fake, sr, cfg), test_idx, cfg)
        out[i] = (res.returns, float(res.turnover.mean()))
    print(f"  {kind} fold {fold.fold_id} {lo}-{hi} done", flush=True)
    return kind, fold_index, out


def main():
    from metrics import compute_metrics
    jobs = [(k, f, lo, min(lo + CHUNK, N_DRAWS))
            for k in ("marginal", "conditional", "fixed")
            for f in range(6) for lo in range(0, N_DRAWS, CHUNK)]
    workers = max(1, (os.cpu_count() or 2) - 1)
    print(f"{len(jobs)} chunks on {workers} workers", flush=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        results = pool.map(run_chunk, jobs)

    agg = {}
    for kind, f, out in results:
        agg.setdefault(kind, {}).setdefault(f, {}).update(out)

    pooled = pd.read_csv(OUT / "pooled_daily_returns.csv", index_col=0, parse_dates=True)
    real = compute_metrics(pooled["C1"])["Sharpe"]
    bench = compute_metrics(pooled["EW"])["Sharpe"]
    real_turn = json.load(open(OUT / "summary.json"))["turnover_pct_day"]["C1"]

    summary = {"n_draws": N_DRAWS, "n_strata": N_STRATA, "real_sharpe": real,
               "benchmark_sharpe": bench, "real_turnover_pct_day": real_turn}
    draws_out = {}
    for kind in ("marginal", "conditional", "fixed"):
        sh, tn = [], []
        for i in range(N_DRAWS):
            ser = pd.concat([agg[kind][f][i][0] for f in range(6)]).sort_index()
            sh.append(compute_metrics(ser)["Sharpe"])
            tn.append(np.mean([agg[kind][f][i][1] for f in range(6)]))
        sh, tn = np.array(sh), np.array(tn)
        draws_out[kind] = sh
        k = int((sh >= real).sum())
        summary[kind] = {
            "mean_sharpe": float(sh.mean()), "sd": float(sh.std(ddof=1)),
            "max": float(sh.max()), "p_value": (1 + k) / (1 + N_DRAWS),
            "term_vs_benchmark": float(sh.mean()) - bench,
            "real_minus_null": real - float(sh.mean()),
            "turnover_pct_day": 100.0 * float(tn.mean()),
            "turnover_excess_vs_real_pp": 100.0 * float(tn.mean()) - real_turn,
        }
    pd.DataFrame(draws_out).to_csv(OUT / "permutation_variants_draws.csv", index=False)
    (OUT / "permutation_variants.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
