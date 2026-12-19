"""Conditional randomisation: permute the part of the score that five
characteristics cannot explain, and keep the part they can.

Referee point: the conditional null of permutation_variants.py stratified on
volatility quintiles alone, which is coarse and leaves size, beta, liquidity and
momentum free. The standard construction is finer. On each date we regress the
score cross-sectionally on all five characteristics, permute the residuals across
stocks, and add the fitted values back:

    s_i = a + b' c_i + e_i      ->      s*_i = a + b' c_i + e_{pi(i)}

The permuted score therefore has the same linear relationship to every one of the
five characteristics as the real score, date by date, and differs from it only in
the part no characteristic explains. If the framework's claim is right -- that
permutation credits the scores for an exposure rather than for prediction -- this
null should absorb most of what the marginal null credits to the scores.

Characteristics are the five used throughout: trailing 63-day volatility, 12-1
momentum, one-month reversal, log traded value and 252-day beta, each computed
from past data only and converted to within-date ranks.

Writes: results/fair_oos/broad_universe/permutation_residualised.json
        results/fair_oos/broad_universe/permutation_residualised_draws.csv
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from broad_universe_test import OUT, PLACEBO_SEED, load_universe
from config import ExperimentConfig

N_DRAWS = 200
CHUNK = 50
KIND = "residualised"


def characteristic_cube(R: pd.DataFrame, C: pd.DataFrame, V: pd.DataFrame) -> np.ndarray:
    """Within-date ranks of the five characteristics, centred, as (T, N, 5)."""
    mkt = R.mean(axis=1)
    vol = R.rolling(63, min_periods=30).std()
    mom = C.shift(21) / C.shift(252) - 1.0
    rev = C / C.shift(21) - 1.0
    size = np.log((C * V).rolling(63, min_periods=30).median().replace(0, np.nan))
    beta = R.rolling(252, min_periods=120).cov(mkt).div(mkt.rolling(252, min_periods=120).var(), axis=0)
    frames = [vol, mom, rev, size, beta]
    return np.stack([f.rank(axis=1, pct=True).sub(0.5).fillna(0.0).values for f in frames], axis=2)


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
    R, C, V = panel["returns"], panel["close"], panel["volume"]
    idx = R.index
    fold = make_walk_forward_folds(idx, cfg.folds)[fold_index]
    dates = idx[(idx >= fold.train_start) & (idx <= fold.test_end)]
    tr, _, te = fold.masks(idx)
    sr = R.loc[dates]
    alpha, _ = train_predict_alpha(C.loc[dates], sr, V.loc[dates], idx[tr.values])
    ew = pd.DataFrame(1.0 / sr.shape[1], index=sr.index, columns=sr.columns)
    test_idx = idx[te.values]

    cube = characteristic_cube(R, C, V)
    pos = {d: i for i, d in enumerate(idx)}
    rows = [pos[d] for d in alpha.index]
    X_all = cube[rows]                                   # (T, N, 5) aligned to alpha
    av = alpha.values
    n_rows, n_cols = av.shape

    # per-date cross-sectional projection of the score on the five characteristics
    fitted = np.empty_like(av)
    resid = np.empty_like(av)
    for r in range(n_rows):
        X = np.column_stack([np.ones(n_cols), X_all[r]])
        y = av[r]
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        f = X @ b
        fitted[r] = f
        resid[r] = y - f

    rng = np.random.default_rng([PLACEBO_SEED, fold_index, 7])
    out = {}
    for i in range(hi):
        perms = [rng.permutation(n_cols) for _ in range(n_rows)]
        if i < lo:
            continue
        fake = np.empty_like(av)
        for r in range(n_rows):
            fake[r] = fitted[r] + resid[r][perms[r]]
        fk = pd.DataFrame(fake, index=alpha.index, columns=alpha.columns)
        res = run_backtest(f"{KIND}{i}", fold.fold_id, sr,
                           hrp_alpha_tilt_weights(ew, fk, sr, cfg), test_idx, cfg)
        out[i] = (res.returns, float(res.turnover.mean()))
    print(f"  {KIND} fold {fold.fold_id} {lo}-{hi} done", flush=True)
    return fold_index, out


def main() -> None:
    from metrics import compute_metrics
    jobs = [(f, lo, min(lo + CHUNK, N_DRAWS)) for f in range(6) for lo in range(0, N_DRAWS, CHUNK)]
    workers = int(os.environ.get("PERM_WORKERS", "0")) or max(1, (os.cpu_count() or 2) - 1)
    print(f"{len(jobs)} chunks on {workers} workers", flush=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        results = pool.map(run_chunk, jobs)

    agg: dict = {}
    for f, out in results:
        agg.setdefault(f, {}).update(out)

    pooled = pd.read_csv(OUT / "pooled_daily_returns.csv", index_col=0, parse_dates=True)
    real = compute_metrics(pooled["C1"])["Sharpe"]
    bench = compute_metrics(pooled["EW"])["Sharpe"]
    real_turn = json.load(open(OUT / "summary.json"))["turnover_pct_day"]["C1"]
    marg = json.load(open(OUT / "permutation_variants.json"))

    sh, tn = [], []
    for i in range(N_DRAWS):
        ser = pd.concat([agg[f][i][0] for f in range(6)]).sort_index()
        sh.append(compute_metrics(ser)["Sharpe"])
        tn.append(np.mean([agg[f][i][1] for f in range(6)]))
    sh, tn = np.array(sh), np.array(tn)
    k = int((sh >= real).sum())

    credited = real - float(sh.mean())
    marg_credited = marg["marginal"]["real_minus_null"]
    summary = {
        "n_draws": N_DRAWS, "n_characteristics": 5,
        "real_sharpe": real, "benchmark_sharpe": bench, "real_turnover_pct_day": real_turn,
        "mean_sharpe": float(sh.mean()), "sd": float(sh.std(ddof=1)), "max": float(sh.max()),
        "p_value": (1 + k) / (1 + N_DRAWS),
        "term_vs_benchmark": float(sh.mean()) - bench,
        "real_minus_null": credited,
        "turnover_pct_day": 100.0 * float(tn.mean()),
        "turnover_excess_vs_real_pp": 100.0 * float(tn.mean()) - real_turn,
        "marginal_real_minus_null": marg_credited,
        "share_of_marginal_credit_absorbed": 1.0 - credited / marg_credited,
    }
    pd.DataFrame({"residualised": sh}).to_csv(OUT / "permutation_residualised_draws.csv", index=False)
    (OUT / "permutation_residualised.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
