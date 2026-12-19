"""Positive control: does the framework recover a known truth?

Three synthetic worlds are built on the same simulated market and pushed through
the identical portfolio machinery used in the paper. In each world we know by
construction what deserves the credit, and we ask what each diagnostic reports.

  A  FORECAST    scores carry genuine information about the next 5-day residual
                 return at a target IC; no characteristic is rewarded.
  B  PROXY       scores are a noisy monotone function of trailing volatility and
                 carry no information beyond it; volatility IS rewarded.
  C  NOISE       scores are random; no characteristic is rewarded.

Correct answers:
  A  permutation significant, substitution leaves a large residual, controls
     leave a large residual.
  B  permutation significant (the scores do matter), but substitution and
     controls attribute the gain to the characteristic.
  C  nothing anywhere.

Only world B distinguishes the framework from a permutation test used alone.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from config import DATA_DIR, ExperimentConfig

OUT = DATA_DIR.parent / "results" / "fair_oos" / "positive_control"
N_ASSETS = 120
N_DAYS = 1500
N_PLACEBO = 200
TRADING_DAYS = 252
SEED = 20260926
TARGET_IC = 0.06          # rank IC of the informative score, world A
VOL_PREMIUM = 0.55        # annualised return added per unit of cross-sectional vol rank, world B
HORIZON = 5


def simulate_market(seed):
    """A market with a stable cross-sectional volatility spread and one common factor."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-04", periods=N_DAYS)
    cols = [f"A{i:03d}" for i in range(N_ASSETS)]
    sigma = np.exp(rng.normal(np.log(0.018), 0.38, N_ASSETS))      # daily vol, persistent across assets
    beta = rng.normal(1.0, 0.25, N_ASSETS)
    factor = rng.normal(0.0004, 0.010, N_DAYS)
    idio = rng.normal(0.0, 1.0, (N_DAYS, N_ASSETS)) * sigma
    resid = idio                                                    # residual (factor-free) component
    base = beta * factor[:, None] + resid
    return dates, cols, sigma, base, resid, rng


def build_world(world, dates, cols, sigma, base, resid, rng):
    """Return (returns, scores) for a world, plus the truth label."""
    vol_rank = pd.Series(sigma, index=cols).rank(pct=True).values - 0.5
    mu = np.zeros(N_ASSETS)
    if world == "B":
        mu = VOL_PREMIUM / TRADING_DAYS * vol_rank                  # high vol earns more
    rets = pd.DataFrame(base + mu, index=dates, columns=cols)

    fwd = rets.rolling(HORIZON).sum().shift(-HORIZON)               # realised 5-day return
    fwd_resid = fwd.sub(fwd.mean(axis=1), axis=0)
    if world == "A":
        # score = signal about the future residual plus noise, mixed to hit TARGET_IC
        z = fwd_resid.rank(axis=1, pct=True).sub(0.5)
        noise = pd.DataFrame(rng.normal(0, 1, z.shape), index=dates, columns=cols).rank(axis=1, pct=True).sub(0.5)
        w = TARGET_IC / (1 - TARGET_IC ** 2) ** 0.5
        scores = (w * z.fillna(0) + noise)
    elif world == "B":
        # score = volatility rank plus noise: no information beyond the characteristic
        v = pd.DataFrame(np.tile(vol_rank, (len(dates), 1)), index=dates, columns=cols)
        noise = pd.DataFrame(rng.normal(0, 1, v.shape), index=dates, columns=cols).rank(axis=1, pct=True).sub(0.5)
        scores = 1.20 * v + noise
    else:
        scores = pd.DataFrame(rng.normal(0, 1, (len(dates), N_ASSETS)), index=dates, columns=cols)
    scores = scores.rank(axis=1, pct=True).sub(0.5).ewm(alpha=0.25, adjust=False).mean()
    return rets, scores


def ic_of(scores, rets, idx, horizon=HORIZON):
    fwd = rets.rolling(horizon).sum().shift(-horizon)
    r = fwd.sub(fwd.mean(axis=1), axis=0)
    vals = []
    for d in idx:
        if d not in r.index:
            continue
        a, b = scores.loc[d], r.loc[d]
        ok = a.notna() & b.notna()
        if ok.sum() > 20:
            vals.append(a[ok].corr(b[ok], method="spearman"))
    return float(np.nanmean(vals)) if vals else float("nan")


def run_world(world):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from alpha_forecast import hrp_alpha_tilt_weights
    from backtest_engine import run_backtest
    from metrics import compute_metrics
    from stat_tests import newey_west_ttest

    cfg = ExperimentConfig()
    dates, cols, sigma, base, resid, rng = simulate_market(SEED)
    rets, scores = build_world(world, dates, cols, sigma, base, resid, rng)
    test_idx = rets.index[500:]                                     # burn in the rolling windows
    ew = pd.DataFrame(1.0 / N_ASSETS, index=rets.index, columns=cols)

    def bt(name, w):
        return run_backtest(name, world, rets, w, test_idx, cfg).returns

    r_ew = bt("EW", ew)
    r_model = bt("C1", hrp_alpha_tilt_weights(ew, scores, rets, cfg))

    # the substitution control: the same machinery driven by the observable characteristic
    vol63 = rets.rolling(63, min_periods=30).std()
    c_scores = vol63.rank(axis=1, pct=True).sub(0.5).fillna(0.0).ewm(alpha=0.25, adjust=False).mean()
    r_rule = bt("RULE", hrp_alpha_tilt_weights(ew, c_scores, rets, cfg))

    # the permutation control
    pl = []
    prng = np.random.default_rng([SEED, ord(world)])
    sv = scores.values
    for i in range(N_PLACEBO):
        perm = np.empty_like(sv)
        for r in range(sv.shape[0]):
            perm[r] = sv[r][prng.permutation(sv.shape[1])]
        fake = pd.DataFrame(perm, index=scores.index, columns=cols)
        pl.append(compute_metrics(bt(f"pl{i}", hrp_alpha_tilt_weights(ew, fake, rets, cfg)))["Sharpe"])
    pl = np.array(pl)

    s_model, s_ew, s_rule = (compute_metrics(x)["Sharpe"] for x in (r_model, r_ew, r_rule))
    nw_ew = newey_west_ttest((r_model - r_ew).dropna())
    nw_rule = newey_west_ttest((r_model - r_rule).dropna())
    nw_rule_ew = newey_west_ttest((r_rule - r_ew).dropna())

    # characteristic control: regress the daily excess on a tercile long-short volatility portfolio
    months = rets.index.to_period("M")
    w_ls, rows = None, []
    for i, d in enumerate(rets.index):
        if i > 0 and (w_ls is None or months[i] != months[i - 1]):
            x = vol63.iloc[i - 1].dropna()
            if len(x) >= 30:
                q = pd.qcut(x.rank(method="first"), 3, labels=False)
                w_ls = pd.Series(0.0, index=cols)
                w_ls[q.index[q == 2]] = 1.0 / (q == 2).sum()
                w_ls[q.index[q == 0]] = -1.0 / (q == 0).sum()
        rows.append(float((w_ls * rets.loc[d]).sum()) if w_ls is not None else np.nan)
    ls = pd.Series(rows, index=rets.index).reindex(r_model.index)
    y = (r_model - r_ew).dropna()
    X = pd.concat([ls, rets.mean(axis=1)], axis=1).reindex(y.index)
    ok = X.notna().all(axis=1)
    y2, X2 = y[ok].values, np.column_stack([np.ones(ok.sum()), X[ok].values])
    b = np.linalg.lstsq(X2, y2, rcond=None)[0]
    e = y2 - X2 @ b
    n = len(y2)
    L = int(4 * (n / 100) ** (2 / 9))
    Xe = X2 * e[:, None]
    S = Xe.T @ Xe / n
    for l in range(1, L + 1):
        G = Xe[l:].T @ Xe[:-l] / n
        S += (1 - l / (L + 1)) * (G + G.T)
    Q = np.linalg.inv(X2.T @ X2 / n)
    se = np.sqrt(np.diag(Q @ S @ Q / n))

    res = {
        "world": world,
        "true_ic_5d": ic_of(scores, rets, test_idx),
        "vol_premium_annual_pct": 100 * VOL_PREMIUM * (0.5 - (-0.5)) if world == "B" else 0.0,
        "sharpe_model": s_model, "sharpe_benchmark": s_ew, "sharpe_rule": s_rule,
        "excess_vs_benchmark_pct": 100 * nw_ew["mean"] * TRADING_DAYS, "t_vs_benchmark": nw_ew["t"],
        "rule_vs_benchmark_pct": 100 * nw_rule_ew["mean"] * TRADING_DAYS, "t_rule_vs_benchmark": nw_rule_ew["t"],
        "model_minus_rule_pct": 100 * nw_rule["mean"] * TRADING_DAYS, "t_model_minus_rule": nw_rule["t"],
        "placebo_mean_sharpe": float(pl.mean()), "placebo_sd": float(pl.std(ddof=1)),
        "permutation_p": (1 + int((pl >= s_model).sum())) / (1 + N_PLACEBO),
        "mechanical_term": float(pl.mean()) - s_ew,
        "score_specific_term": s_model - float(pl.mean()),
        "intercept_after_control_pct": 100 * b[0] * TRADING_DAYS,
        "t_intercept_after_control": b[0] / se[0],
        "loading_on_vol_portfolio": float(b[1]),
    }
    print(f"  world {world} done: excess {res['excess_vs_benchmark_pct']:+.2f}%  perm p {res['permutation_p']:.3f}  "
          f"model-rule {res['model_minus_rule_pct']:+.2f}% (t {res['t_model_minus_rule']:.2f})  "
          f"resid {res['intercept_after_control_pct']:+.2f}% (t {res['t_intercept_after_control']:.2f})", flush=True)
    return res


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(3) as pool:
        out = pool.map(run_world, ["A", "B", "C"])
    (OUT / "positive_control.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame(out).to_csv(OUT / "positive_control.csv", index=False)
    print(json.dumps(out, indent=2))
