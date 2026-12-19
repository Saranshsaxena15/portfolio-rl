"""A simulation grid for the attribution framework: power and bias of every
partition term as the data-generating process moves.

Referee point: the positive control fixes one value of every parameter, so it
shows that the diagnostics can separate a forecast from a proxy but says nothing
about when they can.  This script sweeps four quantities --- the correlation
between the score and the observable characteristic, the score's true information
coefficient, the size of the characteristic premium, and the sample length ---
and reports, for every cell, the rejection rate of each control and the bias of
each partition term against a ground truth that the simulation defines.

Ground truth.  Returns are generated as a premium-free base path plus a
characteristic premium.  The score is built from the base path, so the identical
score can be pushed through the identical rule on the base path, where by
construction no characteristic is rewarded.  The strategy's excess over the
benchmark on that path is the score's true information contribution; the
difference between an estimated partition term and that number is its bias.

The allocation rule is a vectorised reimplementation of the rule used throughout
the paper --- a log-linear tilt of strength 0.70 on the standardised score,
capped at 16% and renormalised, fortnightly, blended a quarter of the way to
target, executed only when total turnover reaches 10%, with 11 basis points
charged on daily turnover including drift.  `--verify` reproduces the three
worlds of the positive control through this implementation as a check that it
agrees with the full engine.

Writes: results/fair_oos/positive_control/grid.csv
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_DIR

OUT = DATA_DIR.parent / "results" / "fair_oos" / "positive_control"

N_ASSETS = 120
TRADING_DAYS = 252
BURN_IN = 250
REBAL_EVERY = 10
TILT, CAP, BLEND, BAND, COST = 0.70, 0.16, 0.25, 0.10, 11e-4
VOL_WINDOW, HORIZON, EWM_ALPHA = 63, 5, 0.25
N_PERM = 30
REPS = 12
SEED = 20260927

# base cell: a mixed world whose score-characteristic correlation is about the
# 0.68 measured in Study 2, with a modest forecast and a real premium
BASE = dict(ic=0.04, w_char=0.35, premium=0.55, days=1500)
GRID_W_CHAR = [0.0, 0.1, 0.2, 0.35, 0.6, 1.2]
GRID_IC = [0.0, 0.02, 0.04, 0.06, 0.10]
GRID_PREMIUM = [0.0, 0.15, 0.35, 0.55, 0.75]
GRID_DAYS = [500, 750, 1000, 1500, 2250, 3000]


# --------------------------------------------------------------------------- #
# market, characteristic and scores
# --------------------------------------------------------------------------- #
def centred_ranks(x: np.ndarray) -> np.ndarray:
    """Within-row percentile ranks centred at zero; NaN rows become zero."""
    out = np.zeros_like(x, dtype=float)
    finite = np.isfinite(x)
    for t in range(x.shape[0]):
        row, ok = x[t], finite[t]
        k = int(ok.sum())
        if k < 2:
            continue
        order = np.argsort(np.argsort(row[ok]))
        out[t, ok] = (order + 1.0) / k - 0.5
    return out


def ewm(x: np.ndarray, alpha: float = EWM_ALPHA) -> np.ndarray:
    out = np.empty_like(x)
    acc = x[0].copy()
    out[0] = acc
    for t in range(1, x.shape[0]):
        acc = (1.0 - alpha) * acc + alpha * x[t]
        out[t] = acc
    return out


def rolling_std(R: np.ndarray, window: int = VOL_WINDOW) -> np.ndarray:
    T = R.shape[0]
    out = np.full_like(R, np.nan)
    c1 = np.cumsum(np.vstack([np.zeros((1, R.shape[1])), R]), axis=0)
    c2 = np.cumsum(np.vstack([np.zeros((1, R.shape[1])), R ** 2]), axis=0)
    for t in range(window - 1, T):
        lo = t - window + 1
        n = window
        m = (c1[t + 1] - c1[lo]) / n
        v = (c2[t + 1] - c2[lo]) / n - m ** 2
        out[t] = np.sqrt(np.maximum(v, 0.0))
    return out


def simulate(seed: int, days: int, premium: float):
    """Base (premium-free) returns, the premium overlay, and the true vol rank."""
    rng = np.random.default_rng(seed)
    sigma = np.exp(rng.normal(np.log(0.018), 0.38, N_ASSETS))
    beta = rng.normal(1.0, 0.25, N_ASSETS)
    factor = rng.normal(0.0004, 0.010, days)
    base = beta * factor[:, None] + rng.normal(0.0, 1.0, (days, N_ASSETS)) * sigma
    true_vol_rank = np.argsort(np.argsort(sigma)) / (N_ASSETS - 1.0) - 0.5
    mu = premium / TRADING_DAYS * true_vol_rank
    return base, base + mu, rng, true_vol_rank


def make_scores(rng, base: np.ndarray, vol_rank_obs: np.ndarray, ic: float, w_char: float):
    """Score = information about the base path's forward residual + characteristic + noise."""
    T = base.shape[0]
    fwd = np.full_like(base, np.nan)
    csum = np.cumsum(np.vstack([np.zeros((1, base.shape[1])), base]), axis=0)
    fwd[: T - HORIZON] = csum[HORIZON:T] - csum[: T - HORIZON]
    fwd[: T - HORIZON] -= fwd[: T - HORIZON].mean(axis=1, keepdims=True)
    q_sig = centred_ranks(fwd)
    q_noise = centred_ranks(rng.normal(0.0, 1.0, base.shape))
    w_sig = ic / max(np.sqrt(1.0 - min(ic, 0.99) ** 2), 1e-9)
    s = w_sig * q_sig + w_char * vol_rank_obs + q_noise
    return ewm(centred_ranks(s))


# --------------------------------------------------------------------------- #
# the allocation rule and the backtest, vectorised over assets
# --------------------------------------------------------------------------- #
def tilt_path(scores: np.ndarray) -> np.ndarray:
    """Weight path of the paper's rule with a 1/N backbone."""
    T, N = scores.shape
    base = np.full(N, 1.0 / N)
    cur = base.copy()
    W = np.empty((T, N))
    for t in range(T):
        if t >= 60 and t % REBAL_EVERY == 0:
            z = scores[t] - scores[t].mean()
            sd = scores[t].std()
            z = z / (sd + 1e-12)
            raw = np.minimum(base * np.exp(TILT * np.clip(z, -2.0, 2.0)), CAP)
            target = raw / max(raw.sum(), 1e-12)
            blended = (1.0 - BLEND) * cur + BLEND * target
            blended /= max(blended.sum(), 1e-12)
            if np.abs(blended - cur).sum() >= BAND:
                cur = blended
        W[t] = cur
    return W


def backtest(W: np.ndarray, R: np.ndarray, start: int, with_turnover: bool = False):
    """Net daily returns: weights dated t earn R[t+1] and pay cost on turnover."""
    T, N = R.shape
    prev = np.full(N, 1.0 / N)
    net = np.empty(T - 1)
    turns = np.empty(T - 1)
    for i in range(1, T):
        desired = W[i - 1]
        turn = np.abs(desired - prev).sum()
        turns[i - 1] = turn
        gross = float(desired @ R[i])
        net[i - 1] = gross - COST * turn
        prev = desired * (1.0 + R[i]) / max(1.0 + gross, 1e-12)
        prev /= max(prev.sum(), 1e-12)
    if with_turnover:
        return net[start - 1:], float(turns[start - 1:].mean())
    return net[start - 1:]


def nw_t(x: np.ndarray) -> float:
    n = len(x)
    if n < 20:
        return float("nan")
    m = x.mean()
    e = x - m
    L = int(4 * (n / 100) ** (2 / 9))
    s = float(e @ e) / n
    for l in range(1, L + 1):
        s += 2.0 * (1 - l / (L + 1)) * float(e[l:] @ e[:-l]) / n
    return m / np.sqrt(max(s, 1e-24) / n)


def ann(x: np.ndarray) -> float:
    return 100.0 * float(x.mean()) * TRADING_DAYS


# --------------------------------------------------------------------------- #
# one replication of one cell
# --------------------------------------------------------------------------- #
def one_rep(args) -> dict:
    ic, w_char, premium, days, rep = args
    seed = int(abs(hash((round(ic, 4), round(w_char, 4), round(premium, 4), days, rep))) % (2 ** 31))
    base, R, rng, true_rank = simulate(seed, days, premium)

    vol_obs = centred_ranks(rolling_std(base))
    vol_obs = np.nan_to_num(vol_obs)
    scores = make_scores(rng, base, vol_obs, ic, w_char)
    char_scores = ewm(vol_obs)

    W_ew = np.full((days, N_ASSETS), 1.0 / N_ASSETS)
    W_m, W_c = tilt_path(scores), tilt_path(char_scores)

    r_ew = backtest(W_ew, R, BURN_IN)
    r_m, turn_m = backtest(W_m, R, BURN_IN, with_turnover=True)
    r_c = backtest(W_c, R, BURN_IN)
    cst = true_rank - true_rank.mean()
    den = float(cst @ cst)
    act = W_m[BURN_IN:] - 1.0 / N_ASSETS
    load_true = float((act @ cst).mean() / den) if den > 0 else float("nan")
    r_ew0, r_m0 = (backtest(W, base, BURN_IN) for W in (W_ew, W_m))

    total = ann(r_m - r_ew)
    total0 = ann(r_m0 - r_ew0)
    subst = ann(r_c - r_ew)
    resid = ann(r_m - r_c)

    perm = np.empty(N_PERM)
    perm0 = np.empty(N_PERM)
    sv = scores
    for k in range(N_PERM):
        order = rng.permuted(np.tile(np.arange(N_ASSETS), (days, 1)), axis=1)
        W_p = tilt_path(np.take_along_axis(sv, order, axis=1))
        perm[k] = ann(backtest(W_p, R, BURN_IN) - r_ew)
        perm0[k] = ann(backtest(W_p, base, BURN_IN) - r_ew0)
    perm_mean = float(perm.mean())
    # the score's own contribution, measured where no characteristic is rewarded
    truth = total0 - float(perm0.mean())
    perm_sd = float(perm.std(ddof=1))

    # realised properties of this draw
    fwd = np.full_like(base, np.nan)
    csum = np.cumsum(np.vstack([np.zeros((1, N_ASSETS)), base]), axis=0)
    fwd[: days - HORIZON] = csum[HORIZON:days] - csum[: days - HORIZON]
    fwd[: days - HORIZON] -= fwd[: days - HORIZON].mean(axis=1, keepdims=True)
    qf = centred_ranks(fwd)[BURN_IN: days - HORIZON]
    qs = scores[BURN_IN: days - HORIZON]
    ic_real = float(np.nanmean([np.corrcoef(qs[t], qf[t])[0, 1] for t in range(len(qs))]))
    rho_real = float(np.nanmean([np.corrcoef(scores[t], vol_obs[t])[0, 1]
                                for t in range(BURN_IN, days)]))

    return dict(
        ic=ic, w_char=w_char, premium=premium, days=days, rep=rep,
        ic_realised=ic_real, rho_realised=rho_real,
        total=total, truth=truth, total_no_premium=total0,
        mechanical=perm_mean, perm_credited=total - perm_mean,
        substitution=subst, residual=resid,
        perm_p=(1 + int((perm >= total).sum())) / (1 + N_PERM),
        perm_z=(total - perm_mean) / max(perm_sd, 1e-12),
        t_vs_ew=nw_t(r_m - r_ew), t_vs_rule=nw_t(r_m - r_c),
        turnover=100.0 * turn_m, load_true=load_true,
    )


def cells() -> list[tuple]:
    seen, out = set(), []
    for key, values in (("w_char", GRID_W_CHAR), ("ic", GRID_IC),
                        ("premium", GRID_PREMIUM), ("days", GRID_DAYS)):
        for v in values:
            c = dict(BASE, **{key: v})
            out.append(c)
    for ic in GRID_IC:                       # the interaction slice
        for w in GRID_W_CHAR:
            out.append(dict(BASE, ic=ic, w_char=w))
    uniq = []
    for c in out:
        k = (c["ic"], c["w_char"], c["premium"], c["days"])
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    return [(c["ic"], c["w_char"], c["premium"], c["days"]) for c in uniq]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true",
                    help="reproduce the three positive-control worlds only")
    ap.add_argument("--workers", type=int, default=0, help="0 selects cpu_count-1")
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--table7", action="store_true",
                    help="only the cells printed in the manuscript table")
    args = ap.parse_args()

    reps = args.reps
    if args.verify:
        jobs = ([(0.06, 0.0, 0.0, 1500, r) for r in range(reps)]
                + [(0.0, 1.2, 0.55, 1500, r) for r in range(reps)]
                + [(0.0, 0.0, 0.0, 1500, r) for r in range(reps)])
        tag = "grid_verify.csv"
    elif args.table7:
        t7 = [(0.0, w, 0.55, 1500) for w in GRID_W_CHAR] + [(ic, 0.0, 0.55, 1500) for ic in GRID_IC]
        seen, uniq = set(), []
        for c in t7:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        jobs = [c + (r,) for c in uniq for r in range(reps)]
        tag = "grid_table7.csv"
    else:
        jobs = [c + (r,) for c in cells() for r in range(reps)]
        tag = "grid.csv"

    print(f"{len(jobs)} replications over {len(jobs) // max(reps,1)} cells", flush=True)
    workers = args.workers if args.workers > 0 else max(1, (mp.cpu_count() or 2) - 1)
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = []
        for i, row in enumerate(pool.imap_unordered(one_rep, jobs, chunksize=2), 1):
            rows.append(row)
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / tag.replace(".csv", "_draws.csv"), index=False)

    g = df.groupby(["ic", "w_char", "premium", "days"])
    summary = g.agg(
        reps=("rep", "size"),
        ic_realised=("ic_realised", "mean"),
        rho_realised=("rho_realised", "mean"),
        turnover=("turnover", "mean"),
        load_true=("load_true", "mean"),
        total=("total", "mean"),
        truth=("truth", "mean"),
        total_no_premium=("total_no_premium", "mean"),
        mechanical=("mechanical", "mean"),
        perm_credited=("perm_credited", "mean"),
        substitution=("substitution", "mean"),
        residual=("residual", "mean"),
        perm_power=("perm_z", lambda s: float((s >= 1.645).mean())),
        perm_power_exact=("perm_p", lambda s: float((s <= 1.0 / (1 + N_PERM)).mean())),
        rule_power=("t_vs_rule", lambda s: float((s >= 1.645).mean())),
        ew_power=("t_vs_ew", lambda s: float((s >= 1.645).mean())),
    ).reset_index()
    summary["bias_perm_credited"] = summary["perm_credited"] - summary["truth"]
    summary["bias_residual"] = summary["residual"] - summary["truth"]
    summary.to_csv(OUT / tag, index=False)

    pd.set_option("display.width", 220, "display.max_columns", 40)
    cols = ["ic", "w_char", "premium", "days", "ic_realised", "rho_realised", "total", "truth",
            "perm_credited", "residual", "bias_perm_credited", "bias_residual",
            "perm_power", "rule_power"]
    print("\n" + summary[cols].round(3).to_string(index=False))
    print(f"\nwritten {OUT / tag}")


if __name__ == "__main__":
    main()
