"""The same attribution question when the decision map is a genuine optimiser.

Referee point: the paper invokes predict-then-optimise but every decision rule in it
is a heuristic tilt, so the generality claim is asserted rather than shown. Here the
map is the solution of a capacity-constrained multi-product newsvendor, solved to
optimality at every date.

Setting.  N products share a fixed capacity C each period. Product i has unit margin
p_i, unit cost c, and demand

    D_{t,i} = max(0, mu_i (1 + gamma a_i) + beta sigma_i s_{t,i} + eps_{t,i}),

where a_i is a standardised observable product attribute, gamma the premium it earns,
s_{t,i} the forecast score and eps ~ N(0, sigma_i^2). The planner holds a stale level
estimate muhat_i that ignores a entirely, and forms predicted means

    m_{t,i} = muhat_i + kappa sigma_i s_{t,i}.

Decision map.  Given m, the planner solves

    max_q  sum_i [ p_i E min(q_i, D_i) - c q_i ]   s.t.  sum_i q_i = C,  q >= 0,

with D_i ~ N(m_{t,i}, sigma_i^2). This is a concave program; its Lagrangian first-order
condition is p_i (1 - F_i(q_i)) = c + lambda, so

    q_i(lambda) = m_{t,i} + sigma_i * Phi^{-1}(1 - (c + lambda)/p_i)   if c + lambda < p_i,
    q_i(lambda) = 0                                                     otherwise,

and lambda is found by bisection on the capacity constraint. The map is a genuine
argmin: it is nonlinear in the forecast, piecewise (products drop out as the multiplier
rises above their margin), and permutation-equivariant, since relabelling the products
relabels the solution.

Worlds.  A: attribute unrewarded (gamma = 0), forecast informative. B: attribute
rewarded, forecast an uninformative proxy for it. C: both. D: attribute rewarded, the
forecast informative and uncorrelated with it.

Controls.  Marginal permutation; conditional randomisation on the attribute (regress
the score on a within each period, permute residuals, restore fitted values);
characteristic substitution (the score replaced by the attribute's standardised rank);
and the no-signal arm (s = 0), which is the planner's optimiser with no forecast.

Writes: results/fair_oos/newsvendor_opt/newsvendor_optimiser.json
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd
from scipy.stats import norm

from config import DATA_DIR

OUT = DATA_DIR.parent / "results" / "fair_oos" / "newsvendor_opt"

N, T = 20, 300
REPS, PERMS = 100, 40
COST = 0.5
SD_LOG_MARGIN = 0.35
REL_SIGMA = 0.35
GAMMA = 0.25            # premium the attribute earns on the demand level
BETA = 0.5              # demand loading on an informative score
KAPPA = 0.5             # how strongly the planner moves the predicted mean per unit score
PROXY_RHO = 0.8
CAP_FRAC = 0.85         # capacity as a fraction of mean total demand
SEED = 20261008


def solve(m: np.ndarray, sigma: np.ndarray, p: np.ndarray, C: float,
          iters: int = 60) -> np.ndarray:
    """Capacity-constrained newsvendor optimum for every period at once.

    m is (T, N) predicted means; the multiplier is solved per period by bisection.
    """
    lo = np.full(m.shape[0], -p.max())
    hi = np.full(m.shape[0], p.max())

    def total(lam):
        crit = 1.0 - (COST + lam[:, None]) / p[None, :]
        q = m + sigma[None, :] * norm.ppf(np.clip(crit, 1e-9, 1 - 1e-9))
        return np.maximum(q, 0.0) * (crit > 0)

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        s = total(mid).sum(axis=1)
        too_much = s > C
        lo = np.where(too_much, mid, lo)
        hi = np.where(too_much, hi, mid)
    q = total(0.5 * (lo + hi))
    # numerical renormalisation so the capacity binds exactly
    tot = q.sum(axis=1, keepdims=True)
    return q * (C / np.maximum(tot, 1e-12))


def profit(q: np.ndarray, D: np.ndarray, p: np.ndarray) -> float:
    return float((p[None, :] * np.minimum(q, D) - COST * q).sum(axis=1).mean())


def zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + 1e-12)


def one_rep(args) -> dict:
    world, rep = args
    gamma = 0.0 if world == "A" else GAMMA
    beta = 0.0 if world == "B" else BETA
    proxy = world in ("B", "C")

    rng = np.random.default_rng([SEED, ord(world), rep])
    mu = rng.uniform(50, 150, N)
    sigma = REL_SIGMA * mu
    p = np.clip(np.exp(rng.normal(0.0, SD_LOG_MARGIN, N)), 0.60, 3.0) + COST
    a = zscore(rng.normal(0.0, 1.0, N))
    az = np.tile(a, (T, 1))

    noise = rng.standard_normal((T, N))
    s = PROXY_RHO * az + np.sqrt(1.0 - PROXY_RHO ** 2) * noise if proxy else noise
    eps = rng.standard_normal((T, N)) * sigma
    D = np.maximum(0.0, mu * (1.0 + gamma * a) + beta * sigma * s + eps)

    muhat = mu                                   # stale: ignores the attribute
    C = CAP_FRAC * float(D.mean(axis=0).sum())   # capacity is scarce, so the constraint binds

    def run(score):
        m = muhat[None, :] + KAPPA * sigma[None, :] * zscore(score)
        return solve(m, sigma, p, C)

    q_m = run(s)
    q_0 = solve(np.tile(muhat, (T, 1)), sigma, p, C)       # no signal
    q_c = run(az)                                          # substitution
    pi_m, pi_0, pi_c = (profit(q, D, p) for q in (q_m, q_0, q_c))

    # marginal permutation and conditional randomisation
    marg = np.empty(PERMS)
    cond = np.empty(PERMS)
    X = np.column_stack([np.ones(N), a])
    beta_hat = np.linalg.lstsq(X, s.T, rcond=None)[0]       # (2, T)
    fitted = (X @ beta_hat).T
    resid = s - fitted
    for k in range(PERMS):
        order = rng.permuted(np.tile(np.arange(N), (T, 1)), axis=1)
        marg[k] = profit(run(np.take_along_axis(s, order, axis=1)), D, p)
        cond[k] = profit(run(fitted + np.take_along_axis(resid, order, axis=1)), D, p)

    scale = 100.0 / pi_0
    act = q_m - q_0
    expo = float(np.mean([np.corrcoef(act[t], a)[0, 1] for t in range(T)
                          if act[t].std() > 1e-12]))
    return dict(
        world=world, rep=rep,
        total=(pi_m - pi_0) * scale,
        perm_credited=(pi_m - marg.mean()) * scale,
        mechanical=(marg.mean() - pi_0) * scale,
        cond_credited=(pi_m - cond.mean()) * scale,
        substitution=(pi_c - pi_0) * scale,
        residual=(pi_m - pi_c) * scale,
        perm_p=(1 + int((marg >= pi_m).sum())) / (1 + PERMS),
        cond_p=(1 + int((cond >= pi_m).sum())) / (1 + PERMS),
        exposure=expo,
        capacity_binding=float(np.mean((q_m > 0).sum(axis=1) < N)),
    )


def main() -> None:
    jobs = [(w, r) for w in ("A", "B", "C", "D") for r in range(REPS)]
    workers = max(1, (os.cpu_count() or 2) - 1)
    print(f"{len(jobs)} replications on {workers} workers", flush=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(one_rep, jobs)

    df = pd.DataFrame(rows)
    g = df.groupby("world")
    cols = ["total", "perm_credited", "mechanical", "cond_credited",
            "substitution", "residual", "exposure", "capacity_binding"]
    summary = {}
    for w, sub in g:
        d = {c: float(sub[c].mean()) for c in cols}
        d.update({c + "_se": float(sub[c].std(ddof=1) / np.sqrt(len(sub))) for c in cols})
        d["perm_reject_05"] = float((sub["perm_p"] <= 0.05).mean())
        d["cond_reject_05"] = float((sub["cond_p"] <= 0.05).mean())
        d["n"] = int(len(sub))
        summary[w] = d

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "newsvendor_optimiser_draws.csv", index=False)
    (OUT / "newsvendor_optimiser.json").write_text(
        json.dumps({"settings": dict(N=N, T=T, REPS=REPS, PERMS=PERMS, COST=COST,
                                     GAMMA=GAMMA, BETA=BETA, KAPPA=KAPPA,
                                     PROXY_RHO=PROXY_RHO, SEED=SEED),
                    "worlds": summary}, indent=2), encoding="utf-8")

    print(f"\n{'world':<6}{'total':>8}{'perm cr':>9}{'mech':>8}{'cond cr':>9}"
          f"{'subst':>8}{'resid':>8}{'expo':>7}{'perm rej':>10}{'cond rej':>10}")
    for w in ("A", "B", "C", "D"):
        d = summary[w]
        print(f"{w:<6}{d['total']:>8.2f}{d['perm_credited']:>9.2f}{d['mechanical']:>8.2f}"
              f"{d['cond_credited']:>9.2f}{d['substitution']:>8.2f}{d['residual']:>8.2f}"
              f"{d['exposure']:>7.2f}{d['perm_reject_05']:>10.0%}{d['cond_reject_05']:>10.0%}")
    print(f"\nwritten {OUT / 'newsvendor_optimiser.json'}")


if __name__ == "__main__":
    main()
