"""Head-to-head: this paper's controls against a Shapley decision-value
attribution, on the synthetic worlds where the truth is known.

The closest prior framework attributes downstream decision value to information
sources with a cooperative game. Here the players are the learned score s and the
observable characteristic c, and the payoff of a coalition is the pipeline's
annualised excess over equal weighting when driven by the information in that
coalition:

    v(empty) = 0                      the no-signal arm is the benchmark itself
    v({s})   = the strategy
    v({c})   = the characteristic rule, i.e. the substitution arm
    v({s,c}) = the same machinery driven by the standardised average of both

With two players the Shapley value of the score is
    phi_s = 1/2 [v({s}) - v(empty)] + 1/2 [v({s,c}) - v({c})].

Ground truth per world: in A the score deserves the whole excess and the
characteristic none; in B the characteristic deserves it and the score none; in
C neither deserves anything.

What we report, per world and across replications: the credited score
contribution under each method, its bias against the truth, and the rejection
rate. Nothing here is tuned -- the worlds are the ones already in the paper.
"""
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import positive_control as PC   # noqa: E402

REPS = int(os.environ.get("DVA_REPS", "40"))
OUT = HERE / "results" / "dva_comparison.json"
TRADING_DAYS = 252.0


def ann_excess_pct(r_strategy, r_bench):
    d = (r_strategy - r_bench).dropna()
    return 100.0 * d.mean() * TRADING_DAYS


def one_rep(args):
    world, rep = args
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from alpha_forecast import hrp_alpha_tilt_weights
    from backtest_engine import run_backtest
    from stat_tests import newey_west_ttest

    cfg = PC.ExperimentConfig()
    seed = PC.SEED + 1000 * rep
    dates, cols, sigma, base, resid, rng = PC.simulate_market(seed)
    rets, scores = PC.build_world(world, dates, cols, sigma, base, resid, rng)
    test_idx = rets.index[500:]
    ew = pd.DataFrame(1.0 / PC.N_ASSETS, index=rets.index, columns=cols)

    def bt(name, w):
        return run_backtest(name, f"{world}{rep}", rets, w, test_idx, cfg).returns

    # the observable characteristic, exactly as the paper's substitution control uses it
    vol63 = rets.rolling(63, min_periods=30).std()
    c_scores = (vol63.rank(axis=1, pct=True).sub(0.5).fillna(0.0)
                .ewm(alpha=0.25, adjust=False).mean())

    # the grand coalition: both information sources, standardised and averaged
    def z(df):
        sd = df.stack().std()
        return df / (sd if sd and np.isfinite(sd) else 1.0)
    both = z(scores).add(z(c_scores)).div(2.0)

    r_ew = bt("EW", ew)
    r_s = bt("S", hrp_alpha_tilt_weights(ew, scores, rets, cfg))
    r_c = bt("C", hrp_alpha_tilt_weights(ew, c_scores, rets, cfg))
    r_sc = bt("SC", hrp_alpha_tilt_weights(ew, both, rets, cfg))

    v_s = ann_excess_pct(r_s, r_ew)
    v_c = ann_excess_pct(r_c, r_ew)
    v_sc = ann_excess_pct(r_sc, r_ew)

    # --- Shapley over {s, c}; v(empty) = 0 by construction
    phi_s = 0.5 * v_s + 0.5 * (v_sc - v_c)
    phi_c = 0.5 * v_c + 0.5 * (v_sc - v_s)

    # --- this paper's substitution control: the strategy's increment over the rule
    nw = newey_west_ttest((r_s - r_c).dropna())
    subst_resid = ann_excess_pct(r_s, r_c)
    subst_t = float(nw["t"])

    # --- the exposure measurement that step 4 of the protocol requires
    act = hrp_alpha_tilt_weights(ew, scores, rets, cfg).sub(1.0 / PC.N_ASSETS)
    vr = vol63.rank(axis=1, pct=True).sub(0.5)
    common = act.index.intersection(vr.index)
    expo = float(np.nanmean([
        np.corrcoef(act.loc[d].values, vr.loc[d].values)[0, 1]
        for d in common[-250:]
        if np.isfinite(act.loc[d].values).all() and np.isfinite(vr.loc[d].values).all()
    ]))

    truth = {"A": v_s, "B": 0.0, "C": 0.0}[world]   # in A the score earns it all
    return dict(world=world, rep=rep, v_s=v_s, v_c=v_c, v_sc=v_sc,
                shapley_score=phi_s, shapley_char=phi_c,
                subst_resid=subst_resid, subst_t=subst_t,
                exposure=expo, truth=truth)


def main():
    import multiprocessing as mp
    jobs = [(w, r) for w in ("A", "B", "C") for r in range(REPS)]
    with mp.Pool(min(mp.cpu_count(), 6)) as pool:
        rows = pool.map(one_rep, jobs)
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)

    summary = {}
    print(f"\n{'world':<7}{'truth':>8}{'Shapley':>10}{'bias':>8}"
          f"{'Subst':>9}{'bias':>8}{'Sub rej':>9}{'expo':>7}")
    for w, g in df.groupby("world"):
        truth = g["truth"].mean()
        sh, su = g["shapley_score"].mean(), g["subst_resid"].mean()
        rej = float((g["subst_t"] > 1.645).mean())
        summary[w] = dict(
            n=len(g), truth=truth,
            shapley_score=sh, shapley_bias=sh - truth,
            shapley_sd=g["shapley_score"].std(),
            subst_resid=su, subst_bias=su - truth,
            subst_reject_rate=rej, exposure=g["exposure"].mean(),
            v_s=g["v_s"].mean(), v_c=g["v_c"].mean(), v_sc=g["v_sc"].mean())
        print(f"{w:<7}{truth:>8.2f}{sh:>10.2f}{sh - truth:>8.2f}"
              f"{su:>9.2f}{su - truth:>8.2f}{rej:>9.0%}{g['exposure'].mean():>7.2f}")

    OUT.write_text(json.dumps({"reps": REPS, "worlds": summary}, indent=2), encoding="utf-8")
    df.to_csv(OUT.with_suffix(".csv"), index=False)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
