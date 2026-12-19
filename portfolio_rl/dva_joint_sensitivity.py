"""Does the Shapley result depend on how the joint coalition is formed?

The two-player game needs a value for v({s,c}), and the rule accepts a single
score, so the two sources have to be combined. A standardised average is one
choice and it does not preserve both inputs' rankings when they disagree. This
runs four defensible constructions on the same worlds and reports whether the
World B finding survives all of them.

  zavg   standardised average of the two score surfaces (the original)
  rank   average of the within-date percentile ranks, re-centred
  blend  50/50 blend of the two arms' WEIGHTS rather than their scores, i.e.
         a planner who runs both pipelines and splits capital between them
  pc1    first principal component of the two standardised surfaces, per date

Reported: the Shapley credit to the score under each, against the same
incremental-prediction truth.
"""
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import positive_control as PC   # noqa: E402

REPS = int(os.environ.get("DVA_REPS", "40"))
OUT = HERE / "results" / "dva_joint_sensitivity.json"
TRADING_DAYS = 252.0
VARIANTS = ("zavg", "rank", "blend", "pc1")


def ann(a, b):
    return 100.0 * (a - b).dropna().mean() * TRADING_DAYS


def zz(df):
    sd = df.stack().std()
    return df / (sd if sd and np.isfinite(sd) else 1.0)


def rank_centre(df):
    return df.rank(axis=1, pct=True).sub(0.5)


def pc1_combine(a, b):
    """Per-date first principal component of the two standardised surfaces."""
    A, B = zz(a).values, zz(b).values
    out = np.full_like(A, np.nan)
    for i in range(A.shape[0]):
        x, y = A[i], B[i]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 5:
            out[i][ok] = x[ok]
            continue
        M = np.column_stack([x[ok] - x[ok].mean(), y[ok] - y[ok].mean()])
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        w = Vt[0]
        if w.sum() < 0:          # orient so both inputs load positively
            w = -w
        out[i][ok] = M @ w
    return pd.DataFrame(out, index=a.index, columns=a.columns)


def one_rep(args):
    world, rep = args
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from alpha_forecast import hrp_alpha_tilt_weights
    from backtest_engine import run_backtest

    cfg = PC.ExperimentConfig()
    seed = PC.SEED + 1000 * rep
    dates, cols, sigma, base, resid, rng = PC.simulate_market(seed)
    rets, scores = PC.build_world(world, dates, cols, sigma, base, resid, rng)
    test_idx = rets.index[500:]
    ew = pd.DataFrame(1.0 / PC.N_ASSETS, index=rets.index, columns=cols)

    def bt(name, w):
        return run_backtest(name, f"{world}{rep}", rets, w, test_idx, cfg).returns

    vol63 = rets.rolling(63, min_periods=30).std()
    c_scores = (vol63.rank(axis=1, pct=True).sub(0.5).fillna(0.0)
                .ewm(alpha=0.25, adjust=False).mean())

    w_s = hrp_alpha_tilt_weights(ew, scores, rets, cfg)
    w_c = hrp_alpha_tilt_weights(ew, c_scores, rets, cfg)
    r_ew, r_s, r_c = bt("EW", ew), bt("S", w_s), bt("C", w_c)
    v_s, v_c = ann(r_s, r_ew), ann(r_c, r_ew)

    joints = {
        "zavg": lambda: hrp_alpha_tilt_weights(
            ew, zz(scores).add(zz(c_scores)).div(2.0), rets, cfg),
        "rank": lambda: hrp_alpha_tilt_weights(
            ew, rank_centre(scores).add(rank_centre(c_scores)).div(2.0), rets, cfg),
        "blend": lambda: w_s.mul(0.5).add(w_c.mul(0.5)),
        "pc1": lambda: hrp_alpha_tilt_weights(ew, pc1_combine(scores, c_scores), rets, cfg),
    }

    row = {"world": world, "rep": rep, "v_s": v_s, "v_c": v_c,
           "truth": {"A": v_s, "B": 0.0, "C": 0.0}[world]}
    for name, mk in joints.items():
        v_sc = ann(bt(f"SC_{name}", mk()), r_ew)
        row[f"v_sc_{name}"] = v_sc
        row[f"phi_{name}"] = 0.5 * v_s + 0.5 * (v_sc - v_c)
    return row


def main():
    import multiprocessing as mp
    jobs = [(w, r) for w in ("A", "B", "C") for r in range(REPS)]
    with mp.Pool(min(mp.cpu_count(), 6)) as pool:
        rows = pool.map(one_rep, jobs)
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT.with_suffix(".csv"), index=False)

    summary = {}
    hdr = f"{'world':<6}{'truth':>8}" + "".join(f"{v:>10}" for v in VARIANTS)
    print("\nShapley credit to the score, by joint-coalition construction")
    print(hdr)
    for w, g in df.groupby("world"):
        truth = g["truth"].mean()
        summary[w] = {"truth": truth, "n": len(g),
                      "v_s": g["v_s"].mean(), "v_c": g["v_c"].mean()}
        line = f"{w:<6}{truth:>8.2f}"
        for v in VARIANTS:
            phi = g[f"phi_{v}"].mean()
            summary[w][f"phi_{v}"] = phi
            summary[w][f"bias_{v}"] = phi - truth
            summary[w][f"v_sc_{v}"] = g[f"v_sc_{v}"].mean()
            line += f"{phi:>10.2f}"
        print(line)
    print("\nbias against the truth")
    print(hdr)
    for w in ("A", "B", "C"):
        line = f"{w:<6}{summary[w]['truth']:>8.2f}"
        for v in VARIANTS:
            line += f"{summary[w][f'bias_{v}']:>10.2f}"
        print(line)

    OUT.write_text(json.dumps({"reps": REPS, "variants": list(VARIANTS),
                               "worlds": summary}, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
