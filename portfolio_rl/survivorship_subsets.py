"""SURVIVORSHIP SENSITIVITY: RANDOM LEAVE-k-OUT UNIVERSES (India).

The primary universe is static, so every strategy's level is exposed to
survivorship.  The single-name test removes the most distressed constituent.
This script removes k randomly chosen names at a time, re-estimates HRP and
retrains the ranker on the reduced universe, and re-runs the raw HRP,
frictions-only, tilted and equal-weight portfolios through the same
walk-forward.  It reports the distribution of the relative comparisons
across subsets.  Every model decision is made on the reduced universe; the
test folds are unchanged.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

N_SUBSETS = 20
K_DROP = 5
BASE_SEED = 20260913
TRADING_DAYS = 252


def run_job(args):
    subset_id, fold_index = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    from alpha_forecast import hrp_alpha_tilt_weights, train_predict_alpha
    from backtest_engine import run_backtest
    from benchmarks_modern import _hrp, _rolling_strategy
    from config import ExperimentConfig
    from data_pipeline import build_panel, default_universe, load_price_data
    from walk_forward import make_walk_forward_folds

    cfg = ExperimentConfig()
    tickers = default_universe(None)
    raw = load_price_data(tickers, cfg, allow_download=False)
    tickers = [t for t in tickers if t in raw]
    rng = np.random.default_rng([BASE_SEED, subset_id])
    dropped = sorted(rng.choice(tickers, size=K_DROP, replace=False).tolist())
    keep = [t for t in tickers if t not in dropped]
    panel = build_panel({t: raw[t] for t in keep})
    idx = panel["returns"].index
    fold = make_walk_forward_folds(idx, cfg.folds)[fold_index]

    mask = (idx >= fold.train_start) & (idx <= fold.test_end)
    dates = idx[mask]
    seg_close, seg_returns = panel["close"].loc[dates], panel["returns"].loc[dates]
    seg_volume = panel["volume"].loc[dates]
    train_mask, _, test_mask = fold.masks(idx)
    train_idx, test_idx = idx[train_mask.values], idx[test_mask.values]

    hrp = _rolling_strategy(seg_returns, cfg, _hrp)
    alpha, _ = train_predict_alpha(seg_close, seg_returns, seg_volume, train_idx)
    zeros = pd.DataFrame(0.0, index=seg_returns.index, columns=seg_returns.columns)
    ew = pd.DataFrame(1.0 / seg_returns.shape[1], index=seg_returns.index, columns=seg_returns.columns)
    arms = {
        "hrp_raw": hrp,
        "frictions_only": hrp_alpha_tilt_weights(hrp, zeros, seg_returns, cfg, tilt_strength=0.0),
        "model": hrp_alpha_tilt_weights(hrp, alpha, seg_returns, cfg),
        "equal_weight": ew,
    }
    out = {k: run_backtest(k, fold.fold_id, seg_returns, w, test_idx, cfg).returns for k, w in arms.items()}
    print(f"  subset {subset_id:2d} {fold.fold_id} done (dropped {','.join(d.replace('.NS','') for d in dropped)})", flush=True)
    return {"subset": subset_id, "fold_index": fold_index, "dropped": dropped, "returns": out}


def main():
    from config import TABLE_DIR, ensure_dirs
    from metrics import compute_metrics
    from stat_tests import newey_west_ttest
    ensure_dirs()
    out_dir = TABLE_DIR.parent / "q1_addendum" / "tables"
    jobs = [(s, f) for s in range(N_SUBSETS) for f in range(6)]
    workers = max(1, (os.cpu_count() or 2) - 2)
    print(f"{len(jobs)} jobs on {workers} workers", flush=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(run_job, jobs)

    rows = []
    for s in range(N_SUBSETS):
        parts = sorted([r for r in res if r["subset"] == s], key=lambda r: r["fold_index"])
        pooled = {k: pd.concat([p["returns"][k] for p in parts]).sort_index() for k in parts[0]["returns"]}
        sh = {k: compute_metrics(v)["Sharpe"] for k, v in pooled.items()}
        nw_fo = newey_west_ttest(pooled["model"] - pooled["frictions_only"])
        nw_raw = newey_west_ttest(pooled["model"] - pooled["hrp_raw"])
        nw_ew = newey_west_ttest(pooled["model"] - pooled["equal_weight"])
        rows.append({
            "subset": s, "dropped": ";".join(parts[0]["dropped"]),
            "sharpe_model": sh["model"], "sharpe_hrp_raw": sh["hrp_raw"],
            "sharpe_frictions_only": sh["frictions_only"], "sharpe_equal_weight": sh["equal_weight"],
            "d_sharpe_model_vs_raw": sh["model"] - sh["hrp_raw"],
            "d_sharpe_model_vs_frictions_only": sh["model"] - sh["frictions_only"],
            "d_sharpe_model_vs_equal_weight": sh["model"] - sh["equal_weight"],
            "excess_vs_raw_pct_pa": 100 * nw_raw["mean"] * TRADING_DAYS, "t_vs_raw": nw_raw["t"],
            "excess_vs_frictions_only_pct_pa": 100 * nw_fo["mean"] * TRADING_DAYS, "t_vs_frictions_only": nw_fo["t"],
            "excess_vs_equal_weight_pct_pa": 100 * nw_ew["mean"] * TRADING_DAYS, "t_vs_equal_weight": nw_ew["t"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "survivorship_subsets.csv", index=False)
    summ = {c: {"mean": float(df[c].mean()), "min": float(df[c].min()), "max": float(df[c].max()),
                "share_positive": float((df[c] > 0).mean())}
            for c in df.columns if c.startswith(("sharpe_", "d_sharpe", "excess", "t_vs"))}
    summ["n_subsets"] = N_SUBSETS; summ["k_dropped"] = K_DROP; summ["base_seed"] = BASE_SEED
    (out_dir / "survivorship_subsets.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print("\n=== leave-%d-out over %d random subsets (India, pooled 2020-2025) ===" % (K_DROP, N_SUBSETS))
    for c in ["sharpe_model", "sharpe_hrp_raw", "sharpe_frictions_only", "sharpe_equal_weight",
              "d_sharpe_model_vs_raw", "d_sharpe_model_vs_frictions_only", "d_sharpe_model_vs_equal_weight",
              "t_vs_raw", "t_vs_frictions_only", "t_vs_equal_weight"]:
        x = summ[c]; print(f"  {c:36s} mean {x['mean']:+.3f}  range [{x['min']:+.3f}, {x['max']:+.3f}]  >0: {x['share_positive']:.0%}")
    print("written:", out_dir / "survivorship_subsets.csv")


if __name__ == "__main__":
    main()
