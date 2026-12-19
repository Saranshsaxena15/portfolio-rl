"""PLACEBO CONTROL ON THE US REPLICATION.

Same design as `placebo_test.py`, applied to the frozen-parameter US
replication of `replicate_us_market.py`:

  * identical HRP backbone, tilt machinery, folds, costs (nothing re-tuned);
  * the real alpha scores are shuffled cross-sectionally within each date,
    which preserves the date-specific score distribution and destroys the
    stock-level score--return alignment;
  * N_PLACEBO randomised signals are pushed through the identical machinery.

Purpose: the Indian placebo reproduces a fixed fraction of the Sharpe change
from HRP to the tilted portfolio.  If the placebo share is a property of the
score-to-weight rule it should be similar in a second market; if it is an
interaction between the rule and the sample it need not be.  Reported:

  * pooled Sharpe partition (S_P - S_B, S_M - S_P), comparable to Table 8;
  * per-fold arithmetic attribution (mechanical / predictive gain),
    comparable to the fold-level attribution table.

Folds are independent, so they run in parallel processes.  Each fold uses
its own deterministic generator seeded from (BASE_SEED, fold index), so the
result is reproducible regardless of the number of workers.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

OUT_DIR = None  # set in main() after imports that need the package path
N_PLACEBO = 100
BASE_SEED = 20260802
TRADING_DAYS = 252


def _ann_arith(r: pd.Series) -> float:
    return float(r.dropna().mean() * TRADING_DAYS)


def run_fold(fold_index: int) -> dict:
    """Train once, backtest the real tilt, the backbone and N_PLACEBO placebos."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    from alpha_forecast import hrp_alpha_tilt_weights, train_predict_alpha
    from backtest_engine import run_backtest
    from benchmarks_modern import generate_classical_benchmark_weights
    from config import ExperimentConfig
    from metrics import compute_metrics
    from replicate_us_market import load_us_panel
    from walk_forward import make_walk_forward_folds

    cfg = ExperimentConfig()
    panel, _, _ = load_us_panel()
    idx = panel["returns"].index
    fold = make_walk_forward_folds(idx, cfg.folds)[fold_index]

    mask = (idx >= fold.train_start) & (idx <= fold.test_end)
    dates = idx[mask]
    seg_close, seg_returns = panel["close"].loc[dates], panel["returns"].loc[dates]
    seg_volume = panel["volume"].loc[dates]
    train_mask, _, test_mask = fold.masks(idx)
    train_idx, test_idx = idx[train_mask.values], idx[test_mask.values]

    hrp = generate_classical_benchmark_weights(seg_returns, cfg)["HRP"]
    alpha, _ = train_predict_alpha(seg_close, seg_returns, seg_volume, train_idx)

    real_w = hrp_alpha_tilt_weights(hrp, alpha, seg_returns, cfg)
    real_r = run_backtest("real", fold.fold_id, seg_returns, real_w, test_idx, cfg).returns
    hrp_r = run_backtest("hrp", fold.fold_id, seg_returns, hrp, test_idx, cfg).returns

    rng = np.random.default_rng([BASE_SEED, fold_index])
    av = alpha.values
    placebo_r = []
    for i in range(N_PLACEBO):
        perm = av.copy()
        for r in range(perm.shape[0]):
            perm[r] = perm[r][rng.permutation(perm.shape[1])]
        fake = pd.DataFrame(perm, index=alpha.index, columns=alpha.columns)
        w = hrp_alpha_tilt_weights(hrp, fake, seg_returns, cfg)
        placebo_r.append(run_backtest(f"placebo{i}", fold.fold_id, seg_returns, w, test_idx, cfg).returns)

    fold_placebo_arith = [_ann_arith(pr) for pr in placebo_r]
    p_mean = float(np.mean(fold_placebo_arith))
    real_a, hrp_a = _ann_arith(real_r), _ann_arith(hrp_r)
    row = {
        "Model": "MLP", "Fold": fold.fold_id,
        "Real_Sharpe": compute_metrics(real_r)["Sharpe"],
        "HRP_Sharpe": compute_metrics(hrp_r)["Sharpe"],
        "Real_Annual_Arithmetic": real_a,
        "HRP_Annual_Arithmetic": hrp_a,
        "Placebo_Annual_Arithmetic_Mean": p_mean,
        "Placebo_Annual_Arithmetic_SD": float(np.std(fold_placebo_arith, ddof=1)),
        "Mechanical_Gain": p_mean - hrp_a,
        "Predictive_Gain": real_a - p_mean,
        "Total_Gain": real_a - hrp_a,
    }
    print(f"  {fold.fold_id} done ({N_PLACEBO} placebos)  mech={100*(p_mean-hrp_a):+.2f}pp  pred={100*(real_a-p_mean):+.2f}pp", flush=True)
    return {"fold_index": fold_index, "real": real_r, "hrp": hrp_r, "placebo": placebo_r, "row": row}


def main() -> None:
    from config import TABLE_DIR, ExperimentConfig, ensure_dirs
    from metrics import compute_metrics
    from replicate_us_market import load_us_panel
    from walk_forward import make_walk_forward_folds

    ensure_dirs()
    out_dir = TABLE_DIR.parent / "q1_addendum" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = ExperimentConfig()
    panel, _, tickers = load_us_panel()
    idx = panel["returns"].index
    folds = make_walk_forward_folds(idx, cfg.folds)
    print(f"US universe: {len(tickers)} stocks, {len(idx)} days, {idx.min().date()}..{idx.max().date()}", flush=True)
    print(f"Folds: {[f.fold_id for f in folds]}  (running {len(folds)} folds in parallel)", flush=True)

    workers = min(len(folds), max(1, (os.cpu_count() or 2) - 2))
    with mp.get_context("spawn").Pool(workers) as pool:
        results = pool.map(run_fold, range(len(folds)))
    results.sort(key=lambda d: d["fold_index"])

    real = pd.concat([d["real"] for d in results]).sort_index()
    hrp_all = pd.concat([d["hrp"] for d in results]).sort_index()
    real_m, hrp_m = compute_metrics(real), compute_metrics(hrp_all)

    ps, pc = [], []
    for i in range(N_PLACEBO):
        m = compute_metrics(pd.concat([d["placebo"][i] for d in results]).sort_index())
        ps.append(m["Sharpe"]); pc.append(m["CAGR"])
    ps, pc = np.array(ps), np.array(pc)

    mech = float(ps.mean() - hrp_m["Sharpe"])
    total = float(real_m["Sharpe"] - hrp_m["Sharpe"])
    out = {
        "market": "US large-cap, frozen parameters",
        "n_days": int(len(real)),
        "real_sharpe": real_m["Sharpe"], "real_cagr": real_m["CAGR"],
        "hrp_baseline_sharpe": hrp_m["Sharpe"], "hrp_baseline_cagr": hrp_m["CAGR"],
        "placebo_n": N_PLACEBO, "base_seed": BASE_SEED,
        "placebo_sharpe_mean": float(ps.mean()), "placebo_sharpe_std": float(ps.std(ddof=1)),
        "placebo_sharpe_min": float(ps.min()), "placebo_sharpe_max": float(ps.max()),
        "placebo_sharpe_p5": float(np.percentile(ps, 5)), "placebo_sharpe_p95": float(np.percentile(ps, 95)),
        "placebo_cagr_mean": float(pc.mean()),
        "sharpe_change_total": total,
        "sharpe_change_placebo_component": mech,
        "sharpe_change_residual_component": total - mech,
        "placebo_share_of_sharpe_change": mech / total if total != 0 else float("nan"),
        "p_value_sharpe": float(np.mean(ps >= real_m["Sharpe"])),
        "p_value_cagr": float(np.mean(pc >= real_m["CAGR"])),
        "real_percentile_vs_placebo": float(100.0 * np.mean(ps < real_m["Sharpe"])),
    }
    (out_dir / "placebo_test_us.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame({"placebo_sharpe": ps, "placebo_cagr": pc}).to_csv(out_dir / "placebo_draws_us.csv", index=False)
    pd.DataFrame([d["row"] for d in results]).to_csv(out_dir / "attribution_100perm_us.csv", index=False)

    print("\n=== US PLACEBO RESULT ===", flush=True)
    print(f" real Sharpe {real_m['Sharpe']:.4f}  HRP {hrp_m['Sharpe']:.4f}  placebo mean {ps.mean():.4f} +- {ps.std(ddof=1):.4f}")
    print(f" Sharpe change {total:+.4f} = placebo {mech:+.4f} + residual {total-mech:+.4f}  (placebo share {out['placebo_share_of_sharpe_change']:.2%})")
    print(f" p(Sharpe) {out['p_value_sharpe']:.3f}  p(CAGR) {out['p_value_cagr']:.3f}", flush=True)


if __name__ == "__main__":
    main()
