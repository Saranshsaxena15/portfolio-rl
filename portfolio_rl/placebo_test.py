"""REFEREE-GRADE PLACEBO TEST.

The question no test so far has answered:

  Is the outperformance actually caused by the ALPHA SIGNAL, or is it an
  artifact of the TILTING MECHANISM itself?

`hrp_alpha_tilt_weights` multiplies HRP weights by exp(lambda * z(alpha)) and
caps at 16%. That transformation is NOT neutral even for a meaningless
signal: it concentrates the portfolio, changes the effective weighting
scheme, and can systematically tilt toward higher-volatility or smaller
names. If a RANDOM signal pushed through the same machinery produces the
same Sharpe, then the "alpha" is decorative and the paper's central claim
collapses.

Test: hold the HRP backbone and the tilt machinery EXACTLY as published,
replace the real alpha scores with N random signals produced by shuffling
the real alpha cross-sectionally within each date (this preserves the
signal's marginal distribution and autocorrelation structure while
destroying its relationship to future returns), and compare the real
strategy's Sharpe to the resulting null distribution.

A credible result requires the real alpha to sit in the extreme right tail.
If it sits mid-distribution, the finding is mechanical, not predictive.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alpha_forecast import hrp_alpha_tilt_weights, train_predict_alpha
from backtest_engine import run_backtest
from benchmarks_modern import generate_classical_benchmark_weights
from config import ExperimentConfig, TABLE_DIR, ensure_dirs
from data_pipeline import build_panel, default_universe, load_price_data
from metrics import compute_metrics
from walk_forward import make_walk_forward_folds

OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "tables"
PLOT_OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "plots"
N_PLACEBO = 100


def main() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = ExperimentConfig()
    tickers = default_universe(None)
    raw = load_price_data(tickers, cfg, allow_download=False)
    tickers = [t for t in tickers if t in raw]
    panel = build_panel({t: raw[t] for t in tickers})
    folds = make_walk_forward_folds(panel["returns"].index, cfg.folds)

    rng = np.random.default_rng(20260802)
    real_pieces, hrp_pieces = [], []
    placebo_pieces = {i: [] for i in range(N_PLACEBO)}

    for fold in folds:
        idx = panel["returns"].index
        mask = (idx >= fold.train_start) & (idx <= fold.test_end)
        dates = idx[mask]
        seg_close, seg_returns = panel["close"].loc[dates], panel["returns"].loc[dates]
        seg_volume = panel["volume"].loc[dates]
        train_mask, _, test_mask = fold.masks(panel["returns"].index)
        train_idx = panel["returns"].index[train_mask.values]
        test_idx = panel["returns"].index[test_mask.values]

        hrp = generate_classical_benchmark_weights(seg_returns, cfg)["HRP"]
        alpha, _ = train_predict_alpha(seg_close, seg_returns, seg_volume, train_idx)

        real_w = hrp_alpha_tilt_weights(hrp, alpha, seg_returns, cfg)
        real_pieces.append(run_backtest("real", fold.fold_id, seg_returns, real_w, test_idx, cfg).returns)
        hrp_pieces.append(run_backtest("hrp", fold.fold_id, seg_returns, hrp, test_idx, cfg).returns)

        av = alpha.values
        for i in range(N_PLACEBO):
            perm = av.copy()
            for r in range(perm.shape[0]):
                perm[r] = perm[r][rng.permutation(perm.shape[1])]
            fake = pd.DataFrame(perm, index=alpha.index, columns=alpha.columns)
            w = hrp_alpha_tilt_weights(hrp, fake, seg_returns, cfg)
            placebo_pieces[i].append(run_backtest(f"placebo{i}", fold.fold_id, seg_returns, w, test_idx, cfg).returns)
        print(f"  {fold.fold_id} done ({N_PLACEBO} placebos)")

    real = pd.concat(real_pieces).sort_index()
    hrp_r = pd.concat(hrp_pieces).sort_index()
    real_m = compute_metrics(real)
    hrp_m = compute_metrics(hrp_r)

    placebo_sharpes, placebo_cagrs = [], []
    for i in range(N_PLACEBO):
        s = pd.concat(placebo_pieces[i]).sort_index()
        m = compute_metrics(s)
        placebo_sharpes.append(m["Sharpe"])
        placebo_cagrs.append(m["CAGR"])
    ps = np.array(placebo_sharpes)
    pc = np.array(placebo_cagrs)

    p_sharpe = float(np.mean(ps >= real_m["Sharpe"]))
    p_cagr = float(np.mean(pc >= real_m["CAGR"]))
    pct = float(100.0 * np.mean(ps < real_m["Sharpe"]))

    out = {
        "real_sharpe": real_m["Sharpe"], "real_cagr": real_m["CAGR"],
        "hrp_baseline_sharpe": hrp_m["Sharpe"], "hrp_baseline_cagr": hrp_m["CAGR"],
        "placebo_n": N_PLACEBO,
        "placebo_sharpe_mean": float(ps.mean()), "placebo_sharpe_std": float(ps.std(ddof=1)),
        "placebo_sharpe_min": float(ps.min()), "placebo_sharpe_max": float(ps.max()),
        "placebo_sharpe_p5": float(np.percentile(ps, 5)), "placebo_sharpe_p95": float(np.percentile(ps, 95)),
        "placebo_cagr_mean": float(pc.mean()),
        "p_value_sharpe": p_sharpe, "p_value_cagr": p_cagr,
        "real_percentile_vs_placebo": pct,
        "verdict": ("ALPHA IS INFORMATIVE (real signal in right tail, p<0.05)" if p_sharpe < 0.05
                    else "INCONCLUSIVE/MECHANICAL (real signal not distinguishable from random)"),
    }
    (OUT_DIR / "placebo_test.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame({"placebo_sharpe": ps, "placebo_cagr": pc}).to_csv(OUT_DIR / "placebo_draws.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.hist(ps, bins=28, color="#bdbdbd", edgecolor="white", label=f"Random alpha through same tilt machinery (n={N_PLACEBO})")
    ax.axvline(real_m["Sharpe"], color="#d62728", lw=2.6, label=f"Real alpha signal ({real_m['Sharpe']:.3f})")
    ax.axvline(hrp_m["Sharpe"], color="#1f77b4", lw=2.0, ls="--", label=f"HRP, no tilt ({hrp_m['Sharpe']:.3f})")
    ax.axvline(ps.mean(), color="black", lw=1.4, ls=":", label=f"Placebo mean ({ps.mean():.3f})")
    ax.set_xlabel("Sharpe ratio, 2020-2025 walk-forward, net of costs")
    ax.set_ylabel("Frequency")
    ax.set_title(f"PLACEBO TEST — is the edge from the SIGNAL or the MACHINERY?\np = {p_sharpe:.3f}  (real alpha beats {pct:.0f}% of random signals)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_OUT_DIR / "placebo_test.png", dpi=180)
    plt.close()

    print("\n=== PLACEBO TEST RESULT ===")
    print(f" real alpha Sharpe      : {real_m['Sharpe']:.4f}   CAGR {real_m['CAGR']*100:.2f}%")
    print(f" HRP no-tilt baseline   : {hrp_m['Sharpe']:.4f}   CAGR {hrp_m['CAGR']*100:.2f}%")
    print(f" placebo mean +- sd     : {ps.mean():.4f} +- {ps.std(ddof=1):.4f}  [min {ps.min():.4f}, max {ps.max():.4f}]")
    print(f" placebo 5-95 pctile    : [{np.percentile(ps,5):.4f}, {np.percentile(ps,95):.4f}]")
    print(f" p-value (Sharpe)       : {p_sharpe:.4f}")
    print(f" p-value (CAGR)         : {p_cagr:.4f}")
    print(f" VERDICT: {out['verdict']}")


if __name__ == "__main__":
    main()
