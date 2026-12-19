"""OUT-OF-SAMPLE REPLICATION IN A SECOND MARKET (US large-cap).

=== PRE-REGISTRATION (declared before any US result was computed) ===

Hypothesis (single, directional):
    `HRP Alpha Tilt`, constructed with parameters IDENTICAL to those used in
    the Indian study, earns a positive mean daily excess return over the
    US large-cap benchmark (S&P 500) over 2020-2025.

FROZEN — nothing is re-tuned for this market:
    - alpha model : train_predict_alpha, default AlphaModelConfig
    - tilt        : hrp_alpha_tilt_weights, default parameters
    - folds       : make_walk_forward_folds, same WalkForwardConfig
    - costs       : same 11 bps total proportional
    - benchmark   : ^GSPC (price index) and SPY (dividend-reinvesting ETF,
                    the total-return analogue of the NIFTYBEES proxy)

A failed replication is a legitimate and publishable outcome: it would show
the edge is market-specific. It will be reported as such, not iterated away.
Only ONE configuration is run. No search.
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
from config import ExperimentConfig, PACKAGE_DIR, TABLE_DIR, ensure_dirs
from data_pipeline import build_panel, clean_ohlcv
from metrics import compute_metrics
from stat_tests import newey_west_ttest, paired_block_bootstrap
from walk_forward import make_walk_forward_folds

US_DIR = PACKAGE_DIR / "data" / "us_market"
OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "tables"
PLOT_OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "plots"
BENCH_FILES = {"S&P 500 (price)": "_GSPC.csv", "S&P 500 (SPY, total return)": "SPY.csv"}


def load_us_panel():
    data = {}
    for p in sorted(US_DIR.glob("*.csv")):
        if p.name in BENCH_FILES.values():
            continue
        df = clean_ohlcv(pd.read_csv(p, index_col=0, parse_dates=True))
        if len(df) > 500:
            data[p.stem] = df
    panel = build_panel(data)
    benches = {}
    for label, fname in BENCH_FILES.items():
        f = US_DIR / fname
        if f.exists():
            d = clean_ohlcv(pd.read_csv(f, index_col=0, parse_dates=True))
            benches[label] = d["Close"].pct_change().dropna()
    return panel, benches, list(data.keys())


def main() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = ExperimentConfig()
    panel, benches, tickers = load_us_panel()
    idx = panel["returns"].index
    print(f"US universe: {len(tickers)} stocks, {len(idx)} days, {idx.min().date()}..{idx.max().date()}")

    folds = make_walk_forward_folds(idx, cfg.folds)
    print(f"Folds: {[f.fold_id for f in folds]}")

    pieces = {}
    for fold in folds:
        mask = (idx >= fold.train_start) & (idx <= fold.test_end)
        dates = idx[mask]
        seg_close, seg_returns = panel["close"].loc[dates], panel["returns"].loc[dates]
        seg_volume = panel["volume"].loc[dates]
        train_mask, _, test_mask = fold.masks(idx)
        train_idx, test_idx = idx[train_mask.values], idx[test_mask.values]

        classical = generate_classical_benchmark_weights(seg_returns, cfg)
        alpha, _ = train_predict_alpha(seg_close, seg_returns, seg_volume, train_idx)
        w = {
            "HRP Alpha Tilt": hrp_alpha_tilt_weights(classical["HRP"], alpha, seg_returns, cfg),
            "HRP": classical["HRP"],
            "Equal Weight": classical["Equal Weight"],
        }
        for name, ww in w.items():
            bt = run_backtest(name, fold.fold_id, seg_returns, ww, test_idx, cfg)
            pieces.setdefault(name, []).append(bt.returns)
        print(f"  {fold.fold_id} done")

    oos = pd.DataFrame({k: pd.concat(v).sort_index() for k, v in pieces.items()})
    for label, b in benches.items():
        oos[label] = b.reindex(oos.index)
    oos.to_csv(OUT_DIR / "us_replication_returns.csv")

    rows = []
    for c in oos.columns:
        s = oos[c].dropna()
        if len(s) < 50:
            continue
        m = compute_metrics(s)
        rows.append({"Strategy": c, "CAGR": m["CAGR"], "Sharpe": m["Sharpe"],
                     "Annual Vol": m["Annual Vol"], "Max Drawdown": m["Max Drawdown"], "Days": len(s)})
    summary = pd.DataFrame(rows).sort_values("Sharpe", ascending=False)
    summary.to_csv(OUT_DIR / "us_replication_summary.csv", index=False)

    results = {}
    for label in list(benches) + ["HRP", "Equal Weight"]:
        if label not in oos.columns:
            continue
        df = oos[["HRP Alpha Tilt", label]].dropna()
        if df.empty:
            continue
        d = df.iloc[:, 0] - df.iloc[:, 1]
        nw = newey_west_ttest(d)
        bt = paired_block_bootstrap(df.iloc[:, 0], df.iloc[:, 1], n_boot=3000)
        results[label] = {
            "annualized_excess": nw["mean"] * 252,
            "newey_west_t": nw["t"],
            "newey_west_p_two_sided": nw["p_approx"],
            "newey_west_p_one_sided": nw["p_approx"] / 2 if nw["t"] > 0 else 1 - nw["p_approx"] / 2,
            "bootstrap_p_one_sided": bt["p_value_one_sided"],
            "n": int(len(df)),
        }
    (OUT_DIR / "us_replication_tests.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(11, 6))
    for c in oos.columns:
        s = oos[c].dropna()
        if len(s) > 50:
            ax.plot(s.index, (1 + s).cumprod(), label=c,
                    linewidth=2.2 if c == "HRP Alpha Tilt" else 1.4,
                    linestyle="--" if "S&P" in c else "-")
    ax.set_title("SECOND-MARKET REPLICATION — US large-cap, frozen Indian parameters\n(no re-tuning; 2020-2025 walk-forward, net of costs)")
    ax.set_ylabel("Growth of $1")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_OUT_DIR / "us_replication_wealth.png", dpi=180)
    plt.close()

    print("\n=== US REPLICATION SUMMARY ===")
    print(summary.to_string(index=False))
    print("\n=== PRE-REGISTERED TEST: HRP Alpha Tilt vs benchmarks ===")
    for k, v in results.items():
        direction = "POSITIVE" if v["annualized_excess"] > 0 else "NEGATIVE"
        print(f"  vs {k}: excess {v['annualized_excess']*100:+.2f}%/yr  t={v['newey_west_t']:+.3f}  "
              f"1-sided p={v['newey_west_p_one_sided']:.4f}  boot p={v['bootstrap_p_one_sided']:.4f}  [{direction}]")


if __name__ == "__main__":
    main()
