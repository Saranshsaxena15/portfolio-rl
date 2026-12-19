"""FROZEN OUT-OF-SAMPLE TEST ON 2026 DATA.

=== PRE-REGISTRATION (declared BEFORE seeing any 2026 result) ===

Primary hypothesis (ONE, pre-declared):
    `HRP Alpha Tilt` earns a positive mean daily excess return over the
    NIFTY 50 benchmark during Jan-Jul 2026.

Why HRP Alpha Tilt and not the higher-Sharpe variants: it is the only
strategy in the entire research program with a statistically significant,
bootstrap-confirmed excess return over the benchmark in the 2020-2025
walk-forward (NW p=0.009, bootstrap p=0.003, Sharpe-difference 95% CI
[+0.195,+0.770] entirely positive). Selecting it requires no 2026
information.

Model construction is FROZEN and identical to the published pipeline:
    - train window : 2015-01-01 .. 2024-12-31   (ends before the test)
    - validation   : 2025-01-01 .. 2025-12-31   (ends before the test)
    - TEST         : 2026-01-01 .. latest available   <-- NEVER SEEN BY ANYTHING
    - alpha        : train_predict_alpha (unchanged)
    - tilt         : hrp_alpha_tilt_weights (unchanged defaults)
    - costs        : unchanged 11 bps total proportional

Secondary (reported for context, NOT the primary claim, since these were
chosen after seeing 2020-2025 results): HRP, Equal Weight, V2 Alpha Vol
Target, HRP Alpha Tilt + Vol Target.

NO correction for multiple testing is required for the primary hypothesis:
it is a single pre-declared test on data that did not exist when any model
in this project was designed.

The result is reported exactly as it lands.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alpha_forecast import hrp_alpha_tilt_weights, train_predict_alpha
from alpha_signal_v2 import generate_v2_alpha_weights
from backtest_engine import run_backtest
from benchmarks_modern import generate_classical_benchmark_weights
from config import ExperimentConfig, PACKAGE_DIR, TABLE_DIR, ensure_dirs
from data_pipeline import build_panel, clean_ohlcv
from metrics import compute_metrics
from residual_alpha import volatility_targeted_weights
from stat_tests import newey_west_ttest, paired_block_bootstrap

DATA_2026 = PACKAGE_DIR / "data" / "raw_2026"
OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "tables"
PLOT_OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "plots"

PRIMARY = "HRP Alpha Tilt"
TRAIN_END = pd.Timestamp("2024-12-31")
VAL_START, VAL_END = pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31")
TEST_START = pd.Timestamp("2026-01-01")


def load_2026_panel(cfg: ExperimentConfig):
    from config import NIFTY_RESEARCH_UNIVERSE

    data = {}
    for t in NIFTY_RESEARCH_UNIVERSE:
        safe = t.replace("/", "_").replace("^", "_")
        p = DATA_2026 / f"{safe}.csv"
        if not p.exists():
            continue
        df = clean_ohlcv(pd.read_csv(p, index_col=0, parse_dates=True))
        if len(df) > 30:
            data[t] = df
    panel = build_panel(data)

    def _load_series(fname: str, name: str):
        p = DATA_2026 / fname
        if not p.exists():
            return None
        df = clean_ohlcv(pd.read_csv(p, index_col=0, parse_dates=True))
        return df["Close"].pct_change().dropna().rename(name)

    nifty = _load_series("_NSEI.csv", "Real NIFTY50 Index")
    tri = _load_series("NIFTYBEES.NS.csv", "NIFTY50 TRI Proxy")
    return panel, nifty, tri, list(data.keys())


def main() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = ExperimentConfig()
    panel, nifty, tri, tickers = load_2026_panel(cfg)
    idx = panel["returns"].index
    print(f"Loaded {len(tickers)} tickers, {len(idx)} days, {idx.min().date()} .. {idx.max().date()}")

    test_idx = idx[idx >= TEST_START]
    if len(test_idx) < 20:
        raise SystemExit(f"Only {len(test_idx)} 2026 trading days available — too few for a meaningful test.")
    print(f"HOLDOUT: {len(test_idx)} trading days, {test_idx.min().date()} .. {test_idx.max().date()}")

    train_idx = idx[idx <= TRAIN_END]
    val_idx = idx[(idx >= VAL_START) & (idx <= VAL_END)]
    print(f"Train: {len(train_idx)} days (through {TRAIN_END.date()}) | Val: {len(val_idx)} days (2025)")

    seg_close, seg_returns, seg_volume = panel["close"], panel["returns"], panel["volume"]

    classical = generate_classical_benchmark_weights(seg_returns, cfg)
    weights = {"HRP": classical["HRP"], "Equal Weight": classical["Equal Weight"]}

    alpha_score, _ = train_predict_alpha(seg_close, seg_returns, seg_volume, train_idx)
    weights[PRIMARY] = hrp_alpha_tilt_weights(weights["HRP"], alpha_score, seg_returns, cfg)
    weights["HRP Alpha Tilt + Vol Target"] = volatility_targeted_weights(weights[PRIMARY], seg_returns, cfg, target_vol=0.14)

    try:
        v2w, _ = generate_v2_alpha_weights(seg_close, seg_returns, seg_volume, weights["HRP"], train_idx, val_idx, "holdout_2026", cfg)
        weights["V2 Alpha Vol Target"] = v2w["V2 Alpha Vol Target"]
    except Exception as exc:
        print(f"V2 skipped: {exc}")

    results, turnovers = {}, {}
    for name, w in weights.items():
        bt = run_backtest(name, "holdout_2026", seg_returns, w, test_idx, cfg)
        results[name] = bt.returns
        turnovers[name] = bt.turnover

    oos = pd.DataFrame(results)
    if nifty is not None:
        oos["Real NIFTY50 Index"] = nifty.reindex(oos.index)
    if tri is not None:
        oos["NIFTY50 TRI Proxy"] = tri.reindex(oos.index)
    oos.to_csv(OUT_DIR / "holdout_2026_returns.csv")

    rows = []
    for name in oos.columns:
        s = oos[name].dropna()
        if s.empty:
            continue
        m = compute_metrics(s, turnovers.get(name))
        rows.append({
            "Strategy": name, "Days": len(s),
            "Total Return": float((1 + s).prod() - 1),
            "Ann. Return (CAGR)": m["CAGR"], "Sharpe": m["Sharpe"],
            "Ann. Vol": m["Annual Vol"], "Max Drawdown": m["Max Drawdown"],
        })
    summary = pd.DataFrame(rows).sort_values("Sharpe", ascending=False)
    summary.to_csv(OUT_DIR / "holdout_2026_summary.csv", index=False)

    # ---- PRIMARY PRE-REGISTERED TEST ----
    primary_result = {}
    for bench_label, bench_col in (("Price Index (^NSEI)", "Real NIFTY50 Index"), ("TRI Proxy (NIFTYBEES)", "NIFTY50 TRI Proxy")):
        if bench_col not in oos.columns:
            continue
        aligned = oos[[PRIMARY, bench_col]].dropna()
        if aligned.empty:
            continue
        diff = aligned[PRIMARY] - aligned[bench_col]
        nw = newey_west_ttest(diff)
        boot = paired_block_bootstrap(aligned[PRIMARY], aligned[bench_col], n_boot=5000, block=10)
        primary_result[bench_label] = {
            "mean_daily_excess": nw["mean"],
            "annualized_excess": nw["mean"] * 252,
            "newey_west_t": nw["t"],
            "newey_west_p_two_sided": nw["p_approx"],
            "bootstrap_p_one_sided": boot["p_value_one_sided"],
            "bootstrap_ci_low": boot["ci_low"],
            "bootstrap_ci_high": boot["ci_high"],
            "n_days": int(len(aligned)),
            "hypothesis_supported_directionally": bool(nw["mean"] > 0),
        }

    (OUT_DIR / "holdout_2026_primary_test.json").write_text(json.dumps(primary_result, indent=2), encoding="utf-8")

    print("\n=== 2026 HOLDOUT SUMMARY ===")
    print(summary.to_string(index=False))
    print("\n=== PRIMARY PRE-REGISTERED TEST: HRP Alpha Tilt vs benchmark ===")
    for k, v in primary_result.items():
        print(f"\n vs {k}:")
        print(f"   mean daily excess : {v['mean_daily_excess']*100:+.4f}%  (annualized {v['annualized_excess']*100:+.2f}%)")
        print(f"   Newey-West t      : {v['newey_west_t']:+.3f}  (p two-sided = {v['newey_west_p_two_sided']:.4f})")
        print(f"   bootstrap p 1-sided: {v['bootstrap_p_one_sided']:.4f}")
        print(f"   direction         : {'POSITIVE (consistent with hypothesis)' if v['hypothesis_supported_directionally'] else 'NEGATIVE (contradicts hypothesis)'}")
        print(f"   n days            : {v['n_days']}")

    fig, ax = plt.subplots(figsize=(11, 6))
    for name in [PRIMARY, "HRP Alpha Tilt + Vol Target", "V2 Alpha Vol Target", "HRP", "Equal Weight", "Real NIFTY50 Index"]:
        if name in oos.columns:
            s = oos[name].dropna()
            if not s.empty:
                lw = 2.4 if name == PRIMARY else 1.4
                ax.plot(s.index, (1 + s).cumprod(), label=name, linewidth=lw,
                        linestyle="--" if "NIFTY" in name else "-")
    ax.set_title(f"FROZEN 2026 HOLDOUT — data unseen by any model in this project\n({len(test_idx)} trading days)")
    ax.set_ylabel("Growth of ₹1")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_OUT_DIR / "holdout_2026_wealth.png", dpi=180)
    plt.close()
    print(f"\nWrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
