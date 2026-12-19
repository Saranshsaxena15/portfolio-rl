"""Post hoc (not pre-registered): does a one-line characteristic rule through the same
machinery do what the ranker does?  Scores replaced by (i) trailing 63-day volatility,
(ii) minus log traded value (small/illiquid first), (iii) their average in z-units;
same tilt, cap, cadence, blending, band and cost as C1; same folds; compared with 1/N
and, paired, with C1.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from broad_universe_test import OUT, TRADING_DAYS, load_universe
from backtest_engine import run_backtest
from alpha_forecast import hrp_alpha_tilt_weights
from config import ExperimentConfig
from metrics import compute_metrics
from stat_tests import newey_west_ttest, paired_block_bootstrap
from walk_forward import make_walk_forward_folds

cfg = ExperimentConfig()
p = load_universe("2026-01-01")
R, C, V = p["returns"], p["close"], p["volume"]
idx = R.index
vol = R.rolling(63, min_periods=30).std()
size = -np.log((C * V).rolling(63, min_periods=30).median().replace(0, np.nan))
z = lambda X: X.sub(X.mean(axis=1), axis=0).div(X.std(axis=1) + 1e-12, axis=0)
scores = {"RULE_vol": vol, "RULE_small": size, "RULE_vol_small": (z(vol) + z(size)) / 2}
pooled = pd.read_csv(OUT / "pooled_daily_returns.csv", index_col=0, parse_dates=True)
series = {}
for name, S in scores.items():
    parts = []
    for f in make_walk_forward_folds(idx, cfg.folds):
        dates = idx[(idx >= f.train_start) & (idx <= f.test_end)]
        _, _, te = f.masks(idx)
        sr = R.loc[dates]
        ew = pd.DataFrame(1.0 / sr.shape[1], index=sr.index, columns=sr.columns)
        s = S.loc[dates].rank(axis=1, pct=True).sub(0.5).fillna(0.0).ewm(alpha=0.25, adjust=False).mean()
        w = hrp_alpha_tilt_weights(ew, s, sr, cfg)
        parts.append(run_backtest(name, f.fold_id, sr, w, idx[te.values], cfg).returns)
    series[name] = pd.concat(parts).sort_index()
df = pd.DataFrame(series).reindex(pooled.index)
df.to_csv(OUT / "rule_comparison_daily_returns.csv")
out = {}
for name in df.columns:
    r = df[name]
    d_ew = (r - pooled["EW"]).dropna()
    d_c1 = (pooled["C1"] - r).dropna()
    a, b = newey_west_ttest(d_ew), newey_west_ttest(d_c1)
    bt = paired_block_bootstrap(pooled["C1"], r, n_boot=3000, block=20, seed=123)
    m = compute_metrics(r)
    out[name] = {"sharpe": m["Sharpe"], "cagr_pct": 100 * m["CAGR"], "vol_pct": 100 * m["Annual Vol"],
                 "excess_over_EW_pct_pa": 100 * a["mean"] * TRADING_DAYS, "t_vs_EW": a["t"],
                 "C1_minus_rule_pct_pa": 100 * b["mean"] * TRADING_DAYS, "t_C1_minus_rule": b["t"],
                 "boot_p_one_sided_C1_gt_rule": bt["p_value_one_sided"],
                 "corr_daily_excess_with_C1": float(d_ew.corr((pooled["C1"] - pooled["EW"]).reindex(d_ew.index)))}
    o = out[name]
    print(f"{name:15s} Sharpe {o['sharpe']:.3f} CAGR {o['cagr_pct']:.2f} | vs 1/N {o['excess_over_EW_pct_pa']:+.2f}% p.a. t={o['t_vs_EW']:.2f} "
          f"| C1 - rule {o['C1_minus_rule_pct_pa']:+.2f}% p.a. t={o['t_C1_minus_rule']:.2f} boot p={o['boot_p_one_sided_C1_gt_rule']:.3f} "
          f"| corr of daily excess with C1's: {o['corr_daily_excess_with_C1']:.3f}")
(OUT / "rule_comparison.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
