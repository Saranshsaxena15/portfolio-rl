"""The gain-matched substitution arm that Proposition 3 recommends.

The paper argues that because the two arms' loadings on the volatility rank happen
to be within 5% of each other, the capture ratio is below one and the substitution
result is conservative. That is an observation, not the construction the
proposition prescribes. Here we run the construction: the volatility rule's tilt
strength is scaled so that its active-weight loading on the characteristic equals
the strategy's, and the comparison is repeated.

Scaling: the loading is close to linear in the tilt strength for small tilts, so we
set lambda_C = lambda * (b_model / b_rule) from the measured loadings, then verify
the achieved loading rather than assuming it.

Writes: results/fair_oos/broad_universe/substitution_matched.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from alpha_forecast import hrp_alpha_tilt_weights
from backtest_engine import run_backtest
from broad_universe_test import OUT, TRADING_DAYS, load_universe
from config import ExperimentConfig
from metrics import compute_metrics
from stat_tests import newey_west_ttest
from walk_forward import make_walk_forward_folds

WINDOW = 63
BASE_TILT = 0.70


def loading(W: pd.DataFrame, char: pd.DataFrame) -> float:
    vals = []
    for d in W.index:
        if d not in char.index:
            continue
        c, w = char.loc[d], W.loc[d]
        ok = c.notna() & w.notna()
        if ok.sum() < 30:
            continue
        cc = c[ok] - c[ok].mean()
        a = w[ok] - 1.0 / ok.sum()
        den = float((cc ** 2).sum())
        if den > 0:
            vals.append(float((a * cc).sum() / den))
    return float(np.mean(vals))


def run_rule(R, idx, cfg, char, tilt):
    parts, weights = [], []
    for f in make_walk_forward_folds(idx, cfg.folds):
        dates = idx[(idx >= f.train_start) & (idx <= f.test_end)]
        _, _, te = f.masks(idx)
        sr = R.loc[dates]
        ew = pd.DataFrame(1.0 / sr.shape[1], index=sr.index, columns=sr.columns)
        s = char.loc[dates].fillna(0.0).ewm(alpha=0.25, adjust=False).mean()
        w = hrp_alpha_tilt_weights(ew, s, sr, cfg, tilt_strength=tilt)
        test_idx = idx[te.values]
        parts.append(run_backtest("RULE", f.fold_id, sr, w, test_idx, cfg).returns)
        weights.append(w.loc[w.index.intersection(test_idx)])
    return pd.concat(parts).sort_index(), pd.concat(weights).sort_index()


def main() -> None:
    cfg = ExperimentConfig()
    panel = load_universe("2026-01-01")
    R = panel["returns"]
    idx = R.index
    char = R.rolling(WINDOW, min_periods=30).std().rank(axis=1, pct=True).sub(0.5)

    e = json.loads((OUT / "exposure_loadings.json").read_text(encoding="utf-8"))
    b_model, b_rule = e["loading_C1"], e["loading_rule"]
    tilt = BASE_TILT * b_model / b_rule

    pooled = pd.read_csv(OUT / "pooled_daily_returns.csv", index_col=0, parse_dates=True)
    ret, W = run_rule(R, idx, cfg, char, tilt)
    ret = ret.reindex(pooled.index).dropna()
    achieved = loading(W.reindex(columns=R.columns), char)

    d_ew = (ret - pooled["EW"].reindex(ret.index)).dropna()
    d_c1 = (pooled["C1"].reindex(ret.index) - ret).dropna()
    a, b = newey_west_ttest(d_ew), newey_west_ttest(d_c1)
    total = newey_west_ttest((pooled["C1"] - pooled["EW"]).dropna())

    res = {
        "base_tilt": BASE_TILT, "matched_tilt": tilt,
        "loading_C1": b_model, "loading_rule_unmatched": b_rule, "loading_rule_matched": achieved,
        "loading_ratio_after_matching": achieved / b_model,
        "sharpe": compute_metrics(ret)["Sharpe"],
        "excess_over_EW_pct_pa": 100 * a["mean"] * TRADING_DAYS, "t_vs_EW": a["t"],
        "C1_minus_rule_pct_pa": 100 * b["mean"] * TRADING_DAYS, "t_C1_minus_rule": b["t"],
        "total_excess_pct_pa": 100 * total["mean"] * TRADING_DAYS,
        "share_of_total": (a["mean"] / total["mean"]),
        "daily_corr_with_C1_excess": float(d_ew.corr((pooled["C1"] - pooled["EW"]).reindex(d_ew.index))),
    }
    (OUT / "substitution_matched.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
