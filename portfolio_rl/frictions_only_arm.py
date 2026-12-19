"""FRICTIONS-ONLY ARM ON REAL DATA, BOTH MARKETS.

Decomposes the placebo (mechanical) component of the change in Sharpe into
a cost channel and an alignment channel.

  HRP backbone (raw)      : weekly-rebalanced HRP, no smoothing, no band.
  Frictions only          : the same HRP weights passed through the
                            score-to-weight machinery with tilt strength 0:
                            position cap, fortnightly cadence, blending at
                            0.25 and the 0.10 L1 no-trade band, but no tilt.
  Placebo (from archive)  : the same machinery driven by permuted scores
                            (placebo_test.py / placebo_test_us.py).

  cost channel      = Sharpe(frictions only) - Sharpe(HRP raw)
  alignment channel = Sharpe(placebo mean)   - Sharpe(frictions only)

Nothing is re-tuned; the machinery is hrp_alpha_tilt_weights with
tilt_strength=0.0 and every other default unchanged.  Folds run in parallel.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _ann_arith(r):
    return float(r.dropna().mean() * TRADING_DAYS)


def _load_market(market: str):
    from config import ExperimentConfig
    from walk_forward import make_walk_forward_folds
    cfg = ExperimentConfig()
    if market == "india":
        from data_pipeline import build_panel, default_universe, load_price_data
        tickers = default_universe(None)
        raw = load_price_data(tickers, cfg, allow_download=False)
        tickers = [t for t in tickers if t in raw]
        panel = build_panel({t: raw[t] for t in tickers})
    else:
        from replicate_us_market import load_us_panel
        panel, _, _ = load_us_panel()
    idx = panel["returns"].index
    return cfg, panel, make_walk_forward_folds(idx, cfg.folds)


def run_fold(args):
    market, fold_index = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from alpha_forecast import hrp_alpha_tilt_weights
    from backtest_engine import run_backtest
    from benchmarks_modern import _hrp, _rolling_strategy
    from metrics import compute_metrics

    cfg, panel, folds = _load_market(market)
    idx = panel["returns"].index
    fold = folds[fold_index]
    mask = (idx >= fold.train_start) & (idx <= fold.test_end)
    dates = idx[mask]
    seg_returns = panel["returns"].loc[dates]
    _, _, test_mask = fold.masks(idx)
    test_idx = idx[test_mask.values]

    hrp = _rolling_strategy(seg_returns, cfg, _hrp)
    zeros = pd.DataFrame(0.0, index=seg_returns.index, columns=seg_returns.columns)
    fo_w = hrp_alpha_tilt_weights(hrp, zeros, seg_returns, cfg, tilt_strength=0.0)

    raw = run_backtest("hrp_raw", fold.fold_id, seg_returns, hrp, test_idx, cfg)
    fo = run_backtest("frictions_only", fold.fold_id, seg_returns, fo_w, test_idx, cfg)

    cap_binding = float((hrp.loc[test_idx].max(axis=1) > 0.16).mean()) if len(test_idx) else float("nan")
    row = {
        "Market": market, "Fold": fold.fold_id,
        "HRP_raw_Sharpe": compute_metrics(raw.returns)["Sharpe"],
        "Frictions_only_Sharpe": compute_metrics(fo.returns)["Sharpe"],
        "HRP_raw_Annual_Arithmetic": _ann_arith(raw.returns),
        "Frictions_only_Annual_Arithmetic": _ann_arith(fo.returns),
        "HRP_raw_turnover_pct_day": 100 * float(raw.turnover.mean()),
        "Frictions_only_turnover_pct_day": 100 * float(fo.turnover.mean()),
        "HRP_raw_cost_pct_pa": 100 * float(raw.costs.mean() * TRADING_DAYS),
        "Frictions_only_cost_pct_pa": 100 * float(fo.costs.mean() * TRADING_DAYS),
        "Share_of_days_HRP_max_weight_above_cap": cap_binding,
    }
    print(f"  {market} {fold.fold_id}: HRP raw {row['HRP_raw_Sharpe']:.3f} (to {row['HRP_raw_turnover_pct_day']:.2f}%/d)  "
          f"frictions-only {row['Frictions_only_Sharpe']:.3f} (to {row['Frictions_only_turnover_pct_day']:.2f}%/d)", flush=True)
    return {"market": market, "fold_index": fold_index, "raw": raw, "fo": fo, "row": row}


def main():
    from config import TABLE_DIR, ensure_dirs
    from metrics import compute_metrics
    ensure_dirs()
    out_dir = TABLE_DIR.parent / "q1_addendum" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for market in ("india", "us"):
        _, _, folds = _load_market(market)
        jobs += [(market, i) for i in range(len(folds))]
    workers = min(len(jobs), max(1, (os.cpu_count() or 2) - 2))
    print(f"{len(jobs)} fold jobs on {workers} workers", flush=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        results = pool.map(run_fold, jobs)

    summary = {}
    rows = [d["row"] for d in results]
    for market in ("india", "us"):
        rs = sorted([d for d in results if d["market"] == market], key=lambda d: d["fold_index"])
        raw = pd.concat([d["raw"].returns for d in rs]).sort_index()
        fo = pd.concat([d["fo"].returns for d in rs]).sort_index()
        raw_g = pd.concat([d["raw"].gross_returns for d in rs]).sort_index()
        fo_g = pd.concat([d["fo"].gross_returns for d in rs]).sort_index()
        raw_to = pd.concat([d["raw"].turnover for d in rs]).sort_index()
        fo_to = pd.concat([d["fo"].turnover for d in rs]).sort_index()
        raw_c = pd.concat([d["raw"].costs for d in rs]).sort_index()
        fo_c = pd.concat([d["fo"].costs for d in rs]).sort_index()
        pj = "placebo_test.json" if market == "india" else "placebo_test_us.json"
        placebo = json.loads((out_dir / pj).read_text())
        s_raw, s_fo = compute_metrics(raw)["Sharpe"], compute_metrics(fo)["Sharpe"]
        s_raw_g, s_fo_g = compute_metrics(raw_g)["Sharpe"], compute_metrics(fo_g)["Sharpe"]
        s_pl, s_model = placebo["placebo_sharpe_mean"], placebo["real_sharpe"]
        summary[market] = {
            "n_days": int(len(raw)),
            "hrp_raw_sharpe_net": s_raw, "frictions_only_sharpe_net": s_fo,
            "hrp_raw_sharpe_gross": s_raw_g, "frictions_only_sharpe_gross": s_fo_g,
            "placebo_mean_sharpe": s_pl, "model_sharpe": s_model,
            "hrp_raw_turnover_pct_day": 100 * float(raw_to.mean()),
            "frictions_only_turnover_pct_day": 100 * float(fo_to.mean()),
            "hrp_raw_cost_pct_pa": 100 * float(raw_c.mean() * TRADING_DAYS),
            "frictions_only_cost_pct_pa": 100 * float(fo_c.mean() * TRADING_DAYS),
            "hrp_raw_vol_pct": 100 * float(raw.std(ddof=1) * np.sqrt(TRADING_DAYS)),
            "total_change_in_sharpe": s_model - s_raw,
            "placebo_component": s_pl - s_raw,
            "cost_channel_frictions_only_minus_raw": s_fo - s_raw,
            "cost_channel_gross_of_costs": s_fo_g - s_raw_g,
            "alignment_channel_placebo_minus_frictions_only": s_pl - s_fo,
            "residual_component": s_model - s_pl,
            "hrp_raw_sharpe_check_vs_placebo_json": placebo["hrp_baseline_sharpe"],
        }
        print(f"\n=== {market.upper()} ===", flush=True)
        for k, v in summary[market].items():
            print(f"  {k:48s} {v:.4f}" if isinstance(v, float) else f"  {k:48s} {v}")
    # ---- tests of the model against the frictions-only counterfactual ----
    from stat_tests import newey_west_ttest, paired_block_bootstrap
    model_src = {
        "india": (Path(TABLE_DIR).parents[3] / "FINAL_RESULTS" / "tables" / "Tab24_walk_forward_net_returns.csv", "HRP Alpha Tilt"),
        "us": (out_dir / "us_replication_returns.csv", "HRP Alpha Tilt"),
    }
    for market in ("india", "us"):
        rs = sorted([d for d in results if d["market"] == market], key=lambda d: d["fold_index"])
        raw = pd.concat([d["raw"].returns for d in rs]).sort_index()
        fo = pd.concat([d["fo"].returns for d in rs]).sort_index()
        path, col = model_src[market]
        model = pd.read_csv(path, index_col=0, parse_dates=True)[col]
        df = pd.concat([model.rename("model"), fo.rename("fo"), raw.rename("raw")], axis=1).dropna()
        d_fo = df["model"] - df["fo"]
        nw = newey_west_ttest(d_fo)
        bt = paired_block_bootstrap(df["model"], df["fo"], n_boot=3000, block=20, seed=123)
        d_raw = df["model"] - df["raw"]
        nw_raw = newey_west_ttest(d_raw)
        summary[market].update({
            "model_vs_frictions_only_excess_pct_pa": 100 * nw["mean"] * TRADING_DAYS,
            "model_vs_frictions_only_nw_t": nw["t"],
            "model_vs_frictions_only_nw_p_two_sided": nw["p_approx"],
            "model_vs_frictions_only_bootstrap_p_one_sided": bt["p_value_one_sided"],
            "model_vs_frictions_only_sharpe_diff": summary[market]["model_sharpe"] - summary[market]["frictions_only_sharpe_net"],
            "model_vs_raw_hrp_excess_pct_pa_check": 100 * nw_raw["mean"] * TRADING_DAYS,
            "model_vs_raw_hrp_nw_t_check": nw_raw["t"],
            "n_paired_days": int(len(df)),
        })
        df.to_csv(out_dir / f"frictions_only_daily_{market}.csv")
        print(f"  {market}: model vs frictions-only  excess {100*nw['mean']*TRADING_DAYS:+.2f}% p.a.  NW t={nw['t']:.3f} p={nw['p_approx']:.3f}  boot p={bt['p_value_one_sided']:.3f}   (vs raw HRP check: t={nw_raw['t']:.3f})", flush=True)
    (out_dir / "frictions_only_arm.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out_dir / "frictions_only_arm_by_fold.csv", index=False)
    print("\nwritten:", out_dir / "frictions_only_arm.json")


if __name__ == "__main__":
    main()
