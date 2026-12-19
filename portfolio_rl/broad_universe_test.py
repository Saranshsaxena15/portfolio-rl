"""PRE-REGISTERED TEST: does the ranker tilt beat 1/N in the broad universe?
See AOR_submission_final_corrected/broad_universe/PREREGISTRATION.md.

Per fold (six annual test folds 2020-2025, plus the withheld Jan-Jul 2026
sample as a seventh job):
  EW        : 1/N of the universe, rebalanced to target daily
  C1        : 1/N backbone + ranker tilt (frozen machinery)
  C2        : HRP backbone + ranker tilt (the 49-stock study's model)
  FO        : 1/N through the machinery with tilt strength 0 (frictions only)
  placebo   : 100 within-date permutations of the scores through C1's machinery
  costs     : C1 and EW at 5, 11, 20, 30, 50 bps
Everything frozen; nothing tuned.  Folds run in parallel with per-fold seeds.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_DIR, CostConfig, ExperimentConfig, TABLE_DIR

RAW = DATA_DIR / "nifty500_raw"
USE_RAW = os.environ.get("BROAD_RAW", "0") == "1"
OUT = TABLE_DIR.parent / ("broad_universe_raw" if USE_RAW else "broad_universe")
N_PLACEBO = 100
PLACEBO_SEED = 20260914
COSTS_BPS = (5.0, 11.0, 20.0, 30.0, 50.0)
TRADING_DAYS = 252


def load_universe(end="2026-08-01"):
    uni = pd.read_csv(RAW / "_universe.csv")
    tickers = sorted(uni.loc[uni.included, "ticker"].tolist())
    closes, vols = {}, {}
    for t in tickers:
        df = pd.read_csv(RAW / f"{t}.csv", index_col=0, parse_dates=True)
        df = df.loc[(df.index >= "2015-01-01") & (df.index < end)]
        closes[t] = df["Close"]; vols[t] = df["Volume"]
    close = pd.DataFrame(closes).sort_index()
    # trading calendar: days on which at least half the universe has a price
    close = close.loc[close.notna().mean(axis=1) >= 0.5]
    close = close.ffill(limit=5).dropna(axis=0, how="any")
    volume = pd.DataFrame(vols).reindex(close.index).reindex(columns=close.columns).ffill(limit=5).fillna(0.0)
    returns = close.pct_change().dropna()
    flagged = None
    if not USE_RAW:
        # Amendment 1: unadjusted split/demerger artefacts -> zero return that day, price re-based
        flag = (returns < -0.50) & (returns.shift(-1).abs() < 0.10)
        flagged = [(d.date().isoformat(), t, float(returns.loc[d, t])) for d, t in flag.stack().loc[lambda x: x].index]
        returns = returns.mask(flag, 0.0)
        first = close.iloc[[0]]
        close = pd.concat([first, first.iloc[0] * (1.0 + returns).cumprod()])
    close = close.loc[returns.index]; volume = volume.loc[returns.index]
    return {"close": close, "returns": returns, "volume": volume, "flagged": flagged}


def _ann(r): return float(r.mean() * TRADING_DAYS)


def run_job(job):
    kind, fold_index = job
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import torch
    torch.set_num_threads(2)
    from alpha_forecast import hrp_alpha_tilt_weights, train_predict_alpha
    from backtest_engine import run_backtest
    from benchmarks_modern import _hrp, _rolling_strategy
    from walk_forward import make_walk_forward_folds

    cfg = ExperimentConfig()
    panel = load_universe(end="2026-08-01" if kind == "holdout" else "2026-01-01")
    idx = panel["returns"].index
    if kind == "fold":
        fold = make_walk_forward_folds(idx, cfg.folds)[fold_index]
        mask = (idx >= fold.train_start) & (idx <= fold.test_end)
        dates = idx[mask]
        train_mask, _, test_mask = fold.masks(idx)
        train_idx, test_idx = idx[train_mask.values], idx[test_mask.values]
        fold_id = fold.fold_id
    else:  # withheld 2026 sample: train through 2024 (2025 unused for training, as in the 49-stock holdout), test Jan-Jul 2026
        dates = idx
        train_idx = idx[idx <= pd.Timestamp("2024-12-31")]
        test_idx = idx[idx >= pd.Timestamp("2026-01-01")]
        fold_id = "withheld_2026"
    seg_close, seg_returns, seg_volume = panel["close"].loc[dates], panel["returns"].loc[dates], panel["volume"].loc[dates]
    N = seg_returns.shape[1]

    ew = pd.DataFrame(1.0 / N, index=seg_returns.index, columns=seg_returns.columns)
    alpha, _ = train_predict_alpha(seg_close, seg_returns, seg_volume, train_idx)
    zeros = pd.DataFrame(0.0, index=seg_returns.index, columns=seg_returns.columns)

    w = {"EW": ew,
         "C1": hrp_alpha_tilt_weights(ew, alpha, seg_returns, cfg),
         "FO": hrp_alpha_tilt_weights(ew, zeros, seg_returns, cfg, tilt_strength=0.0)}
    if kind == "fold":
        hrp = _rolling_strategy(seg_returns, cfg, _hrp)
        w["HRP"] = hrp
        w["C2"] = hrp_alpha_tilt_weights(hrp, alpha, seg_returns, cfg)
    res = {k: run_backtest(k, fold_id, seg_returns, ww, test_idx, cfg) for k, ww in w.items()}
    out = {"kind": kind, "fold_index": fold_index, "fold_id": fold_id, "N": N,
           "returns": {k: r.returns for k, r in res.items()},
           "turnover": {k: float(r.turnover.mean()) for k, r in res.items()},
           "gross": {k: r.gross_returns for k, r in res.items()}}

    # cost sweep for C1 and EW (weights unchanged; cost rate changes)
    out["costs"] = {}
    for bps in COSTS_BPS:
        c = replace(cfg, costs=CostConfig(transaction_cost_bps=bps, slippage_bps=0.0, brokerage_bps=0.0))
        out["costs"][bps] = {k: run_backtest(k, fold_id, seg_returns, w[k], test_idx, c).returns for k in ("C1", "EW")}

    # placebo on C1 (folds only)
    if kind == "fold":
        rng = np.random.default_rng([PLACEBO_SEED, fold_index])
        av = alpha.values; pl = []
        for i in range(N_PLACEBO):
            perm = av.copy()
            for r in range(perm.shape[0]):
                perm[r] = perm[r][rng.permutation(perm.shape[1])]
            fake = pd.DataFrame(perm, index=alpha.index, columns=alpha.columns)
            pl.append(run_backtest(f"pl{i}", fold_id, seg_returns, hrp_alpha_tilt_weights(ew, fake, seg_returns, cfg), test_idx, cfg).returns)
        out["placebo"] = pl
    print(f"  {fold_id} done (N={N}): C1 {_ann(res['C1'].returns)*100:+.2f}%  EW {_ann(res['EW'].returns)*100:+.2f}%  "
          + (f"C2 {_ann(res['C2'].returns)*100:+.2f}%  " if 'C2' in res else "") + f"FO {_ann(res['FO'].returns)*100:+.2f}%", flush=True)
    return out


def main():
    from metrics import compute_metrics
    from stat_tests import newey_west_ttest, paired_block_bootstrap
    OUT.mkdir(parents=True, exist_ok=True)
    fl = load_universe("2026-08-01")["flagged"]
    if fl is not None:
        pd.DataFrame(fl, columns=["date", "ticker", "raw_return"]).to_csv(OUT / "artefacts_flagged.csv", index=False)
        print("artefacts flagged:", len(fl), flush=True)
    jobs = [("fold", i) for i in range(6)] + [("holdout", 0)]
    workers = min(len(jobs), max(1, (os.cpu_count() or 2) - 2))
    print(f"{len(jobs)} jobs on {workers} workers", flush=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        results = pool.map(run_job, jobs)
    folds = sorted([r for r in results if r["kind"] == "fold"], key=lambda r: r["fold_index"])
    hold = [r for r in results if r["kind"] == "holdout"][0]

    pooled = {k: pd.concat([f["returns"][k] for f in folds]).sort_index() for k in folds[0]["returns"]}
    pd.DataFrame(pooled).to_csv(OUT / "pooled_daily_returns.csv")
    summary = {"N": folds[0]["N"], "n_days": int(len(pooled["EW"]))}

    def test(a, b, label):
        d = (pooled[a] - pooled[b]).dropna()
        nw = newey_west_ttest(d); bt = paired_block_bootstrap(pooled[a], pooled[b], n_boot=3000, block=20, seed=123)
        te = float(d.std(ddof=1) * np.sqrt(TRADING_DAYS)); ir = nw["mean"] * TRADING_DAYS / te if te > 0 else float("nan")
        summary[label] = {"excess_pct_pa": 100 * nw["mean"] * TRADING_DAYS, "nw_t": nw["t"], "nw_p_two_sided": nw["p_approx"],
                          "nw_p_one_sided": nw["p_approx"] / 2 if nw["t"] > 0 else 1 - nw["p_approx"] / 2,
                          "bootstrap_p_one_sided": bt["p_value_one_sided"], "tracking_error_pct": 100 * te, "IR": ir,
                          "T_star_years": (2 / ir) ** 2 if ir and np.isfinite(ir) and ir != 0 else float("inf"),
                          "sharpe_a": compute_metrics(pooled[a])["Sharpe"], "sharpe_b": compute_metrics(pooled[b])["Sharpe"],
                          "cagr_a": compute_metrics(pooled[a])["CAGR"], "cagr_b": compute_metrics(pooled[b])["CAGR"]}
    test("C1", "EW", "C1_vs_EW"); test("C2", "EW", "C2_vs_EW"); test("C2", "HRP", "C2_vs_HRP"); test("FO", "EW", "FO_vs_EW"); test("C1", "FO", "C1_vs_FO")
    p1, p2 = summary["C1_vs_EW"]["nw_p_one_sided"], summary["C2_vs_EW"]["nw_p_one_sided"]
    ps = sorted([("C1", p1), ("C2", p2)], key=lambda x: x[1])
    holm = {ps[0][0]: min(1.0, 2 * ps[0][1]), ps[1][0]: min(1.0, max(2 * ps[0][1], ps[1][1]))}
    summary["holm_one_sided"] = holm
    summary["turnover_pct_day"] = {k: 100 * np.mean([f["turnover"][k] for f in folds]) for k in folds[0]["turnover"]}
    summary["per_fold_excess_C1_vs_EW_pct"] = {f["fold_id"]: 100 * _ann(f["returns"]["C1"] - f["returns"]["EW"]) for f in folds}

    # placebo partition for C1 vs EW (Sharpe)
    ps_ = []
    for i in range(N_PLACEBO):
        ps_.append(compute_metrics(pd.concat([f["placebo"][i] for f in folds]).sort_index())["Sharpe"])
    ps_ = np.array(ps_); s_ew, s_c1, s_fo = summary["C1_vs_EW"]["sharpe_b"], summary["C1_vs_EW"]["sharpe_a"], compute_metrics(pooled["FO"])["Sharpe"]
    summary["placebo"] = {"placebo_mean_sharpe": float(ps_.mean()), "placebo_sd": float(ps_.std(ddof=1)),
                          "p_value_sharpe": (1 + int((ps_ >= s_c1).sum())) / (1 + N_PLACEBO),
                          "total_change": s_c1 - s_ew, "frictions_part": s_fo - s_ew, "tilt_part": float(ps_.mean()) - s_fo,
                          "placebo_component": float(ps_.mean()) - s_ew, "residual": s_c1 - float(ps_.mean())}
    pd.DataFrame({"placebo_sharpe": ps_}).to_csv(OUT / "placebo_draws.csv", index=False)

    # cost sweep
    summary["cost_sweep"] = {}
    for bps in COSTS_BPS:
        c1 = pd.concat([f["costs"][bps]["C1"] for f in folds]).sort_index(); ew = pd.concat([f["costs"][bps]["EW"] for f in folds]).sort_index()
        nw = newey_west_ttest(c1 - ew)
        summary["cost_sweep"][bps] = {"sharpe_C1": compute_metrics(c1)["Sharpe"], "sharpe_EW": compute_metrics(ew)["Sharpe"],
                                      "excess_pct_pa": 100 * nw["mean"] * TRADING_DAYS, "nw_t": nw["t"]}

    # withheld 2026
    d = (hold["returns"]["C1"] - hold["returns"]["EW"]).dropna(); nw = newey_west_ttest(d)
    bt = paired_block_bootstrap(hold["returns"]["C1"], hold["returns"]["EW"], n_boot=3000, block=20, seed=123)
    summary["withheld_2026"] = {"n_days": int(len(d)), "excess_pct_pa": 100 * nw["mean"] * TRADING_DAYS, "nw_t": nw["t"],
                                "nw_p_one_sided": nw["p_approx"] / 2 if nw["t"] > 0 else 1 - nw["p_approx"] / 2,
                                "bootstrap_p_one_sided": bt["p_value_one_sided"],
                                "cum_C1_pct": 100 * float((1 + hold["returns"]["C1"]).prod() - 1), "cum_EW_pct": 100 * float((1 + hold["returns"]["EW"]).prod() - 1)}
    pd.DataFrame(hold["returns"]).to_csv(OUT / "withheld_2026_daily_returns.csv")

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print("\n=== PRE-REGISTERED RESULT (broad universe, N=%d) ===" % summary["N"])
    for k in ("C1_vs_EW", "C2_vs_EW", "C2_vs_HRP", "FO_vs_EW", "C1_vs_FO"):
        x = summary[k]
        print(f"  {k:10s} excess {x['excess_pct_pa']:+.2f}% p.a.  NW t={x['nw_t']:.2f}  p1={x['nw_p_one_sided']:.3f}  boot p={x['bootstrap_p_one_sided']:.3f}  IR={x['IR']:.2f}  T*={x['T_star_years']:.0f}y  Sharpe {x['sharpe_a']:.3f} vs {x['sharpe_b']:.3f}  CAGR {100*x['cagr_a']:.2f} vs {100*x['cagr_b']:.2f}")
    print("  Holm one-sided:", {k: round(v, 3) for k, v in holm.items()})
    print("  placebo:", {k: round(v, 3) for k, v in summary["placebo"].items()})
    print("  cost sweep C1-EW excess:", {b: round(v["excess_pct_pa"], 2) for b, v in summary["cost_sweep"].items()})
    print("  withheld 2026:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary["withheld_2026"].items()})
    print("  per-fold C1-EW (pp):", {k: round(v, 2) for k, v in summary["per_fold_excess_C1_vs_EW_pct"].items()})
    print("written:", OUT / "summary.json")


if __name__ == "__main__":
    main()
