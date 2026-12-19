"""Does the volatility exposure survive when the model is denied every volatility,
beta and liquidity input?

Referee point: with the feature list disclosed, Study 2's volatility tilt is what
one should expect, so the confound is illustrated rather than discovered. The
decisive test is to retrain the ranker without any risk or liquidity feature and
re-run the diagnostics. If the exposure reappears through the remaining features,
the hidden-proxy case the framework is built for is realised on real data; if it
disappears, the exposure was handed to the model and the framework has located it.

Seven of the fourteen inputs are dropped: the low-volatility factor score, 20-day,
63-day, downside and idiosyncratic volatility, beta and liquidity. The seven that
remain are momentum, reversal, trend breakout, graph momentum, correlation
centrality and the two market-state variables.

Everything else is frozen at its Study 2 value: same folds, seed, tilt strength,
cap, cadence, blending, band and cost, and the same 1/N backbone and benchmark.

Writes: results/fair_oos/broad_universe/ablation_no_risk.json
        results/fair_oos/broad_universe/ablation_no_risk_daily_returns.csv
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

DROP = ["factor_low_vol", "vol_20_rank", "vol_63_rank", "downside_rank",
        "idio_rank", "beta_rank", "liquidity_rank"]
os.environ["ALPHA_DROP_FEATURES"] = ",".join(DROP)

from alpha_forecast import hrp_alpha_tilt_weights, train_predict_alpha  # noqa: E402
from backtest_engine import run_backtest  # noqa: E402
from broad_universe_test import OUT, TRADING_DAYS, load_universe  # noqa: E402
from config import ExperimentConfig  # noqa: E402
from metrics import compute_metrics  # noqa: E402
from stat_tests import newey_west_ttest, paired_block_bootstrap  # noqa: E402
from walk_forward import make_walk_forward_folds  # noqa: E402

HORIZONS = (5, 10, 21, 63, 126)


def nw(y: np.ndarray, X: np.ndarray | None = None):
    X = np.ones((len(y), 1)) if X is None else np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    n, k = X.shape
    L = int(4 * (n / 100) ** (2 / 9))
    Xe = X * e[:, None]
    S = Xe.T @ Xe / n
    for l in range(1, L + 1):
        G = Xe[l:].T @ Xe[:-l] / n
        S += (1 - l / (L + 1)) * (G + G.T)
    Q = np.linalg.pinv(X.T @ X / n)
    se = np.sqrt(np.diag(Q @ S @ Q / n))
    r2 = 1.0 - e.var() / y.var() if y.var() > 0 else float("nan")
    return b, se, r2


def main() -> None:
    cfg = ExperimentConfig()
    panel = load_universe("2026-01-01")
    R, C, V = panel["returns"], panel["close"], panel["volume"]
    idx = R.index

    parts, scores = [], []
    for f in make_walk_forward_folds(idx, cfg.folds):
        dates = idx[(idx >= f.train_start) & (idx <= f.test_end)]
        tr, _, te = f.masks(idx)
        sr = R.loc[dates]
        alpha, _ = train_predict_alpha(C.loc[dates], sr, V.loc[dates], idx[tr.values])
        ew = pd.DataFrame(1.0 / sr.shape[1], index=sr.index, columns=sr.columns)
        w = hrp_alpha_tilt_weights(ew, alpha, sr, cfg)
        test_idx = idx[te.values]
        parts.append(run_backtest("C1_ablated", f.fold_id, sr, w, test_idx, cfg))
        scores.append(alpha.loc[alpha.index.intersection(test_idx)])
        print(f"  fold {f.fold_id} done", flush=True)

    ret = pd.concat([p.returns for p in parts]).sort_index()
    weights = pd.concat([p.weights for p in parts]).sort_index()
    alpha_oos = pd.concat(scores).sort_index()

    pooled = pd.read_csv(OUT / "pooled_daily_returns.csv", index_col=0, parse_dates=True)
    rules = pd.read_csv(OUT / "rule_comparison_daily_returns.csv", index_col=0, parse_dates=True)
    chars_pf = pd.read_csv(OUT / "characteristic_portfolios.csv", index_col=0, parse_dates=True)
    ret = ret.reindex(pooled.index).dropna()

    ann = 100.0 * TRADING_DAYS
    res: dict = {"dropped_features": DROP, "n_features_used": 14 - len(DROP), "n_days": int(len(ret))}
    res["sharpe_ablated"] = compute_metrics(ret)["Sharpe"]
    res["sharpe_full_model"] = compute_metrics(pooled["C1"])["Sharpe"]
    res["sharpe_benchmark"] = compute_metrics(pooled["EW"])["Sharpe"]

    for label, other in (("vs_EW", pooled["EW"]), ("vs_C1", pooled["C1"]),
                         ("vs_RULE_vol", rules["RULE_vol"])):
        d = (ret - other.reindex(ret.index)).dropna()
        t = newey_west_ttest(d)
        res[label] = {"excess_pct_pa": 100 * t["mean"] * TRADING_DAYS, "t": t["t"]}
    bt = paired_block_bootstrap(ret, pooled["EW"].reindex(ret.index), n_boot=3000, block=20, seed=123)
    res["vs_EW"]["bootstrap_p"] = bt.get("p_value", bt.get("p"))

    # characteristic exposure of the ablated model's active weights
    active = weights.reindex(columns=R.columns).sub(1.0 / weights.shape[1])
    vol = R.rolling(63, min_periods=30).std()
    mom = C.shift(21) / C.shift(252) - 1.0
    rev = C / C.shift(21) - 1.0
    size = np.log((C * V).rolling(63, min_periods=30).median().replace(0, np.nan))
    mkt = R.mean(axis=1)
    beta = R.rolling(252, min_periods=120).cov(mkt).div(mkt.rolling(252, min_periods=120).var(), axis=0)
    chars = {"volatility_63d": vol, "momentum_12_1": mom, "reversal_1m": rev,
             "log_traded_value": size, "beta_252d": beta}
    exposure = {}
    for k, X in chars.items():
        cs = []
        for d in active.index[::5]:
            if d not in X.index:
                continue
            x, a = X.loc[d], active.loc[d]
            ok = x.notna() & a.notna()
            if ok.sum() > 20:
                cs.append(a[ok].corr(x[ok], method="spearman"))
        exposure[k] = float(np.mean(cs))
    res["active_weight_spearman"] = exposure

    # loading on the volatility rank, for comparison with the full model
    load = []
    for d in active.index:
        if d not in vol.index:
            continue
        c = vol.loc[d].rank(pct=True) - 0.5
        a = active.loc[d]
        ok = c.notna() & a.notna()
        if ok.sum() < 30:
            continue
        cc = c[ok] - c[ok].mean()
        den = float((cc ** 2).sum())
        if den > 0:
            load.append(float((a[ok] * cc).sum() / den))
    res["loading_on_volatility_rank"] = float(np.mean(load))

    # forecasting skill of the ablated scores
    ic = {}
    for h in HORIZONS:
        fwd = C.shift(-h) / C - 1.0
        rr = fwd.sub(fwd.mean(axis=1), axis=0)
        vals = []
        for d in alpha_oos.index:
            if d not in rr.index:
                continue
            a, y = alpha_oos.loc[d], rr.loc[d]
            ok = a.notna() & y.notna()
            if ok.sum() > 20:
                vals.append(a[ok].corr(y[ok], method="spearman"))
        v = np.array(vals)
        ic[h] = {"IC_mean": float(v.mean()),
                 "t_overlap_adj": float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v) / h))),
                 "pos_frac": float((v > 0).mean()), "n": int(len(v))}
    res["ic_by_horizon"] = ic

    # characteristic controls on the ablated excess
    y = (ret - pooled["EW"].reindex(ret.index)).dropna()
    F = chars_pf.reindex(y.index)
    ok = F.notna().all(axis=1)
    b0, se0, _ = nw(y[ok].values)
    b, se, r2 = nw(y[ok].values, F[ok].values)
    res["excess_regression"] = {
        "alpha_raw_pct_pa": 100 * b0[0] * TRADING_DAYS, "t_raw": b0[0] / se0[0],
        "alpha_after_chars_pct_pa": 100 * b[0] * TRADING_DAYS, "t_after": b[0] / se[0], "R2": r2,
        "loadings": {k: {"beta": float(b[j + 1]), "t": float(b[j + 1] / se[j + 1])}
                     for j, k in enumerate(F.columns)}}

    res["turnover_pct_day"] = float(pd.concat([p.turnover for p in parts]).mean() * 100)
    pd.DataFrame({"C1_ablated": ret}).to_csv(OUT / "ablation_no_risk_daily_returns.csv")
    (OUT / "ablation_no_risk.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("\n--- ablation: ranker without volatility, beta or liquidity inputs ---")
    print(f"features used: {res['n_features_used']} of 14")
    print(f"Sharpe {res['sharpe_ablated']:.3f}  (full model {res['sharpe_full_model']:.3f}, "
          f"1/N {res['sharpe_benchmark']:.3f})")
    for k in ("vs_EW", "vs_C1", "vs_RULE_vol"):
        print(f"  {k:<12} {res[k]['excess_pct_pa']:+.2f}% p.a.  t={res[k]['t']:.2f}")
    print("  active-weight Spearman:", {k: round(v, 3) for k, v in exposure.items()})
    print(f"  loading on volatility rank: {res['loading_on_volatility_rank']:.5f}")
    print(f"  5-day IC: {ic[5]['IC_mean']:+.4f} (t={ic[5]['t_overlap_adj']:.2f})")
    print(f"  intercept after characteristics: {res['excess_regression']['alpha_after_chars_pct_pa']:+.2f}% "
          f"(t={res['excess_regression']['t_after']:.2f}), R2={r2:.3f}")


if __name__ == "__main__":
    main()
