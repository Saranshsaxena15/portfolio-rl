"""Post hoc diagnostics (not pre-registered, not tests of the hypothesis): what is the
tilt actually holding?  For each test fold the frozen ranker is retrained exactly as
in broad_universe_test.py, its scores saved, C1's weights rebuilt, and then
  (a) out-of-sample IC of the score at 5/21/63/126 days and top-minus-bottom decile
      forward-return spreads (return space, not rank space);
  (b) the active weight (C1 minus 1/N) correlated with stock characteristics;
  (c) the daily C1-minus-1/N excess regressed on within-universe characteristic
      portfolios (Newey-West), to see whether an intercept survives.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from broad_universe_test import OUT, TRADING_DAYS, load_universe
from config import ExperimentConfig


def job(i):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import torch
    torch.set_num_threads(2)
    from alpha_forecast import hrp_alpha_tilt_weights, train_predict_alpha
    from walk_forward import make_walk_forward_folds
    cfg = ExperimentConfig()
    p = load_universe("2026-01-01")
    idx = p["returns"].index
    f = make_walk_forward_folds(idx, cfg.folds)[i]
    dates = idx[(idx >= f.train_start) & (idx <= f.test_end)]
    tr, _, te = f.masks(idx)
    sr = p["returns"].loc[dates]
    alpha, _ = train_predict_alpha(p["close"].loc[dates], sr, p["volume"].loc[dates], idx[tr.values])
    ew = pd.DataFrame(1.0 / sr.shape[1], index=sr.index, columns=sr.columns)
    w = hrp_alpha_tilt_weights(ew, alpha, sr, cfg)
    test = idx[te.values]
    return f.fold_id, alpha.loc[test], w.loc[test]


def nw(y, X=None, lags=None):
    """OLS with Newey-West standard errors; X None -> test of the mean."""
    y = np.asarray(y, float)
    n = len(y)
    X = np.ones((n, 1)) if X is None else np.column_stack([np.ones(n), np.asarray(X, float)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    L = int(4 * (n / 100) ** (2 / 9)) if lags is None else lags
    Xe = X * e[:, None]
    S = Xe.T @ Xe / n
    for l in range(1, L + 1):
        G = Xe[l:].T @ Xe[:-l] / n
        S += (1 - l / (L + 1)) * (G + G.T)
    Q = np.linalg.inv(X.T @ X / n)
    V = Q @ S @ Q / n
    r2 = 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2) if X.shape[1] > 1 else 0.0
    return b, np.sqrt(np.diag(V)), r2


def ls_portfolio(X, R):
    """Tercile long-short, equal-weighted, rebalanced at each month start on last month-end data."""
    months = R.index.to_period("M")
    rows, w = [], None
    for i, d in enumerate(R.index):
        if i > 0 and (w is None or months[i] != months[i - 1]):
            x = X.iloc[i - 1].dropna()
            if len(x) >= 30:
                q = pd.qcut(x.rank(method="first"), 3, labels=False)
                w = pd.Series(0.0, index=R.columns)
                w[q.index[q == 2]] = 1.0 / (q == 2).sum()
                w[q.index[q == 0]] = -1.0 / (q == 0).sum()
            else:
                w = None
        rows.append(float((w * R.loc[d]).sum()) if w is not None else np.nan)
    return pd.Series(rows, index=R.index)


if __name__ == "__main__":
    with mp.get_context("spawn").Pool(6) as pool:
        res = pool.map(job, range(6))
    p = load_universe("2026-01-01")
    R, C, V = p["returns"], p["close"], p["volume"]
    alpha = pd.concat([a for _, a, _ in res]).sort_index()
    W = pd.concat([w for _, _, w in res]).sort_index()
    alpha.to_csv(OUT / "oos_scores.csv")
    W.to_csv(OUT / "c1_weights.csv")
    N = R.shape[1]
    active = W - 1.0 / N
    out = {}

    # (a) IC and decile spreads by horizon, test window only
    ic_rows = []
    for h in (5, 21, 63, 126):
        fwd = C.shift(-h) / C - 1.0
        res_fwd = fwd.sub(fwd.mean(axis=1), axis=0)
        ics, spreads = [], []
        for d in alpha.index:
            if d not in res_fwd.index or res_fwd.loc[d].isna().all():
                continue
            a, y = alpha.loc[d], res_fwd.loc[d]
            ok = a.notna() & y.notna()
            if ok.sum() < 20:
                continue
            ics.append(a[ok].corr(y[ok], method="spearman"))
            q = pd.qcut(a[ok].rank(method="first"), 10, labels=False)
            spreads.append(y[ok][q == 9].mean() - y[ok][q == 0].mean())
        ics, spreads = np.array(ics), np.array(spreads)
        ic_rows.append({"horizon": h, "IC_mean": ics.mean(),
                        "IC_t_overlap_adj": ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics) / h)),
                        "pos_frac": (ics > 0).mean(), "decile_spread_pct": 100 * spreads.mean(),
                        "spread_t_overlap_adj": spreads.mean() / (spreads.std(ddof=1) / np.sqrt(len(spreads) / h)),
                        "n": len(ics)})
    ic_df = pd.DataFrame(ic_rows)
    ic_df.to_csv(OUT / "oos_ic_horizons.csv", index=False)
    print("(a) OOS IC and top-minus-bottom decile spread by horizon")
    print(ic_df.round(4).to_string(index=False))

    # gross active return earned by the held active weights (what the P&L depends on)
    act_lag = active.shift(1).reindex(R.index).dropna(how="all")
    rr = R.loc[act_lag.index].sub(R.loc[act_lag.index].mean(axis=1), axis=0)
    contrib = (act_lag * rr).sum(axis=1)
    b, se, _ = nw(contrib.values)
    out["active_return_gross_pct_pa"] = 100 * b[0] * TRADING_DAYS
    out["active_return_t"] = b[0] / se[0]
    print(f"\n gross active return from held active weights: {100*b[0]*TRADING_DAYS:+.2f}% p.a., NW t={b[0]/se[0]:.2f}")

    # (b) characteristics from past data only; correlation with the active weight
    vol = R.rolling(63, min_periods=30).std()
    mom = C.shift(21) / C.shift(252) - 1.0
    rev = C / C.shift(21) - 1.0
    size = np.log((C * V).rolling(63, min_periods=30).median().replace(0, np.nan))
    mkt = R.mean(axis=1)
    beta = R.rolling(252, min_periods=120).cov(mkt).div(mkt.rolling(252, min_periods=120).var(), axis=0)
    chars = {"volatility_63d": vol, "momentum_12_1": mom, "reversal_1m": rev, "log_traded_value": size, "beta_252d": beta}
    corr = {}
    for k, X in chars.items():
        cs = []
        for d in active.index[::5]:
            x, a = X.loc[d], active.loc[d]
            ok = x.notna() & a.notna()
            if ok.sum() > 20:
                cs.append(a[ok].corr(x[ok], method="spearman"))
        corr[k] = float(np.mean(cs))
    out["active_weight_spearman_with_characteristic"] = corr
    print("\n(b) mean cross-sectional Spearman(active weight, characteristic):", {k: round(v, 3) for k, v in corr.items()})

    # (c) regression of the daily excess on characteristic portfolios
    pooled = pd.read_csv(OUT / "pooled_daily_returns.csv", index_col=0, parse_dates=True)
    y = (pooled["C1"] - pooled["EW"]).dropna()
    F = pd.DataFrame({k: ls_portfolio(X, R) for k, X in chars.items()}).reindex(y.index)
    F["market_minus_cash"] = mkt.reindex(y.index) - 0.065 / TRADING_DAYS
    F.to_csv(OUT / "characteristic_portfolios.csv")
    ok = F.notna().all(axis=1)
    yy, FF = y[ok], F[ok]
    b0, se0, _ = nw(yy.values)
    b, se, r2 = nw(yy.values, FF.values)
    reg = {"alpha_pct_pa_raw": 100 * b0[0] * TRADING_DAYS, "t_raw": b0[0] / se0[0],
           "alpha_pct_pa_after_characteristics": 100 * b[0] * TRADING_DAYS, "t_after": b[0] / se[0], "R2": r2,
           "loadings": {k: {"beta": float(b[j + 1]), "t": float(b[j + 1] / se[j + 1])} for j, k in enumerate(FF.columns)}}
    out["excess_regression"] = reg
    print(f"\n(c) C1-EW excess: raw {reg['alpha_pct_pa_raw']:+.2f}% p.a. (t={reg['t_raw']:.2f}); after characteristic portfolios "
          f"{reg['alpha_pct_pa_after_characteristics']:+.2f}% p.a. (t={reg['t_after']:.2f}), R2={r2:.3f}")
    for k, v in reg["loadings"].items():
        print(f"    {k:20s} beta {v['beta']:+.3f}  t {v['t']:+.2f}")
    prem = {}
    for k in FF.columns:
        bb, ss, _ = nw(FF[k].values)
        prem[k] = {"mean_pct_pa": 100 * bb[0] * TRADING_DAYS, "t": float(bb[0] / ss[0])}
    out["characteristic_premia_2020_2025"] = prem
    print("\n characteristic portfolio premia 2020-2025 (% p.a., t):", {k: (round(v["mean_pct_pa"], 2), round(v["t"], 2)) for k, v in prem.items()})
    (OUT / "diagnostics.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
