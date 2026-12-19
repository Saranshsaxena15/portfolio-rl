"""Frozen confirmation on a fresh market: US mid- and small-cap universe.

Runs exactly what confirmation/PROTOCOL.md declares, which was written and
hashed before any price for this universe was downloaded. Nothing is tuned here:
the ranker, its seed, the tilt, the caps, the cadence and the costs are the
values fixed in Study 1 and used unchanged in Study 2.

Stage 1 builds the universe under the frozen rule.
Stage 2 runs each annual fold: the benchmark, the tilt, the no-signal arm, the
        substitution arm, 200 marginal permutation draws and 200 conditional
        randomisation draws.
Stage 3 pools and tests the three declared hypotheses.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from config import DATA_DIR, ExperimentConfig, TABLE_DIR

RAW = DATA_DIR / "us_confirm_raw"
DROP = os.environ.get("CONFIRM_DROP_FOLD", "")
TWO_SIDED = os.environ.get("CONFIRM_TWO_SIDED", "0") == "1"
VCA = os.environ.get("CONFIRM_VCA", "0") == "1"
OUT = TABLE_DIR.parent / ("us_confirmation"
                         + ("_no" + DROP.replace("wf_", "") if DROP else "")
                         + ("_twosided" if TWO_SIDED else "")
                         + ("_vca" if VCA else ""))
OUT.mkdir(parents=True, exist_ok=True)

N_DRAWS = 200                 # declared in the protocol
DRAW_SEED = 20261013
TRADING_DAYS = 252
MIN_COVERAGE = 0.95           # frozen rule
MAX_GAP = 5
MIN_TRADED_VALUE_2019 = 142_000.0     # INR 10m at the 2019 average of 70.42


# ----------------------------------------------------------------- stage 1
def build_universe():
    rows = []
    cal = pd.bdate_range("2015-01-01", "2025-12-31")
    for f in sorted(RAW.glob("*.csv")):
        t = f.stem
        try:
            df = pd.read_csv(f, index_col=0, parse_dates=True)
        except Exception:
            rows.append((t, False, "no data", 0.0, np.nan, np.nan))
            continue
        df = df.loc[(df.index >= "2015-01-01") & (df.index <= "2025-12-31")]
        if df.empty:
            rows.append((t, False, "no data", 0.0, np.nan, np.nan))
            continue
        cov = len(df) / len(cal)
        gap = df.index.to_series().diff().dt.days.max()
        gap = 0.0 if pd.isna(gap) else float(gap)
        y19 = df[(df.index >= "2019-01-01") & (df.index <= "2019-12-31")]
        tv = float((y19["Close"] * y19["Volume"]).median()) if len(y19) else 0.0
        if not np.isfinite(tv):
            tv = 0.0
        if cov < MIN_COVERAGE:
            reason = "coverage"
        elif gap > MAX_GAP:
            reason = "gap"
        elif not np.isfinite(tv) or tv < MIN_TRADED_VALUE_2019:
            reason = "liquidity"
        else:
            reason = "included"
        rows.append((t, reason == "included", reason, round(cov, 3), gap, tv))
    u = pd.DataFrame(rows, columns=["ticker", "included", "reason", "coverage",
                                    "longest_gap", "median_traded_value_2019"])
    u.to_csv(RAW / "_universe.csv", index=False)
    print(f"universe: {int(u.included.sum())} included of {len(u)}  "
          f"{dict(u.loc[~u.included, 'reason'].value_counts())}", flush=True)
    return u


def load_panel(end="2026-08-01"):
    if VCA:
        from verified_corporate_actions import panel_vca
        return panel_vca(end)

    u = pd.read_csv(RAW / "_universe.csv")
    tickers = sorted(u.loc[u.included, "ticker"].tolist())
    closes, vols = {}, {}
    for t in tickers:
        df = pd.read_csv(RAW / f"{t}.csv", index_col=0, parse_dates=True)
        df = df.loc[(df.index >= "2015-01-01") & (df.index < end)]
        closes[t], vols[t] = df["Close"], df["Volume"]
    close = pd.DataFrame(closes).sort_index()
    close = close.loc[close.notna().mean(axis=1) >= 0.5]
    close = close.ffill(limit=5).dropna(axis=0, how="any")
    volume = (pd.DataFrame(vols).reindex(close.index)
              .reindex(columns=close.columns).ffill(limit=5).fillna(0.0))
    returns = close.pct_change().dropna()
    # amendment carried over from Study 2; CONFIRM_TWO_SIDED makes it symmetric,
    # so an upward splice beside a quiet day is zeroed as a downward one is
    flag = (returns < -0.50) & (returns.shift(-1).abs() < 0.10)
    if TWO_SIDED:
        flag = flag | ((returns > 1.00) & (returns.shift(-1).abs() < 0.10))
    n_flag = int(flag.values.sum())
    returns = returns.mask(flag, 0.0)
    first = close.iloc[[0]]
    close = pd.concat([first, first.iloc[0] * (1.0 + returns).cumprod()])
    close, volume = close.loc[returns.index], volume.loc[returns.index]
    return {"close": close, "returns": returns, "volume": volume, "n_flagged": n_flag}


# ----------------------------------------------------------------- stage 2
def vol_rank_scores(returns):
    v = returns.rolling(63, min_periods=30).std()
    return v.rank(axis=1, pct=True).sub(0.5).fillna(0.0).ewm(alpha=0.25, adjust=False).mean()


def characteristics(close, returns, volume):
    out = {}
    out["vol63"] = returns.rolling(63, min_periods=30).std()
    mkt = returns.mean(axis=1)
    cov = returns.rolling(252, min_periods=120).cov(mkt)
    out["beta"] = cov.div(mkt.rolling(252, min_periods=120).var(), axis=0)
    out["mom"] = close.shift(21) / close.shift(252) - 1.0
    out["rev"] = close / close.shift(21) - 1.0
    out["liq"] = np.log((close * volume).rolling(63, min_periods=30).median() + 1.0)
    return {k: v.rank(axis=1, pct=True).sub(0.5) for k, v in out.items()}


def run_fold(fold_index):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import torch
    torch.set_num_threads(2)
    from alpha_forecast import hrp_alpha_tilt_weights, train_predict_alpha
    from backtest_engine import run_backtest
    from walk_forward import make_walk_forward_folds

    cfg = ExperimentConfig()
    panel = load_panel()
    idx = panel["returns"].index
    fold = make_walk_forward_folds(idx, cfg.folds)[fold_index]
    mask = (idx >= fold.train_start) & (idx <= fold.test_end)
    dates = idx[mask]
    train_mask, _, test_mask = fold.masks(idx)
    train_idx, test_idx = idx[train_mask.values], idx[test_mask.values]
    fid = fold.fold_id

    close, rets, vol = panel["close"].loc[dates], panel["returns"].loc[dates], panel["volume"].loc[dates]
    N = rets.shape[1]
    ew = pd.DataFrame(1.0 / N, index=rets.index, columns=rets.columns)
    alpha, _ = train_predict_alpha(close, rets, vol, train_idx)
    zeros = pd.DataFrame(0.0, index=rets.index, columns=rets.columns)

    def bt(name, w, c=cfg):
        return run_backtest(name, fid, rets, w, test_idx, c).returns

    r = {
        "EW": bt("EW", ew),
        "C1": bt("C1", hrp_alpha_tilt_weights(ew, alpha, rets, cfg)),
        "FO": bt("FO", hrp_alpha_tilt_weights(ew, zeros, rets, cfg, tilt_strength=0.0)),
        "SUB": bt("SUB", hrp_alpha_tilt_weights(ew, vol_rank_scores(rets), rets, cfg)),
    }

    # declared controls: 200 marginal draws, 200 conditional draws
    chars = characteristics(close, rets, vol)
    X = np.stack([chars[k].reindex(alpha.index).reindex(columns=alpha.columns).values
                  for k in ("vol63", "beta", "mom", "rev", "liq")], axis=-1)
    A = alpha.values
    rng = np.random.default_rng([DRAW_SEED, fold_index])

    marg, cond = [], []
    fitted = np.full_like(A, np.nan)
    resid = np.full_like(A, np.nan)
    for i in range(A.shape[0]):
        y, x = A[i], X[i]
        ok = np.isfinite(y) & np.isfinite(x).all(axis=1)
        if ok.sum() < 20:
            fitted[i][ok] = y[ok]
            resid[i][ok] = 0.0
            continue
        D = np.column_stack([np.ones(ok.sum()), x[ok]])
        b = np.linalg.lstsq(D, y[ok], rcond=None)[0]
        f = D @ b
        fitted[i][ok] = f
        resid[i][ok] = y[ok] - f

    for d in range(N_DRAWS):
        pm = A.copy()
        pc = A.copy()
        for i in range(A.shape[0]):
            ok = np.isfinite(A[i])
            k = ok.sum()
            if k < 2:
                continue
            pm[i][ok] = A[i][ok][rng.permutation(k)]
            rr = resid[i][ok]
            pc[i][ok] = fitted[i][ok] + rr[rng.permutation(k)]
        marg.append(bt(f"m{d}", hrp_alpha_tilt_weights(
            ew, pd.DataFrame(pm, index=alpha.index, columns=alpha.columns), rets, cfg)))
        cond.append(bt(f"c{d}", hrp_alpha_tilt_weights(
            ew, pd.DataFrame(pc, index=alpha.index, columns=alpha.columns), rets, cfg)))

    # exposure of the realised active weights, and the five-day IC
    w_c1 = hrp_alpha_tilt_weights(ew, alpha, rets, cfg)
    act = w_c1.sub(1.0 / N).loc[test_idx]
    vr = chars["vol63"].reindex(act.index).reindex(columns=act.columns)
    expo = float(np.nanmean([np.corrcoef(act.loc[d].values, vr.loc[d].values)[0, 1]
                             for d in act.index
                             if np.isfinite(act.loc[d].values).all()
                             and np.isfinite(vr.loc[d].values).all()]))
    fwd = close.shift(-5) / close - 1.0
    fwd = fwd.sub(fwd.mean(axis=1), axis=0)
    ics = []
    for d in test_idx:
        if d not in alpha.index or d not in fwd.index:
            continue
        a, f = alpha.loc[d].values, fwd.loc[d].values
        ok = np.isfinite(a) & np.isfinite(f)
        if ok.sum() > 20:
            ics.append(float(pd.Series(a[ok]).corr(pd.Series(f[ok]), method="spearman")))

    print(f"  {fid}: N={N}  C1 {r['C1'].mean()*TRADING_DAYS*100:+.2f}%  "
          f"EW {r['EW'].mean()*TRADING_DAYS*100:+.2f}%  expo {expo:+.2f}", flush=True)
    return {"fold": fid, "N": N,
            "returns": {k: v for k, v in r.items()},
            "marginal": marg, "conditional": cond,
            "exposure": expo, "ic5": ics}


# ----------------------------------------------------------------- stage 3
def main():
    build_universe()
    cfg = ExperimentConfig()
    panel = load_panel()
    # the protocol declares six annual folds, 2020-2025; a 2026 fold exists in the
    # index but is outside the declared design and is not run
    all_folds = __import__("walk_forward").make_walk_forward_folds(panel["returns"].index, cfg.folds)
    declared = [f for f in all_folds if f.fold_id in
                ("wf_2020", "wf_2021", "wf_2022", "wf_2023", "wf_2024", "wf_2025")]
    keep = [i for i, f in enumerate(all_folds) if f in declared and f.fold_id != DROP]
    n_folds = len(keep)
    print(f"panel: {panel['returns'].shape[1]} names, {panel['returns'].shape[0]} days, "
          f"{panel['n_flagged']} artefacts flagged, {n_folds} folds", flush=True)

    with mp.Pool(min(mp.cpu_count(), 6)) as pool:
        res = pool.map(run_fold, keep)

    from stat_tests import newey_west_ttest, paired_block_bootstrap

    def pool_series(key):
        return pd.concat([r["returns"][key] for r in res]).sort_index()

    ew, c1, fo, sub = (pool_series(k) for k in ("EW", "C1", "FO", "SUB"))
    d = (c1 - ew).dropna()
    nw = newey_west_ttest(d)
    bs = paired_block_bootstrap(c1, ew, n_boot=3000, block=20)
    # the protocol declares H2 two-sided; the helper returns a one-sided p
    boot = min(1.0, 2.0 * bs["p_value_one_sided"])

    ann = lambda s: float(s.mean() * TRADING_DAYS * 100)
    marg_means = [float(pd.concat([r["marginal"][i] for r in res]).mean() * TRADING_DAYS * 100)
                  for i in range(N_DRAWS)]
    cond_means = [float(pd.concat([r["conditional"][i] for r in res]).mean() * TRADING_DAYS * 100)
                  for i in range(N_DRAWS)]
    real = ann(c1)
    p_marg = (1 + sum(1 for m in marg_means if m >= real)) / (1 + N_DRAWS)
    p_cond = (1 + sum(1 for m in cond_means if m >= real)) / (1 + N_DRAWS)

    ics = [x for r in res for x in r["ic5"]]
    ic_mean = float(np.mean(ics))
    ic_t = float(ic_mean / (np.std(ics, ddof=1) / np.sqrt(len(ics))))
    d_sub = (c1 - sub).dropna()
    nw_sub = newey_west_ttest(d_sub)

    summary = {
        "protocol_sha256": "2f9044742af43eed6b583e8458642e4e0d5588a271a4cbf0b21129b268a384d2",
        "n_names": int(res[0]["N"]), "n_folds": n_folds, "n_draws": N_DRAWS,
        "C1_annual_pct": real, "EW_annual_pct": ann(ew),
        "FO_annual_pct": ann(fo), "SUB_annual_pct": ann(sub),
        "excess_vs_EW_pct": ann(c1) - ann(ew),
        "nw_t": float(nw["t"]), "nw_p_two_sided": float(nw["p_approx"]),
        "bootstrap_p": float(boot),
        "exposure_mean": float(np.mean([r["exposure"] for r in res])),
        "exposure_by_fold": {r["fold"]: r["exposure"] for r in res},
        "ic5_mean": ic_mean, "ic5_t": ic_t, "ic5_n": len(ics),
        "substitution_excess_vs_EW_pct": ann(sub) - ann(ew),
        "C1_minus_SUB_pct": ann(c1) - ann(sub),
        "C1_minus_SUB_t": float(nw_sub["t"]),
        "marginal_null_mean_pct": float(np.mean(marg_means)),
        "marginal_p": p_marg,
        "conditional_null_mean_pct": float(np.mean(cond_means)),
        "conditional_p": p_cond,
        "fold_excess_pct": {r["fold"]: ann(r["returns"]["C1"]) - ann(r["returns"]["EW"]) for r in res},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame({"EW": ew, "C1": c1, "FO": fo, "SUB": sub}).to_csv(OUT / "pooled_daily_returns.csv")

    print("\n================ FROZEN CONFIRMATION RESULT ================")
    for k in ("n_names", "excess_vs_EW_pct", "nw_t", "nw_p_two_sided", "bootstrap_p",
              "exposure_mean", "ic5_mean", "ic5_t",
              "substitution_excess_vs_EW_pct", "C1_minus_SUB_pct", "C1_minus_SUB_t",
              "marginal_null_mean_pct", "marginal_p",
              "conditional_null_mean_pct", "conditional_p"):
        v = summary[k]
        print(f"  {k:<32} {v:+.4f}" if isinstance(v, float) else f"  {k:<32} {v}")
    print(f"\nwrote {OUT/'summary.json'}")


if __name__ == "__main__":
    main()
