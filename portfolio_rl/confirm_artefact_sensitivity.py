"""How much of the 2020 fold is the CHRD reorganisation splice?

CHRD's series runs 0.07 on 2020-10-31 to 20.79 on 2020-11-30, with a single-day
return of +25,733% on 2020-11-20. That is Whiting Petroleum emerging from Chapter
11: the old equity was cancelled and new shares issued near $20, and the source
splices the two without adjustment. It is not an economic return.

The amendment rule carried over from Study 2 is one-sided -- it catches a fall
below -50% followed by a quiet day -- so it cannot catch this. The pre-registered
analysis is left exactly as it was run; this is a sensitivity.

Three arms on the 2020 fold:
  declared   the universe as the protocol defines it
  drop       CHRD removed from the universe entirely
  symmetric  the amendment rule made two-sided, so a single-day move above
             +100% whose neighbour is quiet is zeroed and the series re-based
"""
import json
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

import confirmation_test as C
from config import ExperimentConfig
from walk_forward import make_walk_forward_folds

OUT = Path(__file__).resolve().parent / "results" / "confirm_artefact_sensitivity.json"
TRADING_DAYS = 252


def panel_variant(mode):
    u = pd.read_csv(C.RAW / "_universe.csv")
    tickers = sorted(u.loc[u.included, "ticker"].tolist())
    if mode == "drop":
        tickers = [t for t in tickers if t != "CHRD"]
    closes, vols = {}, {}
    for t in tickers:
        df = pd.read_csv(C.RAW / f"{t}.csv", index_col=0, parse_dates=True)
        df = df.loc[(df.index >= "2015-01-01") & (df.index < "2026-08-01")]
        closes[t], vols[t] = df["Close"], df["Volume"]
    close = pd.DataFrame(closes).sort_index()
    close = close.loc[close.notna().mean(axis=1) >= 0.5]
    close = close.ffill(limit=5).dropna(axis=0, how="any")
    volume = (pd.DataFrame(vols).reindex(close.index)
              .reindex(columns=close.columns).ffill(limit=5).fillna(0.0))
    returns = close.pct_change().dropna()

    down = (returns < -0.50) & (returns.shift(-1).abs() < 0.10)
    flag = down
    if mode == "symmetric":
        up = (returns > 1.00) & (returns.shift(-1).abs() < 0.10)
        flag = down | up
    n_flag = int(flag.values.sum())
    returns = returns.mask(flag, 0.0)
    first = close.iloc[[0]]
    close = pd.concat([first, first.iloc[0] * (1.0 + returns).cumprod()])
    return {"close": close.loc[returns.index], "returns": returns,
            "volume": volume.loc[returns.index], "n_flagged": n_flag}


def run(mode):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import torch
    torch.set_num_threads(2)
    from alpha_forecast import hrp_alpha_tilt_weights, train_predict_alpha
    from backtest_engine import run_backtest

    cfg = ExperimentConfig()
    panel = panel_variant(mode)
    idx = panel["returns"].index
    fold = [f for f in make_walk_forward_folds(idx, cfg.folds) if f.fold_id == "wf_2020"][0]
    mask = (idx >= fold.train_start) & (idx <= fold.test_end)
    dates = idx[mask]
    train_mask, _, test_mask = fold.masks(idx)
    train_idx, test_idx = idx[train_mask.values], idx[test_mask.values]

    close, rets, vol = (panel["close"].loc[dates], panel["returns"].loc[dates],
                        panel["volume"].loc[dates])
    N = rets.shape[1]
    ew = pd.DataFrame(1.0 / N, index=rets.index, columns=rets.columns)
    alpha, _ = train_predict_alpha(close, rets, vol, train_idx)

    def bt(name, w):
        return run_backtest(name, f"{mode}2020", rets, w, test_idx, cfg).returns

    r_ew = bt("EW", ew)
    r_c1 = bt("C1", hrp_alpha_tilt_weights(ew, alpha, rets, cfg))
    vol63 = rets.rolling(63, min_periods=30).std()
    cs = (vol63.rank(axis=1, pct=True).sub(0.5).fillna(0.0)
          .ewm(alpha=0.25, adjust=False).mean())
    r_sub = bt("SUB", hrp_alpha_tilt_weights(ew, cs, rets, cfg))

    ann = lambda s: float(s.mean() * TRADING_DAYS * 100)
    out = {"mode": mode, "n_names": N, "n_flagged": panel["n_flagged"],
           "C1_pct": ann(r_c1), "EW_pct": ann(r_ew), "SUB_pct": ann(r_sub),
           "excess_pct": ann(r_c1) - ann(r_ew),
           "sub_excess_pct": ann(r_sub) - ann(r_ew)}
    print(f"  {mode:<10} N={N}  excess {out['excess_pct']:+8.2f}  "
          f"substitution {out['sub_excess_pct']:+8.2f}  flagged {panel['n_flagged']}", flush=True)
    return out


def main():
    print("2020 fold, three treatments of the reorganisation splice:")
    rows = [run(m) for m in ("declared", "drop", "symmetric")]
    base = rows[0]["excess_pct"]
    for r in rows[1:]:
        r["excess_change_vs_declared"] = r["excess_pct"] - base
    OUT.write_text(json.dumps({"fold": "wf_2020", "arms": rows}, indent=2), encoding="utf-8")
    print(f"\ndeclared 2020 excess {base:+.2f}")
    for r in rows[1:]:
        print(f"  {r['mode']:<10} {r['excess_pct']:+8.2f}  "
              f"change {r['excess_change_vs_declared']:+8.2f}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
