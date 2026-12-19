"""How large a survivorship premium would overturn the broad-universe result?

The bias we cannot remove is that the tilt overweights the small, illiquid
segment in which survivorship inflates returns most, while the 1/N benchmark
does not.  Its effect on the paired difference is exactly the active weight
held in that segment multiplied by the per-name inflation.  So we can ask the
question in reverse: how big would the inflation have to be to erase the
result?

Applying a haircut h (annualised) to every stock in the smallest tercile
changes the daily active return by -h/252 times the active weight held there,
which is a constant shift in the mean and leaves the variance essentially
unchanged.  The break-even h is therefore exact to first order.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from broad_universe_test import OUT, RAW, TRADING_DAYS
sys.path.insert(0, str(OUT.parents[3]))
from stat_tests import newey_west_ttest

W = pd.read_csv(OUT / "c1_weights.csv", index_col=0, parse_dates=True)
pooled = pd.read_csv(OUT / "pooled_daily_returns.csv", index_col=0, parse_dates=True)
uni = pd.read_csv(RAW / "_universe.csv")
uni = uni[uni.included].set_index("ticker")["median_traded_value_2019"]

stocks = [c for c in W.columns if c != "CASH"]
tv = uni.reindex(stocks)
tercile = pd.qcut(tv.rank(method="first"), 3, labels=["small", "mid", "large"])
small = [s for s in stocks if tercile[s] == "small"]
N = len(stocks)

active_small = (W[small].sum(axis=1) - len(small) / N).reindex(pooled.index).dropna()
a = float(active_small.mean())
d = (pooled["C1"] - pooled["EW"]).reindex(active_small.index)
nw = newey_west_ttest(d)
se_daily = nw["mean"] / nw["t"]

print(f"universe {N} stocks, smallest tercile {len(small)}")
print(f"mean weight in the smallest tercile: C1 {100*W[small].sum(axis=1).mean():.2f}%  "
      f"1/N {100*len(small)/N:.2f}%  active {100*a:+.2f}pp")
print(f"observed excess {100*nw['mean']*TRADING_DAYS:+.2f}% p.a., NW t {nw['t']:.2f}\n")

rows = []
for h in (0, 1, 2, 3, 4, 5, 7.5, 10, 15, 20):
    shift = -(h / 100) * a / TRADING_DAYS
    m = nw["mean"] + shift
    rows.append({"haircut_pct_pa": h, "excess_pct_pa": 100 * m * TRADING_DAYS, "nw_t": m / se_daily})
tab = pd.DataFrame(rows)
print(tab.round(3).to_string(index=False))

be_sig = (nw["mean"] - 1.645 * se_daily) * TRADING_DAYS / (a / TRADING_DAYS) / TRADING_DAYS * 100
be_zero = nw["mean"] * TRADING_DAYS / a * 100 / TRADING_DAYS * TRADING_DAYS
print(f"\nhaircut that removes significance at one-sided 5% (t = 1.645): {be_sig:.1f}% a year on every small-tercile name")
print(f"haircut that removes the entire excess: {be_zero:.1f}% a year")

summ = {"n_stocks": N, "n_small": len(small), "mean_weight_small_C1_pct": 100 * float(W[small].sum(axis=1).mean()),
        "mean_weight_small_EW_pct": 100 * len(small) / N, "active_weight_small_pp": 100 * a,
        "observed_excess_pct_pa": 100 * nw["mean"] * TRADING_DAYS, "observed_t": nw["t"],
        "breakeven_haircut_significance_pct_pa": float(be_sig),
        "breakeven_haircut_zero_pct_pa": float(be_zero),
        "table": rows}
(OUT / "survivorship_haircut.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
tab.to_csv(OUT / "survivorship_haircut.csv", index=False)
