"""A verified corporate-action treatment, replacing the mechanical threshold.

The forensics show the symmetric +100% rule is the wrong instrument. Of the five
days it zeroes:

  CHRD 2020-11-20  a genuine share-class break. Oasis Petroleum emerged from
                   Chapter 11 on 19 November 2020, the old equity was cancelled
                   and new stock began trading as OAS on 20 November; the ticker
                   became CHRD only after the July 2022 merger with Whiting. The
                   price level moves 229x and stays there. The series spans two
                   different securities, so the return across the break is not
                   defined.
  ASTH 2015-04-28/29 and 2016-11-30/12-01
                   isolated bad prints, not corporate actions: the close drops to
                   a tenth and returns to the prior level within one to three
                   sessions, with the level before and after unchanged (1.3x and
                   2.1x over sixty sessions). The threshold rule zeroes the
                   recovery leg and leaves the spurious crash, which is worse
                   than doing nothing.
  MARA 2017-11-24  genuine. Marathon's bitcoin-mining pivot during the 2017
                   crypto boom; the price does not revert (2.5x sixty sessions
                   later) and the sixty sessions before it rose 47%.
  CHRD 2020-04-23  genuine. A distressed exploration-and-production name bouncing
                   in the week oil futures went negative; the price does not
                   revert.

Treatment applied here:
  - CHRD is excluded from the universe. Under a correct reading its pre-break
    history belongs to a cancelled security, which leaves the surviving series
    short of the 95% coverage the frozen universe rule requires.
  - the two ASTH bad prints are replaced by interpolation, which removes the
    spurious crash and the spurious recovery together.
  - MARA and CHRD 2020-04-23 are left alone, because they are real.
"""
import json
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

import confirmation_test as C

BAD_PRINTS = {("ASTH", "2015-04-28"), ("ASTH", "2016-11-30")}
EXCLUDE = {"CHRD"}


def panel_vca(end="2026-08-01"):
    u = pd.read_csv(C.RAW / "_universe.csv")
    tickers = [t for t in sorted(u.loc[u.included, "ticker"].tolist()) if t not in EXCLUDE]
    closes, vols = {}, {}
    n_fixed = 0
    for t in tickers:
        df = pd.read_csv(C.RAW / f"{t}.csv", index_col=0, parse_dates=True)
        df = df.loc[(df.index >= "2015-01-01") & (df.index < end)]
        cl = df["Close"].copy()
        for tic, day in BAD_PRINTS:
            if tic != t:
                continue
            d = pd.Timestamp(day)
            if d in cl.index:
                cl.loc[d] = np.nan            # drop the bad print, interpolate across it
                n_fixed += 1
        closes[t] = cl.interpolate(limit_area="inside")
        vols[t] = df["Volume"]
    close = pd.DataFrame(closes).sort_index()
    close = close.loc[close.notna().mean(axis=1) >= 0.5]
    close = close.ffill(limit=5).dropna(axis=0, how="any")
    volume = (pd.DataFrame(vols).reindex(close.index)
              .reindex(columns=close.columns).ffill(limit=5).fillna(0.0))
    returns = close.pct_change().dropna()
    # the declared one-sided amendment still applies to everything else
    flag = (returns < -0.50) & (returns.shift(-1).abs() < 0.10)
    n_flag = int(flag.values.sum())
    returns = returns.mask(flag, 0.0)
    first = close.iloc[[0]]
    close = pd.concat([first, first.iloc[0] * (1.0 + returns).cumprod()])
    return {"close": close.loc[returns.index], "returns": returns,
            "volume": volume.loc[returns.index], "n_flagged": n_flag,
            "n_bad_prints_fixed": n_fixed, "n_excluded": len(EXCLUDE)}


if __name__ == "__main__":
    os.environ["CONFIRM_VCA"] = "1"
    p = panel_vca()
    r = p["returns"]
    print(f"universe after verified treatment: {r.shape[1]} names, {r.shape[0]} days")
    print(f"  CHRD excluded, {p['n_bad_prints_fixed']} ASTH bad prints interpolated")
    print(f"  one-sided amendment still flags {p['n_flagged']} days")
    up = (r > 1.00) & (r.shift(-1).abs() < 0.10)
    rem = [(d.date().isoformat(), t, round(float(r.loc[d, t]), 2))
           for d, t in up.stack().loc[lambda x: x].index]
    print(f"  remaining days above +100% beside a quiet day: {len(rem)} {rem}")
    print(f"  largest single-day return anywhere now: {float(r.stack().max()):+.2f}")
