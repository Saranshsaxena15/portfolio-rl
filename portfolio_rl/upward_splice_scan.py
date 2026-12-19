"""Does the one-sided cleaning rule miss an upward splice in the Indian data too?

The amendment rule carried through both portfolio studies zeroes a single-day
fall below -50% whose neighbour is quiet. It cannot catch the mirror image: a
reorganisation or re-listing that splices a new share price onto an old penny
price, which is what CHRD does in the confirmation universe.

This applies the symmetric counterpart -- a single-day gain above +100% whose
neighbour is quiet -- to every universe the paper uses, and reports what it finds
before anything is re-run.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "upward_splice_scan.json"

UNIVERSES = {
    "study2_india_nifty500": (HERE / "data/nifty500_raw", "_universe.csv"),
    "study1_india_49": (HERE / "data/raw", None),
    "study1_us_49": (HERE / "data/us_market", None),
    "confirmation_us_755": (HERE / "data/us_confirm_raw", "_universe.csv"),
}
UP, DOWN, QUIET = 1.00, -0.50, 0.10


def load(folder, uni):
    if uni and (folder / uni).exists():
        u = pd.read_csv(folder / uni)
        tickers = sorted(u.loc[u.included, "ticker"].tolist())
    else:
        tickers = sorted(p.stem for p in folder.glob("*.csv") if not p.stem.startswith("_"))
    closes = {}
    for t in tickers:
        f = folder / f"{t}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f, index_col=0, parse_dates=True)
        df = df.loc[(df.index >= "2015-01-01") & (df.index < "2026-08-01")]
        if len(df):
            closes[t] = df["Close"]
    close = pd.DataFrame(closes).sort_index()
    close = close.loc[close.notna().mean(axis=1) >= 0.5]
    close = close.ffill(limit=5).dropna(axis=0, how="any")
    return close.pct_change().dropna()


def main():
    report = {}
    for name, (folder, uni) in UNIVERSES.items():
        if not folder.exists():
            print(f"{name}: folder missing, skipped")
            continue
        r = load(folder, uni)
        up = (r > UP) & (r.shift(-1).abs() < QUIET)
        down = (r < DOWN) & (r.shift(-1).abs() < QUIET)
        ups = [(d.date().isoformat(), t, round(float(r.loc[d, t]), 3))
               for d, t in up.stack().loc[lambda x: x].index]
        downs = [(d.date().isoformat(), t, round(float(r.loc[d, t]), 3))
                 for d, t in down.stack().loc[lambda x: x].index]
        # the largest single-day gain anywhere, caught or not
        mx = r.stack().nlargest(5)
        report[name] = {
            "n_names": int(r.shape[1]), "n_days": int(r.shape[0]),
            "upward_splices_caught_by_symmetric_rule": len(ups),
            "upward_detail": ups,
            "downward_flags_existing_rule": len(downs),
            "largest_single_day_gains": [
                {"date": str(i[0].date()), "ticker": i[1], "return": round(float(v), 3)}
                for i, v in mx.items()],
        }
        print(f"\n=== {name}: {r.shape[1]} names, {r.shape[0]} days ===")
        print(f"  existing one-sided rule flags : {len(downs)}")
        print(f"  symmetric rule would also flag: {len(ups)}")
        for d, t, v in ups:
            print(f"      UP   {d}  {t:<14} {v:+.2f}")
        print("  largest single-day gains in the panel:")
        for i, v in mx.items():
            print(f"      {str(i[0].date())}  {i[1]:<14} {float(v):+.2f}")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
