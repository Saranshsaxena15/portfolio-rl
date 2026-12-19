"""Fetch a SECOND MARKET for out-of-sample replication.

Choice of market: US large-cap (S&P 500 constituents already listed in
data/sp500_raw/). Rationale — a broader *Indian* universe (BSE 500) is not an
independent replication: same market, overlapping constituents, same macro
drivers, so its errors are highly correlated with the original result. The US
large-cap market is the harder and more informative test: it is the most
heavily researched, most efficient equity market in the world. A momentum-tilt
strategy that survives there is far more credible than one that only works in
a single emerging market.

Protocol is held IDENTICAL to the Indian study: same walk-forward folds
(expanding window, annual test years 2020-2025), same alpha model, same tilt
parameters, same 11bps cost. Nothing is re-tuned for this market. The result
is reported exactly as it lands — a failed replication is a publishable and
informative outcome, not something to iterate away.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from config import PACKAGE_DIR

SRC_DIR = PACKAGE_DIR / "data" / "sp500_raw"
OUT_DIR = PACKAGE_DIR / "data" / "us_market"
START, END = "2014-01-01", "2026-08-02"
BENCH = ["^GSPC", "SPY"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.copy()
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[~df.index.isna()]
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[cols]
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["Close"]).sort_index()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tickers = sorted(p.stem for p in SRC_DIR.glob("*.csv")) + BENCH
    ok, failed = [], []
    for i, t in enumerate(tickers, 1):
        safe = t.replace("^", "_")
        path = OUT_DIR / f"{safe}.csv"
        if path.exists():
            ex = clean(pd.read_csv(path, index_col=0, parse_dates=True))
            if not ex.empty and ex.index.min() <= pd.Timestamp("2015-01-06") and ex.index.max() >= pd.Timestamp("2026-07-01"):
                ok.append(t)
                print(f"[{i}/{len(tickers)}] {t}: cached {ex.index.min().date()}..{ex.index.max().date()}")
                continue
        for attempt in range(4):
            try:
                df = yf.download(t, start=START, end=END, auto_adjust=True, progress=False, threads=False)
                if df is not None and not df.empty:
                    df = clean(df)
                    df.to_csv(path)
                    ok.append(t)
                    print(f"[{i}/{len(tickers)}] {t}: {len(df)} rows {df.index.min().date()}..{df.index.max().date()}")
                    break
            except Exception as exc:
                print(f"   retry {attempt+1} {t}: {exc}")
            time.sleep(3 * (attempt + 1))
        else:
            failed.append(t)
            print(f"[{i}/{len(tickers)}] {t}: FAILED")
        time.sleep(1.0)
    print(f"\nOK {len(ok)}  FAILED {len(failed)}")
    if failed:
        print("failed:", failed)


if __name__ == "__main__":
    main()
