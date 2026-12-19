"""Fetch the broad Indian universe fixed in PREREGISTRATION.md (NIFTY 500
constituents as of the download date) from Yahoo Finance, 2015-01-01 to
2026-08-01, into data/nifty500_raw/.  Applies the pre-registered inclusion
rule mechanically and writes the resulting universe to
data/nifty500_raw/_universe.csv with the reason each excluded ticker failed.
"""
from __future__ import annotations

import io, sys, time, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_DIR
from data_pipeline import clean_ohlcv

OUT = DATA_DIR / "nifty500_raw"
OUT.mkdir(parents=True, exist_ok=True)
START, END = "2015-01-01", "2026-08-01"
COVERAGE_MIN = 0.95          # share of NSE trading days 2015-2025 with a price
MAX_GAP_DAYS = 5             # longer gaps -> excluded
MIN_MEDIAN_TRADED_VALUE = 1e7  # INR 1 crore, median over 2019


def constituent_list() -> pd.DataFrame:
    url = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"})
    with urllib.request.urlopen(req, timeout=60) as r:
        txt = r.read().decode("utf-8", "ignore")
    df = pd.read_csv(io.StringIO(txt))
    df.to_csv(OUT / "_nifty500_list_as_downloaded.csv", index=False)
    return df


def download(tickers):
    import yfinance as yf
    yf.set_tz_cache_location(str(OUT / "_tz_cache"))
    done = 0
    for i in range(0, len(tickers), 25):
        batch = [t for t in tickers[i:i + 25] if not (OUT / f"{t}.csv").exists()]
        if not batch:
            continue
        try:
            data = yf.download(batch, start=START, end=END, auto_adjust=True, progress=False, group_by="ticker", threads=True)
        except Exception as e:
            print("  batch failed:", e); time.sleep(5); continue
        for t in batch:
            try:
                df = data[t] if len(batch) > 1 else data
                df = clean_ohlcv(df)
                if len(df) > 30:
                    df.to_csv(OUT / f"{t}.csv"); done += 1
            except Exception:
                pass
        print(f"  {min(i + 25, len(tickers))}/{len(tickers)} requested, {done} saved", flush=True)
        time.sleep(1.0)


def apply_rule():
    nse = pd.read_csv(OUT / "_nifty500_list_as_downloaded.csv")
    # NSE trading calendar 2015-2025: union of dates across all downloaded files
    frames = {}
    for p in sorted(OUT.glob("*.NS.csv")):
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        frames[p.stem] = df
    all_days = pd.DatetimeIndex(sorted(set().union(*[set(df.index) for df in frames.values()])))
    cal = all_days[(all_days >= "2015-01-01") & (all_days <= "2025-12-31")]
    # keep days on which at least 50% of files have a price (removes odd non-trading dates)
    counts = pd.Series(0, index=cal)
    for df in frames.values():
        counts = counts.add(pd.Series(1, index=df.index).reindex(cal).fillna(0), fill_value=0)
    cal = cal[counts >= 0.5 * len(frames)]
    rows = []
    for sym in nse["Symbol"]:
        t = f"{sym}.NS"
        if t not in frames:
            rows.append((t, False, "no data")); continue
        df = frames[t]
        w = df.loc[(df.index >= "2015-01-01") & (df.index <= "2025-12-31")]
        cov = w.index.isin(cal).sum() / len(cal)
        present = pd.Series(1, index=w.index).reindex(cal).fillna(0).values
        # longest run of missing days
        gap, longest = 0, 0
        for v in present:
            gap = gap + 1 if v == 0 else 0; longest = max(longest, gap)
        tv = (w.loc["2019", "Close"] * w.loc["2019", "Volume"]).median() if "2019" in set(w.index.year.astype(str)) or (w.index.year == 2019).any() else 0.0
        ok = cov >= COVERAGE_MIN and longest <= MAX_GAP_DAYS and tv >= MIN_MEDIAN_TRADED_VALUE
        reason = "included" if ok else ("coverage" if cov < COVERAGE_MIN else "gap" if longest > MAX_GAP_DAYS else "liquidity")
        rows.append((t, ok, reason, round(cov, 3), int(longest), float(tv)))
    uni = pd.DataFrame(rows, columns=["ticker", "included", "reason", "coverage", "longest_gap", "median_traded_value_2019"][:len(rows[0])] if rows else [])
    uni = pd.DataFrame([r + (None,) * (6 - len(r)) for r in rows], columns=["ticker", "included", "reason", "coverage", "longest_gap", "median_traded_value_2019"])
    uni.to_csv(OUT / "_universe.csv", index=False)
    print("universe:", int(uni.included.sum()), "included of", len(uni), "|", uni.reason.value_counts().to_dict())
    return uni


if __name__ == "__main__":
    nse = constituent_list()
    tickers = [f"{s}.NS" for s in nse["Symbol"].astype(str)]
    print(len(tickers), "tickers from the NSE list")
    download(tickers)
    apply_rule()
