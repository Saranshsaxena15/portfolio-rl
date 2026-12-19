"""Fetch genuinely-unseen 2026 data for the frozen out-of-sample test.

The existing cache was downloaded with cfg.end = 2026-01-01, so every file
stops at 2025-12-31. This re-downloads each ticker through today so that
Jan-Jul 2026 becomes available as a true holdout: data that did not exist
when any of the ~30 strategies in this project were designed or selected.

Writes to data/raw_2026/ rather than overwriting data/raw/, so the original
frozen snapshot used for all published results stays byte-identical and
reproducible.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from config import PACKAGE_DIR, NIFTY_RESEARCH_UNIVERSE

OUT_DIR = PACKAGE_DIR / "data" / "raw_2026"
START = "2015-01-01"
END = "2026-08-02"  # through today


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
    tickers = list(NIFTY_RESEARCH_UNIVERSE) + ["^NSEI", "NIFTYBEES.NS"]
    ok, failed = [], []
    for i, t in enumerate(tickers, 1):
        safe = t.replace("/", "_").replace("^", "_")
        path = OUT_DIR / f"{safe}.csv"
        if path.exists():
            existing = clean(pd.read_csv(path, index_col=0, parse_dates=True))
            if not existing.empty and existing.index.max() >= pd.Timestamp("2026-07-01"):
                ok.append(t)
                print(f"[{i}/{len(tickers)}] {t}: cached through {existing.index.max().date()}")
                continue
        for attempt in range(4):
            try:
                df = yf.download(t, start=START, end=END, auto_adjust=True, progress=False, threads=False)
                if df is not None and not df.empty:
                    df = clean(df)
                    df.to_csv(path)
                    ok.append(t)
                    n2026 = int((df.index >= pd.Timestamp("2026-01-01")).sum())
                    print(f"[{i}/{len(tickers)}] {t}: {len(df)} rows, {n2026} in 2026, last={df.index.max().date()}")
                    break
            except Exception as exc:
                print(f"  retry {attempt+1} for {t}: {exc}")
            time.sleep(3 * (attempt + 1))
        else:
            failed.append(t)
            print(f"[{i}/{len(tickers)}] {t}: FAILED")
        time.sleep(1.2)

    print(f"\nOK: {len(ok)}  FAILED: {len(failed)}")
    if failed:
        print("Failed tickers:", failed)


if __name__ == "__main__":
    main()
