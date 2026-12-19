"""Download the frozen-confirmation universe: S&P MidCap 400 + SmallCap 600.

Run after PROTOCOL.md was written and hashed. Same source and adjustment as the
rest of the paper: Yahoo Finance with corporate-action adjustment. Resumable --
a ticker already on disk is skipped.
"""
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import pandas as pd
import yfinance as yf

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = DATA / "us_confirm_raw"
OUT.mkdir(parents=True, exist_ok=True)

START, END = "2015-01-01", "2026-08-01"
BATCH = 40


def tickers():
    seen, out = set(), []
    for f in ("_SP400_list.txt", "_SP600_list.txt"):
        for line in (DATA / f).read_text(encoding="utf-8").splitlines():
            t = line.strip().upper().replace(".", "-")     # BRK.B -> BRK-B for Yahoo
            if t and t not in seen and t.isascii():
                seen.add(t)
                out.append(t)
    return sorted(out)


def main():
    ts = tickers()
    todo = [t for t in ts if not (OUT / f"{t}.csv").exists()]
    print(f"{len(ts)} tickers, {len(todo)} to fetch", flush=True)

    got = fail = 0
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        try:
            df = yf.download(chunk, start=START, end=END, progress=False,
                             auto_adjust=True, group_by="ticker", threads=True)
        except Exception as e:
            print(f"  batch {i // BATCH} failed: {type(e).__name__}", flush=True)
            time.sleep(5)
            continue
        for t in chunk:
            try:
                sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                sub = sub.dropna(how="all")
                if len(sub) < 200:
                    fail += 1
                    continue
                sub = sub[["Open", "High", "Low", "Close", "Volume"]]
                sub.index.name = "Date"
                sub.to_csv(OUT / f"{t}.csv")
                got += 1
            except Exception:
                fail += 1
        print(f"  {i + len(chunk):>4}/{len(todo)}  saved {got}  skipped {fail}", flush=True)
        time.sleep(1.0)

    print(f"\ndone: {got} saved, {fail} unusable, {len(list(OUT.glob('*.csv')))} on disk", flush=True)


if __name__ == "__main__":
    main()
