"""Fetch real Indian large-cap mutual fund NAV histories (AMFI data via mfapi.in).

These are LIVE, REALISED returns of actual investable products — net of the
funds' expense ratios and real trading frictions. They are the honest
comparator set for "how does this strategy compare to what is actually
available in the market?"

Selection rule (fixed BEFORE seeing any performance, to avoid cherry-picking):
  - AMFI category match on large-cap / bluechip / top-100 / Nifty-50-index
  - DIRECT plan only (no distributor commission drag -> tougher comparator)
  - GROWTH option only (no IDCW payout distortion)
  - Indian equity only (explicitly excludes e.g. "US Bluechip")
  - Must have complete NAV coverage over the full 2020-01-01..2025-12-31 window

NOTE ON SURVIVORSHIP (works AGAINST our strategy, i.e. conservative):
funds that were wound up or merged during 2020-2025 drop out for lack of
coverage. The surviving set is therefore biased upward -- we are comparing
against the funds that did well enough to still exist. That makes it a
harder benchmark, not an easier one.
"""
from __future__ import annotations

import json
import re
import time

import pandas as pd
import requests

from config import PACKAGE_DIR

OUT_DIR = PACKAGE_DIR / "data" / "mutual_funds"
HEADERS = {"User-Agent": "Mozilla/5.0"}

INCLUDE = re.compile(r"(large\s*cap|largecap|bluechip|blue\s*chip|top\s*100|nifty\s*50)", re.I)
EXCLUDE = re.compile(r"(us\s+bluechip|u\.s\.|global|international|nasdaq|emerging\s+bluechip|debt|hybrid|arbitrage|bonus|idcw|dividend)", re.I)
REQUIRE = [re.compile(r"direct", re.I), re.compile(r"growth", re.I)]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    funds = requests.get("https://api.mfapi.in/mf", timeout=90, headers=HEADERS).json()
    sel = []
    for f in funds:
        n = f["schemeName"]
        if not INCLUDE.search(n) or EXCLUDE.search(n):
            continue
        if not all(p.search(n) for p in REQUIRE):
            continue
        sel.append(f)
    print(f"Selected {len(sel)} candidate schemes by pre-specified name rule")

    records = {}
    meta = []
    for i, f in enumerate(sel, 1):
        code = f["schemeCode"]
        path = OUT_DIR / f"{code}.csv"
        if path.exists():
            s = pd.read_csv(path, index_col=0, parse_dates=True)["nav"]
        else:
            try:
                r = requests.get(f"https://api.mfapi.in/mf/{code}", timeout=45, headers=HEADERS)
                d = r.json()
                rows = d.get("data", [])
                if not rows:
                    continue
                s = pd.Series(
                    {pd.to_datetime(x["date"], format="%d-%m-%Y"): float(x["nav"]) for x in rows if float(x["nav"]) > 0}
                ).sort_index()
                s.name = "nav"
                s.to_frame().to_csv(path)
            except Exception as exc:
                print(f"  [{i}] {code} FAIL {exc}")
                time.sleep(1.0)
                continue
            time.sleep(0.4)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        cov_start, cov_end = s.index.min(), s.index.max()
        if cov_start <= pd.Timestamp("2020-01-06") and cov_end >= pd.Timestamp("2025-12-20"):
            records[f["schemeName"]] = s
            meta.append({"schemeCode": code, "schemeName": f["schemeName"], "start": cov_start, "end": cov_end, "n": len(s)})
            print(f"  [{i}/{len(sel)}] KEEP {f['schemeName'][:70]} ({len(s)} navs)")
        else:
            print(f"  [{i}/{len(sel)}] drop (coverage {cov_start.date()}..{cov_end.date()})")

    if not records:
        raise SystemExit("No funds with full coverage.")
    nav = pd.DataFrame(records).sort_index()
    nav.to_csv(OUT_DIR / "_nav_panel.csv")
    pd.DataFrame(meta).to_csv(OUT_DIR / "_meta.csv", index=False)
    print(f"\nKept {nav.shape[1]} funds with full 2020-2025 coverage -> {OUT_DIR / '_nav_panel.csv'}")


if __name__ == "__main__":
    main()
