"""Each of the five days the symmetric rule would zero, examined individually.

A mechanical +100% threshold is not a corporate-action adjustment. It can zero a
genuine return as easily as a splice, so every flagged day needs a cause before
the correction can be defended. This prints the price path around each one, the
behaviour of the series before and after, and the diagnostics that separate a
share-class break from a real move:

  a splice shows a price level that changes by orders of magnitude and stays
  changed, usually with the pre-break series decaying towards zero;
  a genuine move shows a jump of ordinary magnitude that the subsequent path
  does not treat as a new scale.
"""
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "us_confirm_raw"
OUT = HERE / "results" / "flagged_day_forensics.json"

CASES = [
    ("ASTH", "2015-04-29"),
    ("ASTH", "2016-12-01"),
    ("MARA", "2017-11-24"),
    ("CHRD", "2020-04-23"),
    ("CHRD", "2020-11-20"),
]


def main():
    out = {}
    for tic, day in CASES:
        df = pd.read_csv(RAW / f"{tic}.csv", index_col=0, parse_dates=True)
        s = df["Close"]
        d = pd.Timestamp(day)
        i = s.index.get_loc(d)
        win = s.iloc[max(0, i - 6):i + 7]
        r = s.pct_change()

        pre = s.iloc[max(0, i - 60):i]          # 60 sessions before
        post = s.iloc[i:i + 60]                 # 60 sessions from the event
        ratio = float(post.median() / pre.median()) if pre.median() else float("nan")
        key = f"{tic} {day}"
        out[key] = {
            "return_on_day": round(float(r.iloc[i]), 4),
            "close_before": round(float(s.iloc[i - 1]), 4),
            "close_on_day": round(float(s.iloc[i]), 4),
            "median_close_60d_before": round(float(pre.median()), 4),
            "median_close_60d_after": round(float(post.median()), 4),
            "level_ratio_after_over_before": round(ratio, 1),
            "pre_window_total_return_pct": round(float(pre.iloc[-1] / pre.iloc[0] - 1) * 100, 1),
            "next_5d_abs_returns": [round(float(x), 3) for x in r.iloc[i + 1:i + 6]],
        }
        print(f"\n=== {key}  return {r.iloc[i]:+.2%} ===")
        print(f"  close {s.iloc[i-1]:.4f} -> {s.iloc[i]:.4f}")
        print(f"  median close, 60 sessions before {pre.median():.4f}, after {post.median():.4f}"
              f"   ratio {ratio:,.1f}x")
        print(f"  the 60 sessions before moved {float(pre.iloc[-1]/pre.iloc[0]-1)*100:+.1f}%")
        print("  path:")
        for dt, v in win.items():
            mark = "  <<<" if dt == d else ""
            print(f"     {dt.date()}  {v:12.4f}{mark}")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
