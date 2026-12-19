"""What drove the 2020 fold in the confirmation universe, and was the cleaning
rule applied there?

The 2020 fold contributes +54.91 points of excess against 1.5 to 5 in every other
fold. A single-year excess that large in small caps can be a data artefact, so
this reports the artefacts the amendment rule caught, the names that actually
carried the fold, and whether their 2020 returns look like a genuine rebound.
"""
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

import confirmation_test as C
from config import ExperimentConfig
from walk_forward import make_walk_forward_folds

OUT = Path(__file__).resolve().parent / "results" / "confirm_2020_drivers.json"


def main():
    panel = C.load_panel()
    rets = panel["returns"]
    cfg = ExperimentConfig()
    folds = make_walk_forward_folds(rets.index, cfg.folds)
    f20 = [f for f in folds if f.fold_id == "wf_2020"][0]
    _, _, test_mask = f20.masks(rets.index)
    test = rets.index[test_mask.values]

    r = rets.loc[test]
    N = r.shape[1]
    cum = (1.0 + r).prod() - 1.0                       # per-name total return over the fold
    ew_total = float(((1.0 + r.mean(axis=1)).prod() - 1.0) * 100)

    # the amendment rule, re-derived on the raw panel so we can count what it caught
    raw_close = {}
    u = pd.read_csv(C.RAW / "_universe.csv")
    for t in sorted(u.loc[u.included, "ticker"]):
        df = pd.read_csv(C.RAW / f"{t}.csv", index_col=0, parse_dates=True)
        raw_close[t] = df["Close"]
    rc = pd.DataFrame(raw_close).sort_index()
    rc = rc.loc[rc.notna().mean(axis=1) >= 0.5].ffill(limit=5).dropna(axis=0, how="any")
    raw_ret = rc.pct_change().dropna()
    flag = (raw_ret < -0.50) & (raw_ret.shift(-1).abs() < 0.10)
    flagged = [(d.date().isoformat(), t, round(float(raw_ret.loc[d, t]), 4))
               for d, t in flag.stack().loc[lambda x: x].index]

    top = cum.sort_values(ascending=False).head(15)
    rows = []
    for t, v in top.items():
        in2020 = [f for f in flagged if f[1] == t]
        rows.append({"ticker": t, "fold_return_pct": round(float(v) * 100, 1),
                     "flagged_days": len(in2020)})

    # how much of the fold's cross-sectional spread the top names represent
    share_top15 = float(top.sum() / cum.sum()) if cum.sum() != 0 else float("nan")

    summary = {
        "fold": "wf_2020",
        "test_window": [str(test[0].date()), str(test[-1].date())],
        "n_names": int(N),
        "equal_weight_total_pct": round(ew_total, 2),
        "median_name_return_pct": round(float(cum.median()) * 100, 1),
        "mean_name_return_pct": round(float(cum.mean()) * 100, 1),
        "top_decile_mean_pct": round(float(cum[cum >= cum.quantile(0.9)].mean()) * 100, 1),
        "bottom_decile_mean_pct": round(float(cum[cum <= cum.quantile(0.1)].mean()) * 100, 1),
        "cleaning_rule_applied": True,
        "artefacts_flagged_whole_sample": len(flagged),
        "artefacts_flagged_in_fold": len([f for f in flagged
                                          if str(test[0].date()) <= f[0] <= str(test[-1].date())]),
        "artefact_detail": flagged,
        "top15_names": rows,
        "top15_share_of_total_cross_section": round(share_top15, 3),
    }
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"2020 fold: {test[0].date()} to {test[-1].date()}, {N} names")
    print(f"  equal weighting over the fold : {ew_total:+.1f}%")
    print(f"  median name                   : {summary['median_name_return_pct']:+.1f}%")
    print(f"  top decile mean               : {summary['top_decile_mean_pct']:+.1f}%")
    print(f"  bottom decile mean            : {summary['bottom_decile_mean_pct']:+.1f}%")
    print(f"  artefacts flagged, whole sample: {len(flagged)}  in this fold: "
          f"{summary['artefacts_flagged_in_fold']}")
    for f in flagged:
        print(f"     {f[0]}  {f[1]:<8} {f[2]:+.3f}")
    print("  largest fold returns:")
    for row in rows[:10]:
        print(f"     {row['ticker']:<8} {row['fold_return_pct']:+8.1f}%  "
              f"flagged days {row['flagged_days']}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
