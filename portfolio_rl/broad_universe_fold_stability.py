"""Per-fold stability of the characteristic explanation (Study 2, Section 6.8).
Derived from the archived daily series; writes results/broad_universe/fold_stability.csv."""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
BU = HERE / "results" / "fair_oos" / "broad_universe"
sys.path.insert(0, str(HERE))
from stat_tests import newey_west_ttest

pooled = pd.read_csv(BU / "pooled_daily_returns.csv", index_col=0, parse_dates=True)
rules = pd.read_csv(BU / "rule_comparison_daily_returns.csv", index_col=0, parse_dates=True)
rows = []
for y, idx in pooled.groupby(pooled.index.year).groups.items():
    c1e = pooled.loc[idx, "C1"] - pooled.loc[idx, "EW"]
    rle = rules.loc[idx, "RULE_vol"] - pooled.loc[idx, "EW"]
    d = pooled.loc[idx, "C1"] - rules.loc[idx, "RULE_vol"]
    rows.append({"fold": y, "C1_vs_EW_pct": 100 * c1e.mean() * 252,
                 "vol_rule_vs_EW_pct": 100 * rle.mean() * 252,
                 "share_captured_pct": 100 * rle.mean() / c1e.mean(),
                 "C1_minus_rule_pct": 100 * d.mean() * 252,
                 "nw_t": newey_west_ttest(d)["t"],
                 "corr_daily_excess": c1e.corr(rle)})
df = pd.DataFrame(rows)
df.to_csv(BU / "fold_stability.csv", index=False)
print(df.round(2).to_string(index=False))
