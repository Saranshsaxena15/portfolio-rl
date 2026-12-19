"""Publication-ready master results table: metrics + significance stars,
replacing the deck's page-9 table (which had no significance annotation at
all) with one that does.
"""
from __future__ import annotations

import pandas as pd

from config import TABLE_DIR, ensure_dirs

OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "tables"

STRATEGIES = [
    "V2 Alpha Vol Target", "HRP Alpha Tilt", "Residual Alpha Vol Target",
    "Sparse Conv Vol Target", "V2 Alpha Tilt", "Residual Alpha Tilt",
    "Sparse Conviction Tilt", "V2 Sparse Tilt", "HRP", "Equal Weight",
    "Risk Parity", "Minimum Variance", "Real NIFTY50 Index",
]


def stars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def main() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(TABLE_DIR / "walk_forward_metrics.csv", index_col=0)

    nifty_tests = pd.read_csv(OUT_DIR / "flagship_vs_price_and_tri_benchmark.csv")
    hrp_vs_all = pd.read_csv(TABLE_DIR / "publication_final_vs_all_baseline_tests.csv")
    v2_vs_all = pd.read_csv(OUT_DIR / "flagship_v2_vs_all_baseline_tests.csv")

    def p_vs_nifty_tri(strategy: str) -> float:
        row = nifty_tests[(nifty_tests["Strategy"] == strategy) & (nifty_tests["Benchmark"] == "TRI Proxy (NIFTYBEES.NS)")]
        if not row.empty:
            return float(row.iloc[0]["Newey-West p"])
        if strategy == "HRP Alpha Tilt":
            r = hrp_vs_all[hrp_vs_all["Baseline"] == "Real NIFTY50 Index"]
            return float(r.iloc[0]["Newey-West p"]) if not r.empty else float("nan")
        return float("nan")

    rows = []
    for strat in STRATEGIES:
        if strat not in metrics.index:
            continue
        m = metrics.loc[strat]
        p_nifty = p_vs_nifty_tri(strat)
        rows.append({
            "Strategy": strat,
            "Sharpe": round(float(m["Sharpe"]), 4),
            "CAGR": f"{float(m['CAGR'])*100:.2f}%",
            "Ann. Vol": f"{float(m['Annual Vol'])*100:.2f}%",
            "Max DD": f"{float(m['Max Drawdown'])*100:.2f}%",
            "Calmar": round(float(m["Calmar"]), 3),
            "p vs TRI-proxy benchmark": f"{p_nifty:.3f}{stars(p_nifty)}" if not pd.isna(p_nifty) else "n/a",
        })
    df = pd.DataFrame(rows).sort_values("Sharpe", ascending=False)
    df.to_csv(OUT_DIR / "master_results_table_with_significance.csv", index=False)
    with open(OUT_DIR / "master_results_table_with_significance.md", "w", encoding="utf-8") as f:
        f.write("# Master Results Table (significance-annotated)\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n\n`*** p<0.01, ** p<0.05, * p<0.10` (Newey-West, vs NIFTY50 TRI-proxy benchmark, unadjusted for multiple comparisons — see Holm/BH columns in flagship_v2_vs_all_baseline_tests.csv / publication_final_vs_all_baseline_tests.csv for family-wise-corrected p-values).\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
