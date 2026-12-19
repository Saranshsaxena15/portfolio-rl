"""Assemble FINAL_RESULTS/ — every figure and table intended for the paper,
renamed to paper figure/table numbers, with a README index.

Only artifacts that survived verification are included. Anything superseded
by a correction (e.g. the original uncorrected benchmark comparison) is
deliberately excluded.
"""
from __future__ import annotations

import json
import shutil

import pandas as pd

from config import PACKAGE_DIR, RESULTS_DIR

SRC_PLOTS = RESULTS_DIR / "q1_addendum" / "plots"
SRC_TABLES = RESULTS_DIR / "q1_addendum" / "tables"
SRC_REPORTS = RESULTS_DIR / "q1_addendum"
OLD_PLOTS = RESULTS_DIR / "plots"
OLD_TABLES = RESULTS_DIR / "tables"

FINAL = PACKAGE_DIR.parent / "FINAL_RESULTS"

FIGURES = [
    ("Fig01_cumulative_wealth_vs_benchmarks.png", SRC_PLOTS / "wealth_price_vs_tri_benchmark.png",
     "Cumulative wealth: strategies vs NIFTY 50 price index vs dividend-reinvested TRI proxy, 2020-2025."),
    ("Fig02_wealth_with_bootstrap_bands.png", SRC_PLOTS / "wealth_with_bootstrap_bands.png",
     "Cumulative wealth with 90% moving-block bootstrap confidence bands (block=20d)."),
    ("Fig03_per_fold_sharpe_heatmap.png", SRC_PLOTS / "per_fold_sharpe_heatmap.png",
     "Per-fold (per-year) Sharpe by strategy — regime consistency, including the 2025 underperformance."),
    ("Fig04_ablation_chain.png", SRC_PLOTS / "ablation_chain_sharpe.png",
     "Ablation chain with step-over-step significance; only step 1 (linear alpha tilt) is significant."),
    ("Fig05_placebo_test.png", SRC_PLOTS / "placebo_test.png",
     "PLACEBO TEST: real alpha vs 100 random signals pushed through identical tilt machinery."),
    ("Fig06_ic_by_horizon.png", SRC_PLOTS / "ic_by_horizon_with_error_bars.png",
     "Information coefficient by momentum horizon with cross-fold SEM (n=6 folds)."),
    ("Fig07_reality_check_null.png", SRC_PLOTS / "reality_check_null_distribution.png",
     "White's Reality Check null distribution vs observed best-of-N strategy."),
    ("Fig08_pbo_distribution.png", SRC_PLOTS / "pbo_logit_rank_distribution.png",
     "Probability of Backtest Overfitting (CSCV logit-rank distribution), PBO=0.50."),
    ("Fig09_cost_sensitivity.png", SRC_PLOTS / "cost_sensitivity_sweep.png",
     "Sharpe vs assumed transaction cost (5-50 bps); identifies cost-fragility of vol-targeted variants."),
    ("Fig10_market_comparison_scatter.png", SRC_PLOTS / "market_comparison_scatter.png",
     "Strategy vs 47 live investable Indian products (34 mutual funds, 13 ETFs/indices)."),
    ("Fig11_holdout_2026_wealth.png", SRC_PLOTS / "holdout_2026_wealth.png",
     "FROZEN pre-registered 2026 holdout (144 trading days unseen by any model)."),
    ("Fig12_gbt_feature_importance.png", SRC_PLOTS / "v2_real_feature_importance.png",
     "Real permutation feature importance for the GBT ranker (replaces uniform-weight fallback)."),
    ("Fig13_risk_return_frontier.png", SRC_PLOTS / "combined_strategy_frontier.png",
     "Risk-return frontier across all strategy variants including the combined cell."),
    ("Fig14_ppo_fair_comparison.png", SRC_PLOTS / "ppo_retrained_fair_comparison.png",
     "Properly retrained PPO (100k steps x 6 folds) vs baselines — RL negative result."),
    ("Fig15_core_baseline_sharpe.png", SRC_PLOTS / "flagship_v2_core_baseline_sharpe_comparison.png",
     "Flagship model vs core baselines, Sharpe comparison."),
]

TABLES = [
    ("Tab01_master_results_with_significance.csv", SRC_TABLES / "master_results_table_with_significance.csv",
     "Main results table with significance annotation vs TRI-proxy benchmark."),
    ("Tab02_ablation_chain_significance.csv", SRC_TABLES / "ablation_chain_with_significance.csv",
     "Ablation chain: Sharpe/CAGR/DD deltas with NW and bootstrap p-values per step."),
    ("Tab03_placebo_test.json", SRC_TABLES / "placebo_test.json",
     "Placebo test summary: real alpha vs random-signal null distribution."),
    ("Tab04_per_fold_breakdown.csv", SRC_TABLES / "per_fold_performance_breakdown.csv",
     "Per-fold Sharpe/CAGR/MaxDD for headline strategies and benchmark."),
    ("Tab05_flagship_vs_all_baselines.csv", SRC_TABLES / "flagship_v2_vs_all_baseline_tests.csv",
     "V2 flagship vs all baselines with Holm/BH multiple-testing corrections."),
    ("Tab06_hrp_alpha_tilt_vs_all_baselines.csv", OLD_TABLES / "publication_final_vs_all_baseline_tests.csv",
     "HRP Alpha Tilt vs all baselines with Holm/BH corrections."),
    ("Tab07_dsr_pbo_diagnostics.json", SRC_TABLES / "flagship_v2_dsr_pbo.json",
     "Deflated Sharpe Ratio and PBO diagnostics."),
    ("Tab08_reality_check_spa.json", SRC_TABLES / "flagship_v2_core_baseline_reality_spa.json",
     "White's Reality Check and SPA results vs core baselines."),
    ("Tab09_benchmark_price_vs_tri.csv", SRC_TABLES / "benchmark_price_vs_tri_gap.csv",
     "Price-index vs dividend-reinvested TRI benchmark gap (1.06pp/yr)."),
    ("Tab10_strategy_vs_both_benchmarks.csv", SRC_TABLES / "flagship_vs_price_and_tri_benchmark.csv",
     "Headline strategies tested against both benchmark definitions."),
    ("Tab11_ic_by_horizon.csv", SRC_TABLES / "ic_by_horizon_with_significance.csv",
     "IC by horizon with cross-fold SEM and t-statistics."),
    ("Tab12_cost_sensitivity.csv", SRC_TABLES / "cost_sensitivity_sweep.csv",
     "Sharpe/CAGR/MaxDD at 5/11/20/30/50 bps transaction cost."),
    ("Tab13_survivorship_leave_one_out.csv", SRC_TABLES / "survivorship_leave_one_out_idea.csv",
     "Survivorship sensitivity: universe with IDEA.NS excluded."),
    ("Tab14_gbt_feature_importance.csv", SRC_TABLES / "v2_real_permutation_importance_aggregate.csv",
     "Aggregated real permutation importance across folds."),
    ("Tab15_ppo_fair_comparison.csv", SRC_TABLES / "ppo_retrained_fair_comparison.csv",
     "Retrained PPO vs baselines."),
    ("Tab16_ppo_significance.csv", SRC_TABLES / "ppo_retrained_significance.csv",
     "PPO significance tests vs HRP / Equal Weight / NIFTY 50."),
    ("Tab17_holdout_2026_summary.csv", SRC_TABLES / "holdout_2026_summary.csv",
     "Frozen 2026 holdout performance summary."),
    ("Tab18_holdout_2026_primary_test.json", SRC_TABLES / "holdout_2026_primary_test.json",
     "Pre-registered primary hypothesis test on 2026 holdout."),
    ("Tab19_market_comparison_2020_2025.csv", SRC_TABLES / "market_comparison_2020_2025.csv",
     "Strategy vs 47 live products, 2020-2025 (includes fee-adjusted variants)."),
    ("Tab20_market_comparison_2026.csv", SRC_TABLES / "market_comparison_2026_holdout.csv",
     "Strategy vs 47 live products on the 2026 holdout."),
    ("Tab21_combined_strategy_ranking.csv", SRC_TABLES / "combined_strategy_full_ranking.csv",
     "Full ranking of all 31 strategy variants."),
    ("Tab22_fold_manifest.csv", OLD_TABLES / "fold_manifest.csv",
     "Walk-forward fold definitions (expanding window, annual test folds)."),
    ("Tab23_walk_forward_metrics.csv", OLD_TABLES / "walk_forward_metrics.csv",
     "Full metric table for every strategy, 2020-2025."),
    ("Tab24_walk_forward_net_returns.csv", OLD_TABLES / "walk_forward_net_returns.csv",
     "Daily net-of-cost return series for every strategy (reproducibility)."),
]

REPORTS = [
    ("R1_MASTER_REPORT.md", SRC_REPORTS / "Q1_ADDENDUM_MASTER_REPORT.md"),
    ("R2_corrected_methodology.md", SRC_REPORTS / "corrected_methodology.md"),
    ("R3_flagship_statistical_rigor.md", SRC_REPORTS / "flagship_v2_statistical_rigor_report.md"),
    ("R4_benchmark_correction.md", SRC_REPORTS / "tri_benchmark_correction_report.md"),
    ("R5_market_comparison.md", SRC_REPORTS / "market_comparison_report.md"),
]


def main() -> None:
    for sub in ("figures", "tables", "reports"):
        (FINAL / sub).mkdir(parents=True, exist_ok=True)

    fig_rows, tab_rows, missing = [], [], []
    for name, src, desc in FIGURES:
        if src.exists():
            shutil.copy2(src, FINAL / "figures" / name)
            fig_rows.append((name, desc))
        else:
            missing.append(str(src))
    for name, src, desc in TABLES:
        if src.exists():
            shutil.copy2(src, FINAL / "tables" / name)
            tab_rows.append((name, desc))
        else:
            missing.append(str(src))
    for name, src in REPORTS:
        if src.exists():
            shutil.copy2(src, FINAL / "reports" / name)
        else:
            missing.append(str(src))

    placebo = {}
    p = SRC_TABLES / "placebo_test.json"
    if p.exists():
        placebo = json.loads(p.read_text())

    lines = [
        "# FINAL_RESULTS — paper-ready figures, tables and reports",
        "",
        "Every artifact here was produced by a script in `portfolio_rl/` and traces to",
        "raw data. Nothing is hand-edited. Items superseded by a correction (e.g. the",
        "uncorrected price-index-only benchmark comparison) are deliberately excluded.",
        "",
        "## Figures",
        "",
        "| File | Content |",
        "|---|---|",
    ]
    lines += [f"| `figures/{n}` | {d} |" for n, d in fig_rows]
    lines += ["", "## Tables", "", "| File | Content |", "|---|---|"]
    lines += [f"| `tables/{n}` | {d} |" for n, d in tab_rows]
    lines += ["", "## Reports", "", "| File | Content |", "|---|---|"]
    lines += [
        "| `reports/R1_MASTER_REPORT.md` | Consolidated findings, corrections and claim boundaries |",
        "| `reports/R2_corrected_methodology.md` | Corrected data/benchmark/walk-forward/cost description |",
        "| `reports/R3_flagship_statistical_rigor.md` | Full test battery on the flagship model |",
        "| `reports/R4_benchmark_correction.md` | Price index vs dividend-reinvested TRI proxy |",
        "| `reports/R5_market_comparison.md` | Benchmarking vs 47 live investable products |",
        "",
    ]
    if placebo:
        lines += [
            "## Headline verification status",
            "",
            f"- Placebo test: real alpha Sharpe {placebo.get('real_sharpe', float('nan')):.4f} vs "
            f"random-signal mean {placebo.get('placebo_sharpe_mean', float('nan')):.4f} "
            f"(p = {placebo.get('p_value_sharpe', float('nan')):.4f}, n={placebo.get('placebo_n','?')})",
            f"- Verdict: {placebo.get('verdict','(pending)')}",
            "",
        ]
    if missing:
        lines += ["## Missing sources (not copied)", ""] + [f"- `{m}`" for m in missing] + [""]

    (FINAL / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"FINAL_RESULTS assembled at {FINAL}")
    print(f"  figures: {len(fig_rows)}   tables: {len(tab_rows)}   missing: {len(missing)}")
    for m in missing:
        print(f"  MISSING: {m}")


if __name__ == "__main__":
    main()
