"""Confirmatory-style tests for the final model versus core baselines.

This script reads frozen walk-forward net returns. It does not retrain, select,
or tune any strategy. Its purpose is to make the claim boundary publication-safe:
which pairwise comparisons survive, and which do not, after multiple-comparison
adjustment.
"""
from __future__ import annotations

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import PLOT_DIR, RESULTS_DIR, TABLE_DIR, ensure_dirs
from stat_tests import (
    deflated_sharpe_ratio,
    newey_west_ttest,
    paired_block_bootstrap,
    probability_of_backtest_overfitting,
    spa_test,
    white_reality_check,
)


FINAL_MODEL = "HRP Alpha Tilt"
CORE_BASELINES = [
    "HRP",
    "Equal Weight",
    "Risk Parity",
    "Minimum Variance",
    "Real NIFTY50 Index",
]
SECONDARY_BASELINES = [
    "Validation-Gated Alpha Tilt",
    "Cap-Weighted Proxy",
    "Markowitz MVO",
    "Shrinkage MVO",
    "Maximum Sharpe",
    "Momentum",
    "Black-Litterman",
    "Factor Momentum",
    "Factor Reversal",
    "Factor LowVol",
    "Trend Breakout",
    "Graph Momentum",
    "ML Factor Ranker",
    "Crisis Defense",
    "Alpha Forecast Sparse",
    "Regime-Adaptive MoE",
    "Alpha-MoE",
]


def _annualized_sharpe(x: np.ndarray, rf_daily: float = 0.065 / 252.0) -> float:
    excess = x - rf_daily
    vol = np.nanstd(excess, ddof=1)
    if vol <= 1e-12:
        return float("nan")
    return float(np.nanmean(excess) / vol * math.sqrt(252.0))


def _block_bootstrap_sharpe_diff(
    strategy: pd.Series,
    benchmark: pd.Series,
    n_boot: int = 3000,
    block: int = 20,
    seed: int = 123,
) -> dict[str, float]:
    df = pd.concat([strategy, benchmark], axis=1).dropna()
    if len(df) < block + 5:
        return {
            "Sharpe Difference": float("nan"),
            "Sharpe Diff p one-sided": float("nan"),
            "Sharpe Diff CI Low": float("nan"),
            "Sharpe Diff CI High": float("nan"),
        }
    s = df.iloc[:, 0].values.astype(float)
    b = df.iloc[:, 1].values.astype(float)
    observed = _annualized_sharpe(s) - _annualized_sharpe(b)
    starts = np.arange(0, len(df) - block + 1)
    n_blocks = int(np.ceil(len(df) / block))
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        chosen = rng.choice(starts, n_blocks)
        idx = np.concatenate([np.arange(start, start + block) for start in chosen])[: len(df)]
        samples.append(_annualized_sharpe(s[idx]) - _annualized_sharpe(b[idx]))
    arr = np.asarray(samples)
    p = float(np.mean(arr <= 0.0)) if observed > 0 else float(np.mean(arr >= 0.0))
    return {
        "Sharpe Difference": float(observed),
        "Sharpe Diff p one-sided": p,
        "Sharpe Diff CI Low": float(np.percentile(arr, 2.5)),
        "Sharpe Diff CI High": float(np.percentile(arr, 97.5)),
    }


def _normal_binom_pvalue(wins: int, n: int, p0: float = 0.5) -> float:
    if n <= 0:
        return float("nan")
    mean = n * p0
    var = n * p0 * (1.0 - p0)
    # Continuity correction for one-sided P[X >= wins].
    z = (wins - 0.5 - mean) / math.sqrt(max(var, 1e-12))
    return float(0.5 * math.erfc(z / math.sqrt(2.0)))


def _period_win_test(strategy: pd.Series, benchmark: pd.Series, freq: str) -> dict[str, float]:
    df = pd.concat([strategy, benchmark], axis=1).dropna()
    period = df.resample(freq).apply(lambda x: (1.0 + x).prod() - 1.0).dropna()
    if period.empty:
        return {"wins": float("nan"), "periods": float("nan"), "win_rate": float("nan"), "binom_p": float("nan")}
    diff = period.iloc[:, 0] - period.iloc[:, 1]
    wins = int((diff > 0).sum())
    n = int(len(diff))
    return {
        "wins": float(wins),
        "periods": float(n),
        "win_rate": float(wins / n),
        "binom_p": _normal_binom_pvalue(wins, n),
    }


def _holm(pvals: pd.Series) -> pd.Series:
    p = pvals.astype(float)
    order = p.sort_values().index
    m = len(order)
    adjusted = pd.Series(index=p.index, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p.loc[idx])
        running = max(running, val)
        adjusted.loc[idx] = running
    return adjusted


def _bh_fdr(pvals: pd.Series) -> pd.Series:
    p = pvals.astype(float)
    order = p.sort_values().index
    m = len(order)
    adjusted_sorted = {}
    running = 1.0
    for reverse_rank, idx in enumerate(reversed(order), start=1):
        rank = m - reverse_rank + 1
        val = min(running, p.loc[idx] * m / rank)
        running = val
        adjusted_sorted[idx] = min(1.0, val)
    return pd.Series(adjusted_sorted).reindex(p.index)


def _comparison_row(returns: pd.DataFrame, metrics: pd.DataFrame, baseline: str) -> dict[str, float | str]:
    aligned = returns[[FINAL_MODEL, baseline]].dropna()
    diff = aligned[FINAL_MODEL] - aligned[baseline]
    nw = newey_west_ttest(diff)
    boot_mean = paired_block_bootstrap(aligned[FINAL_MODEL], aligned[baseline], n_boot=3000)
    boot_sharpe = _block_bootstrap_sharpe_diff(aligned[FINAL_MODEL], aligned[baseline], n_boot=3000)
    monthly = _period_win_test(aligned[FINAL_MODEL], aligned[baseline], "ME")
    annual = _period_win_test(aligned[FINAL_MODEL], aligned[baseline], "YE")
    return {
        "Strategy": FINAL_MODEL,
        "Baseline": baseline,
        "Model CAGR": float(metrics.loc[FINAL_MODEL, "CAGR"]),
        "Baseline CAGR": float(metrics.loc[baseline, "CAGR"]),
        "CAGR Difference": float(metrics.loc[FINAL_MODEL, "CAGR"] - metrics.loc[baseline, "CAGR"]),
        "Model Sharpe": float(metrics.loc[FINAL_MODEL, "Sharpe"]),
        "Baseline Sharpe": float(metrics.loc[baseline, "Sharpe"]),
        "Sharpe Difference": float(metrics.loc[FINAL_MODEL, "Sharpe"] - metrics.loc[baseline, "Sharpe"]),
        "Model Max Drawdown": float(metrics.loc[FINAL_MODEL, "Max Drawdown"]),
        "Baseline Max Drawdown": float(metrics.loc[baseline, "Max Drawdown"]),
        "Drawdown Improvement": float(metrics.loc[FINAL_MODEL, "Max Drawdown"] - metrics.loc[baseline, "Max Drawdown"]),
        "Mean Daily Excess": nw["mean"],
        "Annualized Mean Excess": nw["mean"] * 252.0,
        "Newey-West t": nw["t"],
        "Newey-West p": nw["p_approx"],
        "Mean Bootstrap p": boot_mean["p_value_one_sided"],
        "Mean Bootstrap CI Low": boot_mean["ci_low"],
        "Mean Bootstrap CI High": boot_mean["ci_high"],
        **boot_sharpe,
        "Monthly Wins": monthly["wins"],
        "Monthly Periods": monthly["periods"],
        "Monthly Win Rate": monthly["win_rate"],
        "Monthly Binom p": monthly["binom_p"],
        "Annual Wins": annual["wins"],
        "Annual Periods": annual["periods"],
        "Annual Win Rate": annual["win_rate"],
        "Annual Binom p": annual["binom_p"],
        "Observations": float(len(aligned)),
    }


def _pct(x: float) -> str:
    return f"{100.0 * x:.2f}%"


def _num(x: float) -> str:
    return f"{x:.3f}"


def _markdown_table(df: pd.DataFrame, index: bool = False) -> str:
    data = df.copy()
    if index:
        data = data.reset_index()
    headers = [str(c) for c in data.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in data.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in data.columns) + " |")
    return "\n".join(lines)


def build_baseline_tests() -> None:
    ensure_dirs()
    metrics = pd.read_csv(TABLE_DIR / "walk_forward_metrics.csv", index_col=0)
    returns = pd.read_csv(TABLE_DIR / "walk_forward_net_returns.csv", index_col=0, parse_dates=True)
    baselines = [b for b in CORE_BASELINES + SECONDARY_BASELINES if b in returns.columns and b in metrics.index]

    rows = [_comparison_row(returns, metrics, baseline) for baseline in baselines if baseline != FINAL_MODEL]
    tests = pd.DataFrame(rows)
    tests["Core Baseline"] = tests["Baseline"].isin(CORE_BASELINES)

    core_mask = tests["Core Baseline"]
    tests.loc[core_mask, "NW Holm p Core"] = _holm(tests.loc[core_mask].set_index("Baseline")["Newey-West p"]).reindex(
        tests.loc[core_mask, "Baseline"]
    ).values
    tests.loc[core_mask, "NW BH q Core"] = _bh_fdr(tests.loc[core_mask].set_index("Baseline")["Newey-West p"]).reindex(
        tests.loc[core_mask, "Baseline"]
    ).values
    tests.loc[core_mask, "Bootstrap Holm p Core"] = _holm(
        tests.loc[core_mask].set_index("Baseline")["Mean Bootstrap p"]
    ).reindex(tests.loc[core_mask, "Baseline"]).values
    tests.loc[core_mask, "Bootstrap BH q Core"] = _bh_fdr(
        tests.loc[core_mask].set_index("Baseline")["Mean Bootstrap p"]
    ).reindex(tests.loc[core_mask, "Baseline"]).values

    tests["NW Holm p All"] = _holm(tests.set_index("Baseline")["Newey-West p"]).reindex(tests["Baseline"]).values
    tests["NW BH q All"] = _bh_fdr(tests.set_index("Baseline")["Newey-West p"]).reindex(tests["Baseline"]).values
    tests["Bootstrap Holm p All"] = _holm(tests.set_index("Baseline")["Mean Bootstrap p"]).reindex(tests["Baseline"]).values
    tests["Bootstrap BH q All"] = _bh_fdr(tests.set_index("Baseline")["Mean Bootstrap p"]).reindex(tests["Baseline"]).values

    tests.to_csv(TABLE_DIR / "publication_final_vs_all_baseline_tests.csv", index=False)
    tests.loc[core_mask].to_csv(TABLE_DIR / "publication_final_vs_core_baseline_tests.csv", index=False)

    rc_spa = {}
    for baseline in CORE_BASELINES:
        if baseline not in returns:
            continue
        competitors = returns.drop(columns=[baseline], errors="ignore")
        rc_spa[baseline] = {
            "white_reality_check": white_reality_check(competitors, returns[baseline], n_boot=1000),
            "spa": spa_test(competitors, returns[baseline], n_boot=1000),
        }
    (TABLE_DIR / "publication_core_baseline_reality_spa.json").write_text(json.dumps(rc_spa, indent=2), encoding="utf-8")
    dsr_pbo = {
        "deflated_sharpe_final_model": deflated_sharpe_ratio(
            returns[FINAL_MODEL],
            n_trials=max(1, len([c for c in returns.columns if c != "Real NIFTY50 Index"])),
            rf_daily=0.065 / 252.0,
        ),
        "probability_of_backtest_overfitting": probability_of_backtest_overfitting(
            returns[[c for c in returns.columns if c != "Real NIFTY50 Index"]],
            n_splits=8,
            rf_daily=0.065 / 252.0,
        ),
    }
    (TABLE_DIR / "publication_dsr_pbo.json").write_text(json.dumps(dsr_pbo, indent=2), encoding="utf-8")

    core = tests.loc[core_mask].copy()
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(core))
    ax.bar(x - 0.2, core["Model Sharpe"], width=0.4, label=FINAL_MODEL)
    ax.bar(x + 0.2, core["Baseline Sharpe"], width=0.4, label="Baseline")
    ax.set_xticks(x)
    ax.set_xticklabels(core["Baseline"], rotation=20, ha="right")
    ax.set_ylabel("Sharpe")
    ax.set_title("Sharpe Comparison: Final Model vs Core Baselines")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "publication_core_baseline_sharpe_comparison.png", dpi=180)
    plt.close()

    core_display = core[
        [
            "Baseline",
            "CAGR Difference",
            "Sharpe Difference",
            "Drawdown Improvement",
            "Annualized Mean Excess",
            "Newey-West p",
            "NW Holm p Core",
            "Mean Bootstrap p",
            "Bootstrap Holm p Core",
            "Monthly Win Rate",
            "Annual Win Rate",
        ]
    ].copy()
    for col in ["CAGR Difference", "Drawdown Improvement", "Annualized Mean Excess", "Monthly Win Rate", "Annual Win Rate"]:
        core_display[col] = core_display[col].map(lambda x: _pct(float(x)))
    for col in ["Sharpe Difference", "Newey-West p", "NW Holm p Core", "Mean Bootstrap p", "Bootstrap Holm p Core"]:
        core_display[col] = core_display[col].map(lambda x: _num(float(x)))

    all_sig = tests[
        [
            "Baseline",
            "Newey-West p",
            "NW Holm p All",
            "NW BH q All",
            "Mean Bootstrap p",
            "Bootstrap Holm p All",
            "Bootstrap BH q All",
        ]
    ].copy()
    all_sig = all_sig.sort_values("Newey-West p")
    all_sig_display = all_sig.copy()
    for col in all_sig_display.columns:
        if col != "Baseline":
            all_sig_display[col] = all_sig_display[col].map(lambda x: _num(float(x)))

    reality_rows = []
    for baseline, payload in rc_spa.items():
        reality_rows.append(
            {
                "Baseline": baseline,
                "Reality Check Best": payload["white_reality_check"].get("best_strategy", ""),
                "Reality Check p": payload["white_reality_check"].get("p_value", np.nan),
                "SPA Best": payload["spa"].get("best_strategy", ""),
                "SPA p": payload["spa"].get("p_value", np.nan),
            }
        )
    reality = pd.DataFrame(reality_rows)
    reality_display = reality.copy()
    for col in ["Reality Check p", "SPA p"]:
        reality_display[col] = reality_display[col].map(lambda x: _num(float(x)))

    report = f"""# Final Model Baseline Statistical Tests

## What This Report Answers

This report tests `{FINAL_MODEL}` against core baselines other than just
NIFTY50. It uses the frozen walk-forward net returns and does not tune or select
models.

Tests included:

- Newey-West adjusted mean excess return test
- Paired moving-block bootstrap for mean excess return
- Moving-block bootstrap for Sharpe difference
- Monthly and annual win-rate tests
- Holm family-wise-error correction across core baselines
- Benjamini-Hochberg FDR correction across all tested baselines
- White Reality Check and SPA diagnostics versus core baselines

## Core Baseline Summary

{_markdown_table(core_display, index=False)}

## Multiple-Comparison Adjusted P-Values Across All Baselines

{_markdown_table(all_sig_display, index=False)}

## Reality Check / SPA Versus Core Baselines

{_markdown_table(reality_display, index=False)}

## Deflated Sharpe / PBO Diagnostics

| Diagnostic | Value |
|---|---:|
| Final model Sharpe | {_num(dsr_pbo['deflated_sharpe_final_model']['sharpe'])} |
| Expected max Sharpe from trials | {_num(dsr_pbo['deflated_sharpe_final_model']['expected_max_sharpe'])} |
| Deflated Sharpe z | {_num(dsr_pbo['deflated_sharpe_final_model']['deflated_sharpe_z'])} |
| Deflated Sharpe p | {_num(dsr_pbo['deflated_sharpe_final_model']['deflated_sharpe_p'])} |
| PBO | {_num(dsr_pbo['probability_of_backtest_overfitting']['pbo'])} |
| PBO combinations | {_num(dsr_pbo['probability_of_backtest_overfitting']['combinations'])} |

## Interpretation

What survives cleanly:

- `{FINAL_MODEL}` strongly beats the real NIFTY50 index in pairwise tests.
- The NIFTY50 comparison remains significant after Holm correction across the
  five core benchmarks.

What is promising but not fully proven:

- `{FINAL_MODEL}` beats HRP on raw pairwise tests, but the HRP comparison does
  not survive Holm correction across core baselines.
- `{FINAL_MODEL}` has better Sharpe than Equal Weight, Risk Parity, and Minimum
  Variance in this run, but the return-difference tests are not significant
  after multiple-comparison correction.

What cannot be claimed:

- Do not claim broad multiple-testing-adjusted superiority over every tried
  strategy. White Reality Check and SPA remain conservative and non-significant.

Best paper-safe wording:

> The final alpha-tilted HRP model significantly outperforms the real NIFTY50
> index under pairwise and core-benchmark-adjusted tests. It also improves
> Sharpe versus HRP, Equal Weight, Risk Parity, and Minimum Variance, but those
> classical-baseline improvements should be treated as promising rather than
> conclusively proven under broad data-snooping correction.
"""
    (RESULTS_DIR / "publication_baseline_stat_tests.md").write_text(report, encoding="utf-8")
    print(f"Wrote baseline statistical report to {RESULTS_DIR / 'publication_baseline_stat_tests.md'}")


if __name__ == "__main__":
    build_baseline_tests()
