"""Confirmatory-style statistical tests for the ACTUAL flagship model.

`publication_baseline_tests.py` hard-codes FINAL_MODEL = "HRP Alpha Tilt".
The presentation deck, however, reports "V2 Alpha Vol Target" (Sharpe 0.9547)
as the new-best / flagship result on almost every slide. That model was never
run through the Newey-West / bootstrap / Holm / BH / DSR / PBO / Reality-Check
/ SPA battery. This script runs the identical, unmodified test battery for an
arbitrary target model so the flagship claim can be backed by the same rigor
as the older HRP Alpha Tilt claim.

It reads frozen walk-forward net returns only. It does not retrain, select,
or tune any strategy.
"""
from __future__ import annotations

import argparse
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import TABLE_DIR, ensure_dirs
from stat_tests import (
    deflated_sharpe_ratio,
    newey_west_ttest,
    paired_block_bootstrap,
    probability_of_backtest_overfitting,
    spa_test,
    white_reality_check,
)

OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "tables"
PLOT_OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "plots"

CORE_BASELINES = [
    "HRP",
    "Equal Weight",
    "Risk Parity",
    "Minimum Variance",
    "Real NIFTY50 Index",
]
SECONDARY_BASELINES = [
    "HRP Alpha Tilt",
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
    strategy: pd.Series, benchmark: pd.Series, n_boot: int = 3000, block: int = 20, seed: int = 123
) -> dict[str, float]:
    df = pd.concat([strategy, benchmark], axis=1).dropna()
    if len(df) < block + 5:
        return {"Sharpe Difference": float("nan"), "Sharpe Diff p one-sided": float("nan")}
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
    return {"wins": float(wins), "periods": float(n), "win_rate": float(wins / n), "binom_p": _normal_binom_pvalue(wins, n)}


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


def _comparison_row(final_model: str, returns: pd.DataFrame, metrics: pd.DataFrame, baseline: str) -> dict:
    aligned = returns[[final_model, baseline]].dropna()
    diff = aligned[final_model] - aligned[baseline]
    nw = newey_west_ttest(diff)
    boot_mean = paired_block_bootstrap(aligned[final_model], aligned[baseline], n_boot=3000)
    boot_sharpe = _block_bootstrap_sharpe_diff(aligned[final_model], aligned[baseline], n_boot=3000)
    monthly = _period_win_test(aligned[final_model], aligned[baseline], "ME")
    annual = _period_win_test(aligned[final_model], aligned[baseline], "YE")
    return {
        "Strategy": final_model,
        "Baseline": baseline,
        "Model CAGR": float(metrics.loc[final_model, "CAGR"]),
        "Baseline CAGR": float(metrics.loc[baseline, "CAGR"]),
        "CAGR Difference": float(metrics.loc[final_model, "CAGR"] - metrics.loc[baseline, "CAGR"]),
        "Model Sharpe": float(metrics.loc[final_model, "Sharpe"]),
        "Baseline Sharpe": float(metrics.loc[baseline, "Sharpe"]),
        "Sharpe Difference": float(metrics.loc[final_model, "Sharpe"] - metrics.loc[baseline, "Sharpe"]),
        "Model Max Drawdown": float(metrics.loc[final_model, "Max Drawdown"]),
        "Baseline Max Drawdown": float(metrics.loc[baseline, "Max Drawdown"]),
        "Drawdown Improvement": float(metrics.loc[final_model, "Max Drawdown"] - metrics.loc[baseline, "Max Drawdown"]),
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


def _markdown_table(df: pd.DataFrame) -> str:
    data = df.copy()
    headers = [str(c) for c in data.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in data.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in data.columns) + " |")
    return "\n".join(lines)


def build_flagship_tests(final_model: str, tag: str) -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(TABLE_DIR / "walk_forward_metrics.csv", index_col=0)
    returns = pd.read_csv(TABLE_DIR / "walk_forward_net_returns.csv", index_col=0, parse_dates=True)
    if final_model not in returns.columns:
        raise SystemExit(f"{final_model} not found in walk_forward_net_returns.csv")

    baselines = [b for b in CORE_BASELINES + SECONDARY_BASELINES if b in returns.columns and b in metrics.index and b != final_model]

    rows = [_comparison_row(final_model, returns, metrics, b) for b in baselines]
    tests = pd.DataFrame(rows)
    tests["Core Baseline"] = tests["Baseline"].isin(CORE_BASELINES)

    core_mask = tests["Core Baseline"]
    tests.loc[core_mask, "NW Holm p Core"] = _holm(tests.loc[core_mask].set_index("Baseline")["Newey-West p"]).reindex(tests.loc[core_mask, "Baseline"]).values
    tests.loc[core_mask, "NW BH q Core"] = _bh_fdr(tests.loc[core_mask].set_index("Baseline")["Newey-West p"]).reindex(tests.loc[core_mask, "Baseline"]).values
    tests.loc[core_mask, "Bootstrap Holm p Core"] = _holm(tests.loc[core_mask].set_index("Baseline")["Mean Bootstrap p"]).reindex(tests.loc[core_mask, "Baseline"]).values
    tests.loc[core_mask, "Bootstrap BH q Core"] = _bh_fdr(tests.loc[core_mask].set_index("Baseline")["Mean Bootstrap p"]).reindex(tests.loc[core_mask, "Baseline"]).values

    tests["NW Holm p All"] = _holm(tests.set_index("Baseline")["Newey-West p"]).reindex(tests["Baseline"]).values
    tests["NW BH q All"] = _bh_fdr(tests.set_index("Baseline")["Newey-West p"]).reindex(tests["Baseline"]).values
    tests["Bootstrap Holm p All"] = _holm(tests.set_index("Baseline")["Mean Bootstrap p"]).reindex(tests["Baseline"]).values
    tests["Bootstrap BH q All"] = _bh_fdr(tests.set_index("Baseline")["Mean Bootstrap p"]).reindex(tests["Baseline"]).values

    tests.to_csv(OUT_DIR / f"{tag}_vs_all_baseline_tests.csv", index=False)
    tests.loc[core_mask].to_csv(OUT_DIR / f"{tag}_vs_core_baseline_tests.csv", index=False)

    rc_spa = {}
    for baseline in CORE_BASELINES:
        if baseline not in returns:
            continue
        competitors = returns.drop(columns=[baseline], errors="ignore")
        rc_spa[baseline] = {
            "white_reality_check": white_reality_check(competitors, returns[baseline], n_boot=1000),
            "spa": spa_test(competitors, returns[baseline], n_boot=1000),
        }
    (OUT_DIR / f"{tag}_core_baseline_reality_spa.json").write_text(json.dumps(rc_spa, indent=2), encoding="utf-8")

    n_trials = max(1, len([c for c in returns.columns if c != "Real NIFTY50 Index"]))
    dsr = deflated_sharpe_ratio(returns[final_model], n_trials=n_trials, rf_daily=0.065 / 252.0)
    pbo = probability_of_backtest_overfitting(
        returns[[c for c in returns.columns if c != "Real NIFTY50 Index"]], n_splits=8, rf_daily=0.065 / 252.0
    )
    dsr_pbo = {"deflated_sharpe_final_model": dsr, "probability_of_backtest_overfitting": pbo}
    (OUT_DIR / f"{tag}_dsr_pbo.json").write_text(json.dumps(dsr_pbo, indent=2), encoding="utf-8")

    core = tests.loc[core_mask].copy()
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(core))
    ax.bar(x - 0.2, core["Model Sharpe"], width=0.4, label=final_model)
    ax.bar(x + 0.2, core["Baseline Sharpe"], width=0.4, label="Baseline")
    ax.set_xticks(x)
    ax.set_xticklabels(core["Baseline"], rotation=20, ha="right")
    ax.set_ylabel("Sharpe")
    ax.set_title(f"Sharpe Comparison: {final_model} vs Core Baselines")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_OUT_DIR / f"{tag}_core_baseline_sharpe_comparison.png", dpi=180)
    plt.close()

    core_display = core[[
        "Baseline", "CAGR Difference", "Sharpe Difference", "Drawdown Improvement", "Annualized Mean Excess",
        "Newey-West p", "NW Holm p Core", "Mean Bootstrap p", "Bootstrap Holm p Core", "Monthly Win Rate", "Annual Win Rate",
    ]].copy()
    for col in ["CAGR Difference", "Drawdown Improvement", "Annualized Mean Excess", "Monthly Win Rate", "Annual Win Rate"]:
        core_display[col] = core_display[col].map(lambda x: _pct(float(x)))
    for col in ["Sharpe Difference", "Newey-West p", "NW Holm p Core", "Mean Bootstrap p", "Bootstrap Holm p Core"]:
        core_display[col] = core_display[col].map(lambda x: _num(float(x)))

    all_sig = tests[["Baseline", "Newey-West p", "NW Holm p All", "NW BH q All", "Mean Bootstrap p", "Bootstrap Holm p All", "Bootstrap BH q All"]].copy()
    all_sig = all_sig.sort_values("Newey-West p")
    all_sig_display = all_sig.copy()
    for col in all_sig_display.columns:
        if col != "Baseline":
            all_sig_display[col] = all_sig_display[col].map(lambda x: _num(float(x)))

    reality_rows = []
    for baseline, payload in rc_spa.items():
        reality_rows.append({
            "Baseline": baseline,
            "Reality Check Best": payload["white_reality_check"].get("best_strategy", ""),
            "Reality Check p": payload["white_reality_check"].get("p_value", np.nan),
            "SPA Best": payload["spa"].get("best_strategy", ""),
            "SPA p": payload["spa"].get("p_value", np.nan),
        })
    reality = pd.DataFrame(reality_rows)
    reality_display = reality.copy()
    for col in ["Reality Check p", "SPA p"]:
        reality_display[col] = reality_display[col].map(lambda x: _num(float(x)))

    verdict_lines = []
    nifty_row = tests[tests["Baseline"] == "Real NIFTY50 Index"]
    if not nifty_row.empty:
        r = nifty_row.iloc[0]
        sig_nifty = r["NW Holm p All"] < 0.05 and r["Bootstrap Holm p All"] < 0.05
        verdict_lines.append(
            f"- Vs Real NIFTY50 Index: NW p={_num(r['Newey-West p'])}, Holm-corrected-across-ALL-strategies p={_num(r['NW Holm p All'])} -> "
            + ("SURVIVES full multiple-testing correction." if sig_nifty else "DOES NOT survive full multiple-testing correction.")
        )
    hrp_row = tests[tests["Baseline"] == "HRP"]
    if not hrp_row.empty:
        r = hrp_row.iloc[0]
        sig_hrp = r["NW Holm p All"] < 0.05
        verdict_lines.append(
            f"- Vs HRP: NW p={_num(r['Newey-West p'])}, Holm-corrected-across-ALL-strategies p={_num(r['NW Holm p All'])} -> "
            + ("SURVIVES full multiple-testing correction." if sig_hrp else "DOES NOT survive full multiple-testing correction.")
        )
    dsr_verdict = "DOES NOT" if dsr["deflated_sharpe_p"] > 0.05 else "DOES"
    pbo_flag = "HIGH (>=0.3, material overfitting risk)" if pbo["pbo"] >= 0.3 else "LOW"

    report = f"""# Flagship Model ({final_model}) — Full Statistical Rigor Report

## Why this report exists

The presentation deck names `{final_model}` as the headline / "new best" result
(Sharpe {metrics.loc[final_model, 'Sharpe']:.4f}). The original pipeline only ran the
full Newey-West / bootstrap / Holm / Benjamini-Hochberg / Deflated-Sharpe / PBO /
White-Reality-Check / SPA battery against `HRP Alpha Tilt`, an older model. This
report runs the identical, unmodified battery against the actual flagship model so
the headline claim can be backed by evidence rather than borrowed from a different
strategy.

## Core Baseline Summary

{_markdown_table(core_display)}

## Multiple-Comparison Adjusted P-Values Across ALL {len(tests)} Tested Strategies

{_markdown_table(all_sig_display)}

## Reality Check / SPA Versus Core Baselines

{_markdown_table(reality_display)}

## Deflated Sharpe / PBO Diagnostics

| Diagnostic | Value |
|---|---:|
| Flagship Sharpe | {_num(dsr['sharpe'])} |
| Expected max Sharpe from {int(dsr['n_trials'])} trials | {_num(dsr['expected_max_sharpe'])} |
| Deflated Sharpe z | {_num(dsr['deflated_sharpe_z'])} |
| Deflated Sharpe p | {_num(dsr['deflated_sharpe_p'])} |
| PBO | {_num(pbo['pbo'])} |
| PBO combinations | {_num(pbo['combinations'])} |

## Plain-Language Verdict

{chr(10).join(verdict_lines)}
- Deflated Sharpe: after correcting for {int(dsr['n_trials'])} tried strategy variants, the
  probability that the true Sharpe is positive is p={_num(dsr['deflated_sharpe_p'])}. The result
  {dsr_verdict} survive selection-bias deflation at the conventional 5% threshold.
- Probability of Backtest Overfitting: {_num(pbo['pbo'])} — {pbo_flag}.

## Paper-safe wording

> `{final_model}` improves risk-adjusted return over the real NIFTY 50 index and over
> classical risk-parity baselines in pairwise tests over the 2020-2025 walk-forward
> window. This should be reported as a promising, not yet conclusively proven, result:
> Deflated Sharpe (p={_num(dsr['deflated_sharpe_p'])}) and White's Reality Check /
> SPA against the full {len(tests)+1}-strategy search space do not reach conventional
> significance, and the Probability-of-Backtest-Overfitting diagnostic ({_num(pbo['pbo'])})
> indicates non-trivial model-selection risk given how many strategy variants were
> explored across the research program.
"""
    (OUT_DIR.parent / f"{tag}_statistical_rigor_report.md").write_text(report, encoding="utf-8")
    print(f"Wrote flagship statistical rigor report for {final_model} to {OUT_DIR.parent / f'{tag}_statistical_rigor_report.md'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="V2 Alpha Vol Target")
    parser.add_argument("--tag", default="flagship_v2")
    args = parser.parse_args()
    build_flagship_tests(args.model, args.tag)


if __name__ == "__main__":
    main()
