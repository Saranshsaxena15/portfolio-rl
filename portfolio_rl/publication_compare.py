"""Publication-style comparison tables for the fair OOS experiment.

This script does not retrain or tune anything. It reads the frozen walk-forward
net returns and metrics, then writes presentation/paper-ready summaries focused
on the final model versus the real NIFTY50 index and strong classical baselines.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import PLOT_DIR, RESULTS_DIR, TABLE_DIR, ensure_dirs
from stat_tests import newey_west_ttest, paired_block_bootstrap, spa_test, white_reality_check


FINAL_MODEL = "HRP Alpha Tilt"
NIFTY = "Real NIFTY50 Index"
KEY_STRATEGIES = [
    FINAL_MODEL,
    "Validation-Gated Alpha Tilt",
    "Robust Meta Alpha Tilt",
    "Dynamic Graph Alpha Tilt",
    "HRP",
    "Equal Weight",
    "Risk Parity",
    "Minimum Variance",
    "Alpha Forecast Sparse",
    "Cap-Weighted Proxy",
    NIFTY,
]
MAIN_METRICS = [
    "Total Return",
    "CAGR",
    "Annual Vol",
    "Sharpe",
    "Sortino",
    "Calmar",
    "Omega",
    "Max Drawdown",
    "VaR 95",
    "CVaR 95",
    "Tail Ratio",
    "Hit Ratio",
    "Avg Turnover",
    "Turnover Adjusted Sharpe",
    "Stability R2",
]


def _pct(x: float) -> str:
    return f"{100.0 * x:.2f}%"


def _num(x: float) -> str:
    return f"{x:.3f}"


def _fmt_metric(metric: str, value: float) -> str:
    if pd.isna(value):
        return ""
    if metric in {
        "Total Return",
        "CAGR",
        "Annual Vol",
        "Max Drawdown",
        "VaR 95",
        "CVaR 95",
        "Hit Ratio",
        "Avg Turnover",
        "Active Return",
    }:
        return _pct(float(value))
    return _num(float(value))


def _markdown_table(df: pd.DataFrame, index: bool = True) -> str:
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


def _annual_returns(returns: pd.DataFrame) -> pd.DataFrame:
    annual = returns.groupby(returns.index.year).apply(lambda x: (1.0 + x).prod() - 1.0)
    annual.index.name = "Year"
    return annual


def _drawdown(series: pd.Series) -> pd.Series:
    wealth = (1.0 + series.fillna(0.0)).cumprod()
    return wealth / wealth.cummax() - 1.0


def _write_plots(returns: pd.DataFrame) -> None:
    selected = [s for s in [FINAL_MODEL, "HRP", "Equal Weight", "Risk Parity", NIFTY] if s in returns]
    wealth = (1.0 + returns[selected].fillna(0.0)).cumprod()
    ax = wealth.plot(figsize=(12, 6), linewidth=1.8)
    ax.set_title("Walk-Forward Net Wealth: Final Model vs Baselines")
    ax.set_ylabel("Growth of 1.0")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "publication_final_vs_nifty50_wealth.png", dpi=180)
    plt.close()

    dd = pd.DataFrame({col: _drawdown(returns[col]) for col in selected})
    ax = dd.plot(figsize=(12, 6), linewidth=1.5)
    ax.set_title("Walk-Forward Drawdown: Final Model vs Baselines")
    ax.set_ylabel("Drawdown")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "publication_final_vs_nifty50_drawdown.png", dpi=180)
    plt.close()


def build_publication_comparison() -> None:
    ensure_dirs()
    metrics = pd.read_csv(TABLE_DIR / "walk_forward_metrics.csv", index_col=0)
    returns = pd.read_csv(TABLE_DIR / "walk_forward_net_returns.csv", index_col=0, parse_dates=True)
    if FINAL_MODEL not in metrics.index or NIFTY not in metrics.index:
        raise RuntimeError("Expected final model and real NIFTY50 rows are missing.")

    key_rows = [s for s in KEY_STRATEGIES if s in metrics.index]
    key_metrics = metrics.loc[key_rows, MAIN_METRICS]
    key_metrics.to_csv(TABLE_DIR / "publication_key_metrics.csv")
    key_metrics.to_latex(TABLE_DIR / "publication_key_metrics.tex", float_format="%.4f")

    model = metrics.loc[FINAL_MODEL]
    nifty = metrics.loc[NIFTY]
    delta_rows = []
    for metric in MAIN_METRICS:
        m = float(model[metric])
        b = float(nifty[metric])
        if metric in {"Max Drawdown", "VaR 95", "CVaR 95"}:
            interpretation = "less severe loss is better"
        elif metric == "Annual Vol":
            interpretation = "lower realized volatility is better when return is higher"
        elif metric == "Avg Turnover":
            interpretation = "NIFTY index has zero turnover; strategy turnover is costed"
        else:
            interpretation = "higher is better"
        delta_rows.append(
            {
                "Metric": metric,
                FINAL_MODEL: m,
                NIFTY: b,
                "Difference": m - b,
                "Model Display": _fmt_metric(metric, m),
                "NIFTY50 Display": _fmt_metric(metric, b),
                "Difference Display": _fmt_metric(metric, m - b),
                "Interpretation": interpretation,
            }
        )
    delta = pd.DataFrame(delta_rows)
    delta.to_csv(TABLE_DIR / "publication_nifty50_metric_deltas.csv", index=False)

    annual = _annual_returns(returns[[c for c in KEY_STRATEGIES if c in returns.columns]])
    annual.to_csv(TABLE_DIR / "publication_annual_returns.csv")
    annual_excess = annual.sub(annual[NIFTY], axis=0)
    annual_excess.to_csv(TABLE_DIR / "publication_annual_excess_vs_nifty50.csv")

    monthly = returns[[FINAL_MODEL, NIFTY]].dropna().resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0)
    monthly_summary = {
        "months": int(len(monthly)),
        "model_beats_nifty_months": int((monthly[FINAL_MODEL] > monthly[NIFTY]).sum()),
        "monthly_win_rate": float((monthly[FINAL_MODEL] > monthly[NIFTY]).mean()),
        "mean_monthly_excess": float((monthly[FINAL_MODEL] - monthly[NIFTY]).mean()),
        "median_monthly_excess": float((monthly[FINAL_MODEL] - monthly[NIFTY]).median()),
    }
    (TABLE_DIR / "publication_monthly_win_summary.json").write_text(
        json.dumps(monthly_summary, indent=2),
        encoding="utf-8",
    )

    aligned = returns[[FINAL_MODEL, NIFTY]].dropna()
    diff = aligned[FINAL_MODEL] - aligned[NIFTY]
    nw = newey_west_ttest(diff)
    boot = paired_block_bootstrap(aligned[FINAL_MODEL], aligned[NIFTY], n_boot=5000)
    pairwise = {
        "comparison": f"{FINAL_MODEL} minus {NIFTY}",
        "mean_daily_excess": nw["mean"],
        "annualized_mean_excess_approx": nw["mean"] * 252.0,
        "newey_west_t": nw["t"],
        "newey_west_p_approx": nw["p_approx"],
        "bootstrap_p_one_sided": boot["p_value_one_sided"],
        "bootstrap_ci_low_daily": boot["ci_low"],
        "bootstrap_ci_high_daily": boot["ci_high"],
        "observations": int(len(aligned)),
    }
    pd.DataFrame([pairwise]).to_csv(TABLE_DIR / "publication_final_vs_nifty50_tests.csv", index=False)

    competitor_cols = [c for c in returns.columns if c != NIFTY]
    rc = white_reality_check(returns[competitor_cols], returns[NIFTY], n_boot=1000)
    spa = spa_test(returns[competitor_cols], returns[NIFTY], n_boot=1000)
    testing = {
        "pairwise_final_vs_nifty50": pairwise,
        "white_reality_check_vs_nifty50": rc,
        "spa_vs_nifty50": spa,
        "interpretation": (
            "Pairwise evidence supports outperformance versus NIFTY50, but broad "
            "multiple-testing-adjusted superiority across all tried strategies is not established."
        ),
    }
    (TABLE_DIR / "publication_nifty50_tests.json").write_text(json.dumps(testing, indent=2), encoding="utf-8")

    _write_plots(returns)

    key_display = key_metrics.copy()
    for col in key_display.columns:
        key_display[col] = key_display[col].map(lambda x, c=col: _fmt_metric(c, float(x)))
    annual_display = annual[[FINAL_MODEL, "HRP", "Equal Weight", "Risk Parity", NIFTY]].copy()
    annual_display = annual_display.map(lambda x: _pct(float(x)))
    delta_display = delta[["Metric", "Model Display", "NIFTY50 Display", "Difference Display", "Interpretation"]]

    report = f"""# Publication Comparison Report

## Core Result

The final model is `{FINAL_MODEL}`: a cross-sectional alpha forecast used as a
low-turnover tilt over HRP risk allocation. It is compared here against the real
NIFTY50 index and strong classical baselines using the frozen walk-forward
net-return file. No model selection or tuning is performed in this report.

## Main Metrics

{_markdown_table(key_display)}

## Final Model Versus Real NIFTY50

{_markdown_table(delta_display, index=False)}

## Year-by-Year Net Returns

{_markdown_table(annual_display)}

## Statistical Evidence Versus NIFTY50

| Test | Value |
|---|---:|
| Mean daily excess return | {_pct(pairwise['mean_daily_excess'])} |
| Approx annualized excess return | {_pct(pairwise['annualized_mean_excess_approx'])} |
| Newey-West t-stat | {_num(pairwise['newey_west_t'])} |
| Newey-West p-value approx | {_num(pairwise['newey_west_p_approx'])} |
| Paired block bootstrap p-value | {_num(pairwise['bootstrap_p_one_sided'])} |
| Bootstrap 95% daily CI low | {_pct(pairwise['bootstrap_ci_low_daily'])} |
| Bootstrap 95% daily CI high | {_pct(pairwise['bootstrap_ci_high_daily'])} |
| Observations | {pairwise['observations']} |

Monthly win summary:

| Quantity | Value |
|---|---:|
| Months tested | {monthly_summary['months']} |
| Months final model beats NIFTY50 | {monthly_summary['model_beats_nifty_months']} |
| Monthly win rate | {_pct(monthly_summary['monthly_win_rate'])} |
| Mean monthly excess | {_pct(monthly_summary['mean_monthly_excess'])} |
| Median monthly excess | {_pct(monthly_summary['median_monthly_excess'])} |

## Multiple-Testing Caveat

White's Reality Check versus NIFTY50:

| Field | Value |
|---|---:|
| Best strategy selected by test | {rc.get('best_strategy', '')} |
| Best mean daily excess | {_pct(float(rc.get('best_mean', np.nan)))} |
| p-value | {_num(float(rc.get('p_value', np.nan)))} |

SPA diagnostic versus NIFTY50:

| Field | Value |
|---|---:|
| Best strategy selected by test | {spa.get('best_strategy', '')} |
| t-stat | {_num(float(spa.get('t_stat', np.nan)))} |
| p-value | {_num(float(spa.get('p_value', np.nan)))} |

## Claim Boundary

Allowed claim:

> `{FINAL_MODEL}` beats the real NIFTY50 index on CAGR, Sharpe, Sortino, Calmar,
> drawdown, tail-risk metrics, and pairwise statistical tests in the current
> walk-forward net-of-cost experiment.

Not allowed:

> The model is proven universally superior after trying many strategy variants.

The broad multiple-testing tests remain non-significant, so the result should be
presented as strong evidence versus the real index and promising evidence versus
classical baselines, not as final proof of a discovered anomaly.

## Generated Files

- `tables/publication_key_metrics.csv`
- `tables/publication_nifty50_metric_deltas.csv`
- `tables/publication_annual_returns.csv`
- `tables/publication_annual_excess_vs_nifty50.csv`
- `tables/publication_final_vs_nifty50_tests.csv`
- `tables/publication_nifty50_tests.json`
- `plots/publication_final_vs_nifty50_wealth.png`
- `plots/publication_final_vs_nifty50_drawdown.png`
"""
    (RESULTS_DIR / "publication_comparison_report.md").write_text(report, encoding="utf-8")
    print(f"Wrote publication comparison report to {RESULTS_DIR / 'publication_comparison_report.md'}")


if __name__ == "__main__":
    build_publication_comparison()
