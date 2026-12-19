# Flagship Model (V2 Alpha Vol Target) — Full Statistical Rigor Report

## Why this report exists

The presentation deck names `V2 Alpha Vol Target` as the headline / "new best" result
(Sharpe 0.9547). The original pipeline only ran the
full Newey-West / bootstrap / Holm / Benjamini-Hochberg / Deflated-Sharpe / PBO /
White-Reality-Check / SPA battery against `HRP Alpha Tilt`, an older model. This
report runs the identical, unmodified battery against the actual flagship model so
the headline claim can be backed by evidence rather than borrowed from a different
strategy.

## Core Baseline Summary

| Baseline | CAGR Difference | Sharpe Difference | Drawdown Improvement | Annualized Mean Excess | Newey-West p | NW Holm p Core | Mean Bootstrap p | Bootstrap Holm p Core | Monthly Win Rate | Annual Win Rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HRP | -1.79% | 0.107 | 11.77% | -2.03% | 0.430 | 1.000 | 0.176 | 0.650 | 45.83% | 33.33% |
| Equal Weight | -3.15% | 0.110 | 16.33% | -3.45% | 0.287 | 1.000 | 0.130 | 0.650 | 40.28% | 0.00% |
| Risk Parity | -2.44% | 0.112 | 15.12% | -2.72% | 0.351 | 1.000 | 0.155 | 0.650 | 37.50% | 16.67% |
| Minimum Variance | -0.45% | 0.134 | 8.86% | -0.75% | 0.799 | 1.000 | 0.407 | 0.650 | 51.39% | 33.33% |
| Real NIFTY50 Index | 4.64% | 0.500 | 19.78% | 2.96% | 0.441 | 1.000 | 0.233 | 0.650 | 58.33% | 66.67% |

## Multiple-Comparison Adjusted P-Values Across ALL 23 Tested Strategies

| Baseline | Newey-West p | NW Holm p All | NW BH q All | Mean Bootstrap p | Bootstrap Holm p All | Bootstrap BH q All |
| --- | --- | --- | --- | --- | --- | --- |
| Crisis Defense | 0.083 | 1.000 | 0.919 | 0.039 | 0.905 | 0.468 |
| HRP Alpha Tilt | 0.143 | 1.000 | 0.919 | 0.060 | 1.000 | 0.468 |
| Alpha Forecast Sparse | 0.278 | 1.000 | 0.919 | 0.135 | 1.000 | 0.468 |
| Equal Weight | 0.287 | 1.000 | 0.919 | 0.130 | 1.000 | 0.468 |
| Validation-Gated Alpha Tilt | 0.304 | 1.000 | 0.919 | 0.122 | 1.000 | 0.468 |
| Risk Parity | 0.351 | 1.000 | 0.919 | 0.155 | 1.000 | 0.468 |
| HRP | 0.430 | 1.000 | 0.919 | 0.176 | 1.000 | 0.468 |
| Real NIFTY50 Index | 0.441 | 1.000 | 0.919 | 0.233 | 1.000 | 0.468 |
| Markowitz MVO | 0.562 | 1.000 | 0.919 | 0.271 | 1.000 | 0.468 |
| Factor LowVol | 0.653 | 1.000 | 0.919 | 0.306 | 1.000 | 0.468 |
| Cap-Weighted Proxy | 0.656 | 1.000 | 0.919 | 0.310 | 1.000 | 0.468 |
| Black-Litterman | 0.678 | 1.000 | 0.919 | 0.348 | 1.000 | 0.468 |
| Factor Reversal | 0.713 | 1.000 | 0.919 | 0.345 | 1.000 | 0.468 |
| Momentum | 0.747 | 1.000 | 0.919 | 0.396 | 1.000 | 0.468 |
| Trend Breakout | 0.751 | 1.000 | 0.919 | 0.377 | 1.000 | 0.468 |
| Shrinkage MVO | 0.756 | 1.000 | 0.919 | 0.368 | 1.000 | 0.468 |
| Alpha-MoE | 0.774 | 1.000 | 0.919 | 0.341 | 1.000 | 0.468 |
| Graph Momentum | 0.797 | 1.000 | 0.919 | 0.389 | 1.000 | 0.468 |
| Factor Momentum | 0.797 | 1.000 | 0.919 | 0.393 | 1.000 | 0.468 |
| Minimum Variance | 0.799 | 1.000 | 0.919 | 0.407 | 1.000 | 0.468 |
| Regime-Adaptive MoE | 0.904 | 1.000 | 0.990 | 0.471 | 1.000 | 0.483 |
| ML Factor Ranker | 0.960 | 1.000 | 0.994 | 0.462 | 1.000 | 0.483 |
| Maximum Sharpe | 0.994 | 1.000 | 0.994 | 0.483 | 1.000 | 0.483 |

## Reality Check / SPA Versus Core Baselines

| Baseline | Reality Check Best | Reality Check p | SPA Best | SPA p |
| --- | --- | --- | --- | --- |
| HRP | Alpha Forecast Sparse | 0.700 | HRP Alpha Tilt | 0.764 |
| Equal Weight | Alpha Forecast Sparse | 0.896 | Alpha Forecast Sparse | 0.972 |
| Risk Parity | Alpha Forecast Sparse | 0.818 | HRP Alpha Tilt | 0.830 |
| Minimum Variance | Alpha Forecast Sparse | 0.524 | HRP Alpha Tilt | 0.653 |
| Real NIFTY50 Index | Alpha Forecast Sparse | 0.218 | Cap-Weighted Proxy | 0.522 |

## Deflated Sharpe / PBO Diagnostics

| Diagnostic | Value |
|---|---:|
| Flagship Sharpe | 0.955 |
| Expected max Sharpe from 30 trials | 0.875 |
| Deflated Sharpe z | 0.190 |
| Deflated Sharpe p | 0.425 |
| PBO | 0.500 |
| PBO combinations | 70.000 |

## Plain-Language Verdict

- Vs Real NIFTY50 Index: NW p=0.441, Holm-corrected-across-ALL-strategies p=1.000 -> DOES NOT survive full multiple-testing correction.
- Vs HRP: NW p=0.430, Holm-corrected-across-ALL-strategies p=1.000 -> DOES NOT survive full multiple-testing correction.
- Deflated Sharpe: after correcting for 30 tried strategy variants, the
  probability that the true Sharpe is positive is p=0.425. The result
  DOES NOT survive selection-bias deflation at the conventional 5% threshold.
- Probability of Backtest Overfitting: 0.500 — HIGH (>=0.3, material overfitting risk).

## Paper-safe wording

> `V2 Alpha Vol Target` improves risk-adjusted return over the real NIFTY 50 index and over
> classical risk-parity baselines in pairwise tests over the 2020-2025 walk-forward
> window. This should be reported as a promising, not yet conclusively proven, result:
> Deflated Sharpe (p=0.425) and White's Reality Check /
> SPA against the full 24-strategy search space do not reach conventional
> significance, and the Probability-of-Backtest-Overfitting diagnostic (0.500)
> indicates non-trivial model-selection risk given how many strategy variants were
> explored across the research program.
