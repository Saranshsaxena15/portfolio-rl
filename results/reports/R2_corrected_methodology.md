# Corrected Methodology & Data Section

This replaces the "Data & Experimental Setup" and benchmark description in the
presentation deck with wording that matches what `evaluate_oos.py`,
`walk_forward.py`, `config.py`, and `data_pipeline.py` actually do, verified
directly against `data_manifest.json`, `fold_manifest.csv`, and the source.

## Data

- **Universe**: 49 NSE-listed large-cap stocks selected as a static research
  universe from available cached tickers (`config.NIFTY_RESEARCH_UNIVERSE`).
  **This is not a point-in-time reconstruction of historical NIFTY 50
  membership.** No delisted, merged, or index-removed names are represented
  except where they happen to still be in the current 50 and were also
  trading throughout 2015-2025. See Limitations.
- **Period**: Daily OHLCV, 2015-01-01 to 2025-12-31 (`data_manifest.json`:
  `data_start=2015-01-01`, `data_end_exclusive=2026-01-01`). The walk-forward
  test window (what all reported metrics cover) spans 2020-01-01 to
  2025-12-31, 1,487 observations.
- **Source**: Yahoo Finance (`yfinance`), adjusted close. Not an
  institutional total-return data vendor; corporate-action adjustments follow
  Yahoo's methodology and have occasionally been revised historically.
- **Benchmark**: Two benchmark definitions are reported (see
  `tri_benchmark_correction_report.md`):
  - **Primary**: NIFTY 50 practical total-return proxy (NIFTYBEES.NS,
    dividend-reinvesting ETF, `auto_adjust=True`).
  - **Secondary**: NIFTY 50 **price** index (`^NSEI`), which excludes
    dividends and is what the original pipeline used. Report both; do not
    call the price index a "Total Return Index" — it measured about
    1.06 pp/year lower CAGR than the TRI proxy over 2020-2025 in this sample.

## Walk-forward protocol (corrected)

The actual design in `walk_forward.py` / `config.WalkForwardConfig` is an
**expanding-window, annual-fold** design, not a fixed 3-year/6-month design:

- `start_year = 2015`, `first_test_year = 2020`, `expanding_train = True`.
- For test year *Y*: train on all data from 2015-01-01 through Dec 31 of
  *Y*-2 (so the training window **grows** each fold, from ~4 years in the
  2020 fold to ~9 years in the 2025 fold); validate on the single calendar
  year *Y*-1; test on the single calendar year *Y*.
- 6 folds: test years 2020, 2021, 2022, 2023, 2024, 2025.
- Test windows are non-overlapping and jointly span the full 2020-2025 OOS
  period (1,487 trading days) with no look-ahead: features/scalers are fit
  only on each fold's train dates (`CausalFeatureScaler`), validation-only
  Spearman IC governs feature selection, and expert/gate blending weights are
  fit only on validation-fold realized returns.
- This is a standard and defensible design; it should be described accurately
  (expanding window, annual test folds) rather than with the fixed
  3-year/6-month diagram, which does not match the code that produced the
  results.

## Costs

`config.CostConfig` applies, per trade, on every rebalance:
`transaction_cost_bps=5.0 + slippage_bps=5.0 + brokerage_bps=1.0 = 11 bps`
total proportional cost, applied to L1 portfolio turnover
(`cost = 0.0011 * turnover`), no separate fixed cost. This is more
conservative than the "5 bps" figure quoted in the deck. A cost-sensitivity
sweep from 5 to 50 bps is reported in `cost_sensitivity_sweep.csv/png`.

## Universe / survivorship-bias limitation

`data_pipeline.write_data_manifest` records this explicitly:

> "The equity universe is a static research universe from available cached
> Yahoo/NSE tickers. Point-in-time NIFTY constituent history is not available
> in this repository."

This is a genuine limitation, not fixed by this addendum (licensed
point-in-time constituent data was not available in this environment). A
bounding sensitivity check — removing IDEA.NS (Vodafone Idea), the single
name in the universe with the most severe solvency/drawdown risk during the
sample and the one most likely to have been dropped by a true point-in-time
index reconstruction — is reported in `survivorship_leave_one_out_idea.csv`.
This bounds, but does not eliminate, survivorship-bias risk. Future work
should use a licensed constituent history (e.g., NSE Indices, CMIE Prowess,
or Refinitiv) before claiming index-level generalizability.

## What did NOT change

The backtest engine's timing convention (`backtest_engine.run_backtest`) is
sound and unaffected by any of the above: weights decided using information
through close *t* are applied to the realized return at *t+1*, with cost
charged against that same realized return — no look-ahead in the trading
mechanics themselves.
