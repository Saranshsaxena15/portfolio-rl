# Does complexity pay in portfolio allocation?

**[Try it live](https://saranshsaxena15.github.io/portfolio-rl/)**. Pick a strategy, an amount and dates, and see the saved backtest results.

I tested whether machine learning can build a better portfolio of large Indian stocks, starting with a simple rule and adding more advanced models one at a time.

**Short answer:** a simple signal on top of a risk-balanced portfolio beat the NIFTY 50 in the backtest. The more advanced models, including gradient boosting and reinforcement learning, added nothing I could measure. And I could not show that any of it beats putting equal money in every stock.

![Growth of 1 rupee](results/figures/Fig01_cumulative_wealth_vs_benchmarks.png)

## The strategy

1. **Base portfolio.** Hierarchical Risk Parity (HRP) spreads money across 49 large Indian stocks so that no group dominates the risk.
2. **Tilt.** A score built from several momentum horizons moves some weight towards stocks that rank higher.
3. **Costs.** Every trade pays 0.11%.

Models are trained on past data and tested on the following year, then the window moves forward. Test years are 2020 to 2025.

## Results, 2020-2025

After costs:

| Strategy | Return / year | Sharpe | Worst drop |
|---|---:|---:|---:|
| **HRP + tilt** | **22.64%** | **0.937** | -32.5% |
| HRP + boosted trees + volatility target | 18.47% | 0.955 | -18.7% |
| Equal weight | 21.63% | 0.845 | -35.0% |
| HRP only | 20.26% | 0.847 | -30.4% |
| NIFTY 50 (price index) | 13.84% | 0.449 | -38.4% |
| Reinforcement learning (PPO) | 4.63% | -0.023 | -33.2% |

*Sharpe is return above cash for each unit of risk. Higher is better.*

### Is the signal real?

I replaced the signal with random scores 100 times and kept everything else the same. The real signal scored 0.937 and the random ones averaged 0.886 (p = 0.02). So the signal does help, but about 43% of the gain over HRP comes from the tilting itself and not from any prediction.

### Does it hold up on new data?

The model was frozen and tested on 2026 data, 144 trading days:

| | Total return |
|---|---:|
| Equal weight | +1.53% |
| HRP + tilt | +0.26% |
| HRP only | -1.26% |
| NIFTY 50 (with dividends) | -6.06% |

It stayed flat while the index fell. The evidence is suggestive, not conclusive: against the price index, p = 0.030 one-sided, 0.060 two-sided and 0.056 with a bootstrap.

### Does it work elsewhere?

With the same settings on 49 large US stocks, the tilt improved on HRP by 3.57% a year (p = 0.0045). Equal weight beat it by 2.61% a year, and the lead over the S&P 500 was not significant.

### What did not work

- Adding residual momentum, boosted trees or volatility targeting gave no significant improvement over the step before.
- The gap to equal weight in India (+0.66% a year) could easily be chance (p = 0.57).
- Several checks for having tried too many strategies did not pass (Deflated Sharpe, White's Reality Check, Hansen SPA).

## Run it

View the saved results in the browser:

```bash
python -m http.server 8765
```

Open `http://127.0.0.1:8765/frontend/index.html`. On Windows you can double-click `Open Portfolio Simulator.bat`.

Run the experiments again:

```bash
cd portfolio_rl
pip install -r requirements.txt
python evaluate_oos.py
```

Price data comes from Yahoo Finance and is not stored here. Some of the follow-up scripts need files that earlier ones produce.

## Project layout

```
portfolio_rl/            strategies, models, backtest and tests
  config.py              stocks, dates and costs
  evaluate_oos.py        main walk-forward evaluation
  placebo_test.py        random signal test
  holdout_2026_test.py   test on 2026 data
  replicate_us_market.py US test
frontend/                results viewer
results/                 figures, tables and detailed reports
```

## Limitations

- The stock list is today's large companies, not the list as it was each year. That favours companies that survived and makes backtest returns look better.
- The main results cover six years in one market.
- This is research, not investment advice.
