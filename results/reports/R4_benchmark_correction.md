# Benchmark Correction: Price Index vs Total-Return Proxy

## The problem

The deck states the benchmark is the "Real NIFTY 50 **Total Return** Index."
The actual code (`data_pipeline.load_market_index_returns`) loads `^NSEI` from
Yahoo Finance, which is the NIFTY 50 **price** index and excludes dividends.
Over 2020-2025 this understates the passive-investing counterfactual by the
NIFTY 50 dividend yield (roughly 1-1.5%/year), inflating the reported "excess
return" of every strategy over the benchmark.

## Practical fix

A licensed NSE TRI feed was not available in this environment. As the
standard practical substitute used in Indian-market quant research, this
report uses **NIFTYBEES.NS** (Nippon India ETF Nifty BeES), a NIFTY-50
dividend-reinvesting ETF trading since 2002, with `yfinance(auto_adjust=True)`
dividend/split-adjusted close. This is what an investor could actually buy —
if anything it is a mildly conservative TRI proxy since it nets out the ETF's
own ~0.05-0.20%/year expense ratio.

## Price index vs TRI proxy — measured gap

| Metric       |   NIFTY50 Price Index (^NSEI, as used in deck) |   NIFTY50 TRI Proxy (NIFTYBEES.NS, dividend-reinvested) |
|:-------------|-----------------------------------------------:|--------------------------------------------------------:|
| CAGR         |                                       0.139191 |                                                0.149799 |
| Total Return |                                       1.15534  |                                                1.27634  |
| Sharpe       |                                       0.452608 |                                                0.546211 |
| Annual Vol   |                                       0.180934 |                                                0.160334 |

The TRI proxy's CAGR exceeds the price index's CAGR by **1.06 percentage points/year**
over the same 2020-2025 window — this is the omitted-dividend effect the deck's
benchmark choice was silently taking credit for.

## Flagship strategies vs both benchmark definitions

| Strategy            | Benchmark                |   Strategy CAGR |   Benchmark CAGR |   CAGR Gap |   Strategy Sharpe |   Benchmark Sharpe |   Mean Daily Excess |   Annualized Mean Excess |   Newey-West t |   Newey-West p |   Bootstrap p one-sided |   Observations |
|:--------------------|:-------------------------|----------------:|-----------------:|-----------:|------------------:|-------------------:|--------------------:|-------------------------:|---------------:|---------------:|------------------------:|---------------:|
| HRP Alpha Tilt      | Price Index (^NSEI)      |        0.226428 |         0.138372 |  0.0880563 |          0.937326 |           0.448707 |         0.000280536 |                0.0706951 |       2.60616  |     0.00915642 |              0.003      |           1486 |
| HRP Alpha Tilt      | TRI Proxy (NIFTYBEES.NS) |        0.226428 |         0.150566 |  0.0758624 |          0.937326 |           0.55048  |         0.000257894 |                0.0649894 |       2.36057  |     0.0182468  |              0.00466667 |           1486 |
| V2 Alpha Vol Target | Price Index (^NSEI)      |        0.184746 |         0.138372 |  0.0463742 |          0.954724 |           0.448707 |         0.0001173   |                0.0295596 |       0.771263 |     0.440551   |              0.232667   |           1486 |
| V2 Alpha Vol Target | TRI Proxy (NIFTYBEES.NS) |        0.184746 |         0.150566 |  0.0341803 |          0.954724 |           0.55048  |         9.50846e-05 |                0.0239613 |       0.679136 |     0.497051   |              0.273      |           1486 |
| HRP                 | Price Index (^NSEI)      |        0.202612 |         0.138372 |  0.0642398 |          0.847346 |           0.448707 |         0.000198137 |                0.0499306 |       1.90594  |     0.0566586  |              0.0176667  |           1486 |
| HRP                 | TRI Proxy (NIFTYBEES.NS) |        0.202612 |         0.150566 |  0.0520459 |          0.847346 |           0.55048  |         0.000175617 |                0.0442556 |       1.68147  |     0.0926708  |              0.0376667  |           1486 |
| Equal Weight        | Price Index (^NSEI)      |        0.216252 |         0.138372 |  0.0778806 |          0.845046 |           0.448707 |         0.000253599 |                0.063907  |       2.77165  |     0.00557724 |              0.00133333 |           1486 |
| Equal Weight        | TRI Proxy (NIFTYBEES.NS) |        0.216252 |         0.150566 |  0.0656867 |          0.845046 |           0.55048  |         0.000231101 |                0.0582376 |       2.51227  |     0.0119957  |              0.00166667 |           1486 |

## Interpretation

Re-running the excess-return significance tests against the more honest
TRI-proxy benchmark shrinks the "beats the index" gap for every strategy by
roughly the dividend-yield amount shown above. Report both benchmark
definitions in the paper; lead with the TRI-proxy numbers as the primary
claim and note the price-index numbers as the (weaker, upward-biased)
alternative, not the other way around.
