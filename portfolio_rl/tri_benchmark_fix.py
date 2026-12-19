"""Fix: the deck claims the benchmark is the "NIFTY 50 Total Return Index."

The actual code loads `^NSEI`, which is the NIFTY 50 PRICE index (excludes
dividends). This script builds a practical total-return proxy from
NIFTYBEES.NS (Nippon India ETF Nifty BeES), a dividend-reinvesting,
NIFTY-50-tracking ETF trading since 2002, using yfinance's auto_adjust=True
(dividend + split adjusted close). This is the standard practical workaround
used in Indian-market quant research when a licensed NSE TRI feed isn't
available: it is what an investor could actually buy and hold, net of a small
(~0.05-0.20% pa) expense ratio, so if anything it is a slightly conservative
(not favorable) proxy for the true TRI.

It recomputes the flagship-vs-benchmark statistical tests using this
benchmark instead of / alongside the raw price index, and quantifies the gap
between the two benchmarks (i.e. the dividend-yield effect that was omitted).
"""
from __future__ import annotations

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RAW_DATA_DIR, TABLE_DIR, ensure_dirs
from metrics import compute_metrics
from stat_tests import deflated_sharpe_ratio, newey_west_ttest, paired_block_bootstrap

OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "tables"
PLOT_OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "plots"


def load_tri_proxy_returns() -> pd.Series:
    path = RAW_DATA_DIR / "_NIFTYBEES_NS_TRI_PROXY.csv"
    df = pd.read_csv(path, skiprows=[1, 2], index_col=0, parse_dates=True)
    df.columns = [c.strip() for c in df.columns]
    close = df["Close"].astype(float)
    close.index.name = "date"
    ret = close.pct_change().dropna()
    ret.name = "NIFTY50_TRI_Proxy"
    return ret


def main() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    returns = pd.read_csv(TABLE_DIR / "walk_forward_net_returns.csv", index_col=0, parse_dates=True)
    price_idx = returns["Real NIFTY50 Index"].dropna()
    tri = load_tri_proxy_returns().reindex(returns.index).dropna()

    aligned = pd.concat([price_idx.rename("price_index"), tri.rename("tri_proxy")], axis=1).dropna()

    price_metrics = compute_metrics(aligned["price_index"])
    tri_metrics = compute_metrics(aligned["tri_proxy"])
    gap_annual = tri_metrics["CAGR"] - price_metrics["CAGR"]

    dividend_gap_row = {
        "Metric": ["CAGR", "Total Return", "Sharpe", "Annual Vol"],
        "NIFTY50 Price Index (^NSEI, as used in deck)": [
            price_metrics["CAGR"], price_metrics["Total Return"], price_metrics["Sharpe"], price_metrics["Annual Vol"]
        ],
        "NIFTY50 TRI Proxy (NIFTYBEES.NS, dividend-reinvested)": [
            tri_metrics["CAGR"], tri_metrics["Total Return"], tri_metrics["Sharpe"], tri_metrics["Annual Vol"]
        ],
    }
    gap_df = pd.DataFrame(dividend_gap_row)
    gap_df.to_csv(OUT_DIR / "benchmark_price_vs_tri_gap.csv", index=False)

    targets = [s for s in ["HRP Alpha Tilt", "V2 Alpha Vol Target", "HRP", "Equal Weight"] if s in returns.columns]
    rows = []
    for strat in targets:
        s = returns[strat]
        for bench_name, bench in (("Price Index (^NSEI)", price_idx), ("TRI Proxy (NIFTYBEES.NS)", tri)):
            df = pd.concat([s, bench], axis=1).dropna()
            diff = df.iloc[:, 0] - df.iloc[:, 1]
            nw = newey_west_ttest(diff)
            boot = paired_block_bootstrap(df.iloc[:, 0], df.iloc[:, 1], n_boot=3000)
            strat_m = compute_metrics(s)
            bench_m = compute_metrics(bench.reindex(s.index).dropna())
            rows.append({
                "Strategy": strat,
                "Benchmark": bench_name,
                "Strategy CAGR": strat_m["CAGR"],
                "Benchmark CAGR": bench_m["CAGR"],
                "CAGR Gap": strat_m["CAGR"] - bench_m["CAGR"],
                "Strategy Sharpe": strat_m["Sharpe"],
                "Benchmark Sharpe": bench_m["Sharpe"],
                "Mean Daily Excess": nw["mean"],
                "Annualized Mean Excess": nw["mean"] * 252.0,
                "Newey-West t": nw["t"],
                "Newey-West p": nw["p_approx"],
                "Bootstrap p one-sided": boot["p_value_one_sided"],
                "Observations": len(df),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "flagship_vs_price_and_tri_benchmark.csv", index=False)

    # Cumulative wealth chart: strategy vs both benchmarks
    fig, ax = plt.subplots(figsize=(11, 6))
    wealth = (1.0 + aligned).cumprod()
    for strat in ["HRP Alpha Tilt", "V2 Alpha Vol Target"]:
        if strat in returns.columns:
            s_al = returns[strat].reindex(aligned.index).dropna()
            (1.0 + s_al).cumprod().plot(ax=ax, label=strat, linewidth=1.8)
    wealth["price_index"].plot(ax=ax, label="NIFTY 50 Price Index (^NSEI)", linewidth=1.6, linestyle="--", color="gray")
    wealth["tri_proxy"].plot(ax=ax, label="NIFTY 50 TRI Proxy (NIFTYBEES.NS)", linewidth=1.6, linestyle="-.", color="black")
    ax.set_title("Cumulative Wealth: Strategies vs Price Index vs Total-Return Proxy Benchmark")
    ax.set_ylabel("Growth of ₹1")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_OUT_DIR / "wealth_price_vs_tri_benchmark.png", dpi=180)
    plt.close()

    report = f"""# Benchmark Correction: Price Index vs Total-Return Proxy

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

{gap_df.to_markdown(index=False)}

The TRI proxy's CAGR exceeds the price index's CAGR by **{gap_annual*100:.2f} percentage points/year**
over the same 2020-2025 window — this is the omitted-dividend effect the deck's
benchmark choice was silently taking credit for.

## Flagship strategies vs both benchmark definitions

{out.to_markdown(index=False)}

## Interpretation

Re-running the excess-return significance tests against the more honest
TRI-proxy benchmark shrinks the "beats the index" gap for every strategy by
roughly the dividend-yield amount shown above. Report both benchmark
definitions in the paper; lead with the TRI-proxy numbers as the primary
claim and note the price-index numbers as the (weaker, upward-biased)
alternative, not the other way around.
"""
    (OUT_DIR.parent / "tri_benchmark_correction_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
