"""Experiment configuration for leakage-free portfolio research.

This module is intentionally boring: dates, costs, paths, and universe choices
live here so that methodology decisions are visible and reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RESULTS_DIR = PACKAGE_DIR / "results" / "fair_oos"
TABLE_DIR = RESULTS_DIR / "tables"
PLOT_DIR = RESULTS_DIR / "plots"
MODEL_DIR = RESULTS_DIR / "models"


# This is not claimed to be a point-in-time historical NIFTY membership set.
# The evaluator writes this limitation to the methodology report.
NIFTY_RESEARCH_UNIVERSE = [
    "TCS.NS", "INFY.NS", "WIPRO.NS", "HCLTECH.NS", "TECHM.NS",
    "HDFCBANK.NS", "ICICIBANK.NS", "KOTAKBANK.NS", "SBIN.NS",
    "AXISBANK.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "INDUSINDBK.NS",
    "HINDUNILVR.NS", "ITC.NS", "NESTLEIND.NS", "DABUR.NS",
    "MARICO.NS", "BRITANNIA.NS", "SUNPHARMA.NS", "DRREDDY.NS",
    "CIPLA.NS", "DIVISLAB.NS", "APOLLOHOSP.NS", "MARUTI.NS",
    "M&M.NS", "BAJAJ-AUTO.NS", "EICHERMOT.NS", "RELIANCE.NS",
    "ONGC.NS", "BPCL.NS", "IOC.NS", "TATASTEEL.NS", "HINDALCO.NS",
    "JSWSTEEL.NS", "COALINDIA.NS", "BHARTIARTL.NS", "IDEA.NS",
    "INDUSTOWER.NS", "TITAN.NS", "ASIANPAINT.NS", "PIDILITIND.NS",
    "HAVELLS.NS", "VOLTAS.NS", "LT.NS", "ADANIPORTS.NS",
    "ULTRACEMCO.NS", "SIEMENS.NS", "ABB.NS",
]


# Approximate current/free-float style proxy weights. Real index comparison is
# loaded separately from ^NSEI when data is available; these are only a
# tradeable-universe cap-weight baseline.
CAP_WEIGHT_PROXY = {
    "RELIANCE.NS": 0.105,
    "HDFCBANK.NS": 0.090,
    "ICICIBANK.NS": 0.075,
    "INFY.NS": 0.065,
    "TCS.NS": 0.045,
    "ITC.NS": 0.040,
    "LT.NS": 0.035,
    "BHARTIARTL.NS": 0.035,
    "AXISBANK.NS": 0.030,
    "SBIN.NS": 0.030,
    "KOTAKBANK.NS": 0.028,
    "BAJFINANCE.NS": 0.026,
    "HINDUNILVR.NS": 0.025,
}


SECTOR_MAP = {
    "TCS.NS": "IT", "INFY.NS": "IT", "WIPRO.NS": "IT",
    "HCLTECH.NS": "IT", "TECHM.NS": "IT",
    "HDFCBANK.NS": "Banking", "ICICIBANK.NS": "Banking",
    "KOTAKBANK.NS": "Banking", "SBIN.NS": "Banking",
    "AXISBANK.NS": "Banking", "BAJFINANCE.NS": "Banking",
    "BAJAJFINSV.NS": "Banking", "INDUSINDBK.NS": "Banking",
    "HINDUNILVR.NS": "FMCG", "ITC.NS": "FMCG",
    "NESTLEIND.NS": "FMCG", "DABUR.NS": "FMCG",
    "MARICO.NS": "FMCG", "BRITANNIA.NS": "FMCG",
    "SUNPHARMA.NS": "Pharma", "DRREDDY.NS": "Pharma",
    "CIPLA.NS": "Pharma", "DIVISLAB.NS": "Pharma",
    "APOLLOHOSP.NS": "Healthcare",
    "MARUTI.NS": "Auto", "M&M.NS": "Auto",
    "BAJAJ-AUTO.NS": "Auto", "EICHERMOT.NS": "Auto",
    "RELIANCE.NS": "Energy", "ONGC.NS": "Energy",
    "BPCL.NS": "Energy", "IOC.NS": "Energy",
    "TATASTEEL.NS": "Metals", "HINDALCO.NS": "Metals",
    "JSWSTEEL.NS": "Metals", "COALINDIA.NS": "Metals",
    "BHARTIARTL.NS": "Telecom", "IDEA.NS": "Telecom",
    "INDUSTOWER.NS": "Telecom",
    "TITAN.NS": "Consumer", "ASIANPAINT.NS": "Consumer",
    "PIDILITIND.NS": "Consumer", "HAVELLS.NS": "Consumer",
    "VOLTAS.NS": "Consumer",
    "LT.NS": "Infra", "ADANIPORTS.NS": "Infra",
    "ULTRACEMCO.NS": "Infra", "SIEMENS.NS": "Infra",
    "ABB.NS": "Infra",
}


MACRO_PROXY_TICKERS = {
    "india_vix": "^INDIAVIX",
    "usd_inr": "INR=X",
    "crude_wti": "CL=F",
    "crude_brent": "BZ=F",
    "gold": "GC=F",
    "us_10y": "^TNX",
    "sp500": "^GSPC",
    "nifty_bank": "^NSEBANK",
}


@dataclass(frozen=True)
class CostConfig:
    """One-way trading cost assumptions used by every strategy."""

    transaction_cost_bps: float = 5.0
    slippage_bps: float = 5.0
    brokerage_bps: float = 1.0
    fixed_cost_bps: float = 0.0

    @property
    def proportional_rate(self) -> float:
        return (
            self.transaction_cost_bps
            + self.slippage_bps
            + self.brokerage_bps
        ) / 10_000.0

    @property
    def fixed_rate(self) -> float:
        return self.fixed_cost_bps / 10_000.0


@dataclass(frozen=True)
class WalkForwardConfig:
    start_year: int = 2015
    initial_train_years: int = 4
    validation_years: int = 1
    first_test_year: int = 2020
    expanding_train: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    start: str = "2015-01-01"
    end: str = "2026-01-01"
    market_index_ticker: str = "^NSEI"
    cash_name: str = "CASH"
    cash_rate_annual: float = 0.065
    allow_cash: bool = True
    rebalance: str = "W-FRI"
    rolling_window: int = 252
    min_history: int = 60
    max_weight: float = 0.25
    risk_free_rate_annual: float = 0.065
    n_regimes: int = 5
    gate_turnover_smoothing: float = 0.35
    costs: CostConfig = field(default_factory=CostConfig)
    folds: WalkForwardConfig = field(default_factory=WalkForwardConfig)


def ensure_dirs() -> None:
    for path in (RESULTS_DIR, TABLE_DIR, PLOT_DIR, MODEL_DIR):
        path.mkdir(parents=True, exist_ok=True)
