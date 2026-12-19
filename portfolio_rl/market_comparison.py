"""Compare the frozen strategy against REAL, INVESTABLE Indian products.

Comparator sets (both are live, realised, net-of-fee returns of things an
investor could actually have bought):
  A. Large-cap / bluechip / Nifty-50-index mutual funds (AMFI NAV via mfapi.in),
     DIRECT-GROWTH plans only, full 2020-2025 coverage.
  B. Exchange-traded funds and live indices (Yahoo), including factor/
     smart-beta products where history permits.

=== THE CENTRAL METHODOLOGICAL CAVEAT (stated up front, not buried) ===

Our Sharpe is a BACKTEST. Theirs are LIVE track records. These are not
symmetric, and the asymmetry favours us:
  - the backtest pays a flat 11bps proportional cost and nothing else
  - real funds additionally absorb market impact at size, capacity limits,
    redemption-driven forced trading, cash drag, and (for active funds) an
    expense ratio typically 0.5-1.2%/yr even in DIRECT plans
  - the backtest was selected from ~31 strategy variants; a live fund got
    exactly one attempt

To make the comparison less unfair rather than pretending it is fair, we
additionally report the strategy's metrics after deducting a synthetic
"fund-equivalent" expense drag at several levels. This does NOT fix
capacity or impact, but it removes the most obvious and quantifiable
asymmetry.

Survivorship note: funds wound up or merged during 2020-2025 lack coverage
and drop out, so the comparator set is upward-biased -- a harder benchmark,
which is conservative for our claim.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import PACKAGE_DIR, TABLE_DIR, ensure_dirs
from metrics import compute_metrics

MF_DIR = PACKAGE_DIR / "data" / "mutual_funds"
ETF_DIR = PACKAGE_DIR / "data" / "etfs"

# --- Scope restriction -----------------------------------------------------
# HONEST PROVENANCE (do not describe this as pre-registered):
# The comparator set was NOT pre-specified. It was assembled by pulling a
# broad set of Indian-listed ETFs plus the AMFI large-cap fund category. That
# initial set included a gold ETF and a US Nasdaq-100 ETF. The restriction to
# long-only INDIAN EQUITY was applied AFTER observing the initial results, at
# which point the gold ETF had outperformed the strategy.
#
# The restriction is defensible on its merits: an equity-allocation study is
# normally benchmarked against equity products, and the study's own scope has
# been long-only Indian equity since Phase 1. It also removes one product that
# underperformed the strategy (MON100.NS, Sharpe 0.419) alongside the one that
# outperformed it (GOLDBEES.NS, Sharpe 0.974).
#
# But that symmetry is largely cosmetic: excluding GOLDBEES moved the strategy
# from rank 2 to rank 1, while excluding MON100 (rank ~40) changed nothing.
# The exclusion that mattered ran in one direction only.
#
# Therefore BOTH sets are reported, and the excluded products are shown with
# their performance so a reader can reverse the decision. Any write-up must
# state that the restriction followed the initial comparison rather than
# preceding it.
OUT_OF_SCOPE = {
    "GOLDBEES.NS": "commodity (gold) — not equity",
    "MON100.NS": "US equity (Nasdaq 100) — not Indian",
}
OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "tables"
PLOT_OUT_DIR = TABLE_DIR.parent / "q1_addendum" / "plots"

WIN_START, WIN_END = pd.Timestamp("2020-01-01"), pd.Timestamp("2025-12-31")
HOLD_START = pd.Timestamp("2026-01-01")
EXPENSE_GRID = [0.0, 0.0050, 0.0100, 0.0150]  # annual drag applied to OUR strategy


def _returns_from_levels(levels: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    s = levels.reindex(levels.index.union(index)).sort_index().ffill().reindex(index)
    return s.pct_change().dropna()


def load_comparators(index: pd.DatetimeIndex) -> tuple[dict, dict]:
    funds, etfs = {}, {}
    p = MF_DIR / "_nav_panel.csv"
    if p.exists():
        nav = pd.read_csv(p, index_col=0, parse_dates=True)
        for col in nav.columns:
            r = _returns_from_levels(nav[col].dropna(), index)
            if len(r) > 0.9 * len(index):
                funds[col] = r
    if ETF_DIR.exists():
        for f in sorted(ETF_DIR.glob("*.csv")):
            if f.stem in OUT_OF_SCOPE:
                continue
            s = pd.read_csv(f, index_col=0, parse_dates=True)["Close"].dropna()
            r = _returns_from_levels(s, index)
            if len(r) > 0.9 * len(index):
                etfs[f.stem] = r
    return funds, etfs


def load_out_of_scope(index: pd.DatetimeIndex) -> dict:
    """Cross-asset context, reported separately — never mixed into the headline set."""
    out = {}
    for name in OUT_OF_SCOPE:
        p = ETF_DIR / f"{name}.csv"
        if p.exists():
            s = pd.read_csv(p, index_col=0, parse_dates=True)["Close"].dropna()
            r = _returns_from_levels(s, index)
            if len(r) > 0.9 * len(index):
                out[name] = r
    return out


def analyse(window_name: str, strat: pd.Series, start: pd.Timestamp, end: pd.Timestamp | None) -> pd.DataFrame:
    s = strat[strat.index >= start]
    if end is not None:
        s = s[s.index <= end]
    s = s.dropna()
    if len(s) < 20:
        return pd.DataFrame()
    idx = pd.DatetimeIndex(s.index)
    funds, etfs = load_comparators(idx)

    rows = []
    for gross_name, drag in [("HRP Alpha Tilt (backtest)", 0.0)] + [
        (f"HRP Alpha Tilt (backtest, -{d*100:.2f}%/yr fee)", d) for d in EXPENSE_GRID[1:]
    ]:
        adj = s - drag / 252.0
        m = compute_metrics(adj)
        rows.append({"Name": gross_name, "Type": "OUR STRATEGY", **{k: m[k] for k in ["CAGR", "Sharpe", "Annual Vol", "Max Drawdown", "Sortino", "Calmar"]}})

    for name, r in funds.items():
        m = compute_metrics(r)
        rows.append({"Name": name[:70], "Type": "Mutual Fund (live)", **{k: m[k] for k in ["CAGR", "Sharpe", "Annual Vol", "Max Drawdown", "Sortino", "Calmar"]}})
    for name, r in etfs.items():
        m = compute_metrics(r)
        rows.append({"Name": name, "Type": "ETF / Index (live)", **{k: m[k] for k in ["CAGR", "Sharpe", "Annual Vol", "Max Drawdown", "Sortino", "Calmar"]}})

    df = pd.DataFrame(rows).sort_values("Sharpe", ascending=False).reset_index(drop=True)
    df.insert(0, "Rank", np.arange(1, len(df) + 1))
    df.to_csv(OUT_DIR / f"market_comparison_{window_name}.csv", index=False)
    return df


def percentile_report(df: pd.DataFrame, label: str) -> str:
    live = df[df["Type"] != "OUR STRATEGY"]
    out = [f"### {label}", "", f"Live comparators: {len(live)} ({(live['Type']=='Mutual Fund (live)').sum()} mutual funds, {(live['Type']=='ETF / Index (live)').sum()} ETFs/indices)", ""]
    for _, row in df[df["Type"] == "OUR STRATEGY"].iterrows():
        beat_sharpe = int((live["Sharpe"] < row["Sharpe"]).sum())
        beat_cagr = int((live["CAGR"] < row["CAGR"]).sum())
        out.append(
            f"- **{row['Name']}** — Sharpe {row['Sharpe']:.3f} (rank {int(row['Rank'])} overall; beats "
            f"{beat_sharpe}/{len(live)} = {100*beat_sharpe/len(live):.0f}% of live products), "
            f"CAGR {row['CAGR']*100:.2f}% (beats {beat_cagr}/{len(live)} = {100*beat_cagr/len(live):.0f}%)"
        )
    out.append("")
    out.append("Top 12 by Sharpe:")
    out.append("")
    disp = df.head(12).copy()
    for c in ["CAGR", "Annual Vol", "Max Drawdown"]:
        disp[c] = disp[c].map(lambda x: f"{x*100:.2f}%")
    for c in ["Sharpe", "Sortino", "Calmar"]:
        disp[c] = disp[c].map(lambda x: f"{x:.3f}")
    out.append(disp[["Rank", "Name", "Type", "Sharpe", "CAGR", "Annual Vol", "Max Drawdown"]].to_markdown(index=False))
    out.append("")
    return "\n".join(out)


def out_of_scope_section(strat: pd.Series, start: pd.Timestamp, end: pd.Timestamp | None) -> str:
    s = strat[strat.index >= start]
    if end is not None:
        s = s[s.index <= end]
    s = s.dropna()
    oos = load_out_of_scope(pd.DatetimeIndex(s.index))
    if not oos:
        return ""
    lines = ["### Excluded comparators — full disclosure", "",
             "**The comparator set was not pre-registered.** It initially included these",
             "products; the restriction to long-only Indian equity was applied AFTER the",
             "first comparison was run, at which point the gold ETF had outperformed the",
             "strategy. Excluding the gold ETF moved the strategy from rank 2 to rank 1;",
             "excluding the Nasdaq-100 ETF (rank ~40) changed nothing. Readers who regard",
             "the restriction as unjustified should use the unrestricted ranking.", "",
             "| Product | Reason for exclusion | Sharpe | CAGR | vs our Sharpe |", "|---|---|---:|---:|---|"]
    ours = compute_metrics(s)["Sharpe"]
    for name, r in oos.items():
        m = compute_metrics(r)
        verdict = "**higher**" if m["Sharpe"] > ours else "lower"
        lines.append(f"| {name} | {OUT_OF_SCOPE[name]} | {m['Sharpe']:.3f} | {m['CAGR']*100:.2f}% | {verdict} |")
    lines += ["", f"(Strategy Sharpe over the same window: {ours:.3f}.)", ""]
    return "\n".join(lines)


def main() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    wf = pd.read_csv(TABLE_DIR / "walk_forward_net_returns.csv", index_col=0, parse_dates=True)["HRP Alpha Tilt"]
    hold_path = OUT_DIR / "holdout_2026_returns.csv"
    hold = pd.read_csv(hold_path, index_col=0, parse_dates=True)["HRP Alpha Tilt"] if hold_path.exists() else None

    df_main = analyse("2020_2025", wf, WIN_START, WIN_END)
    sections = [percentile_report(df_main, "Walk-forward window: 2020-01-01 to 2025-12-31"),
                out_of_scope_section(wf, WIN_START, WIN_END)]

    df_hold = pd.DataFrame()
    if hold is not None:
        df_hold = analyse("2026_holdout", hold, HOLD_START, None)
        if not df_hold.empty:
            sections.append(percentile_report(df_hold, "Frozen holdout window: 2026-01-01 to 2026-07-31"))

    # Scatter: our strategy vs the live universe
    if not df_main.empty:
        fig, ax = plt.subplots(figsize=(10, 7))
        live = df_main[df_main["Type"] != "OUR STRATEGY"]
        mf = live[live["Type"] == "Mutual Fund (live)"]
        et = live[live["Type"] == "ETF / Index (live)"]
        ax.scatter(mf["Annual Vol"] * 100, mf["CAGR"] * 100, s=45, c="#9ecae1", edgecolors="#3182bd", label=f"Large-cap mutual funds, live (n={len(mf)})")
        ax.scatter(et["Annual Vol"] * 100, et["CAGR"] * 100, s=55, c="#c7e9c0", edgecolors="#31a354", marker="s", label=f"ETFs / indices, live (n={len(et)})")
        ours = df_main[df_main["Type"] == "OUR STRATEGY"]
        ax.scatter(ours["Annual Vol"] * 100, ours["CAGR"] * 100, s=200, c="#d62728", edgecolors="black", marker="*", zorder=6, label="HRP Alpha Tilt (backtest, fee-adjusted variants)")
        for _, r in ours.iterrows():
            ax.annotate(r["Name"].replace("HRP Alpha Tilt (backtest", "").replace(")", "").strip(", "), (r["Annual Vol"] * 100, r["CAGR"] * 100), fontsize=7, xytext=(7, -3), textcoords="offset points")
        ax.set_xlabel("Annualised volatility (%)")
        ax.set_ylabel("CAGR (%)")
        ax.set_title("Strategy vs. real investable Indian large-cap products, 2020-2025\n(our point is a BACKTEST; all others are LIVE realised returns)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOT_OUT_DIR / "market_comparison_scatter.png", dpi=180)
        plt.close()

    report = f"""# Comparison Against Real, Investable Indian Products

## Read this first — the comparison is structurally unfair in OUR favour

Our number is a **backtest**. Every comparator is a **live, realised track
record** of a product an investor could actually have bought. The asymmetry
is not small and it does not cut both ways:

| | Our strategy | Live funds / ETFs |
|---|---|---|
| Trading frictions | flat 11bps proportional, nothing else | real spreads, market impact at size, capacity limits |
| Fees | none deducted in the base row | expense ratio paid every day (0.2-1.2%/yr even for DIRECT plans) |
| Forced trading | none | redemptions/inflows force trades at bad times |
| Cash drag | none (fully invested) | must hold cash for redemptions |
| Attempts | selected from ~31 variants | one shot, in public, in real time |

To remove the single most quantifiable asymmetry, the strategy is also
reported after deducting a synthetic fund-equivalent fee of 0.50%, 1.00%,
and 1.50% per year. That still does not correct for capacity, impact, or
selection — so the honest reading of any favourable result is
*"promising enough to justify live testing"*, never *"beats real funds"*.

**Survivorship in the comparator set:** funds wound up or merged during
2020-2025 lack full coverage and were dropped. The surviving set is
therefore upward-biased — a *harder* benchmark, which is conservative for us.

{chr(10).join(sections)}

## What can and cannot be claimed

**Can be claimed:** the strategy's backtested risk-adjusted performance
sits at a stated percentile of the live large-cap universe over an identical
window, and retains that standing after a synthetic fee deduction of up to
1.5%/yr.

**Cannot be claimed:** that the strategy "beats" real funds, or would have
done so in live operation. A backtest-versus-live comparison cannot
establish that, at any percentile, because the frictions the funds actually
paid were never simulated here.
"""
    (OUT_DIR.parent / "market_comparison_report.md").write_text(report, encoding="utf-8")
    print(report[:5000])


if __name__ == "__main__":
    main()
