"""Factor attribution for the residual alpha engine.

Answers the key publication questions:
  - Which horizon contributes most to predictive IC?
  - Does residualization improve IC over raw momentum?
  - Which regimes produce the strongest / weakest IC?
  - How does turnover differ across strategies?
  - What is the per-horizon weight the IC-fusion assigns?

All computations use only the provided `test_dates` or `attribution_dates`
(never reaching into other folds). This module is diagnostic: its outputs
never feed back into portfolio construction.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from residual_alpha import HORIZONS, build_residual_momentum_features


# ---------------------------------------------------------------------------
# 1.  IC by horizon
# ---------------------------------------------------------------------------

def compute_ic_by_horizon(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    attribution_dates: pd.Index,
    horizons: list[int] | None = None,
) -> pd.DataFrame:
    """Spearman IC of residual momentum at each horizon on the attribution dates.

    Attribution dates should be OOS test dates (never used for fitting).
    The target is the cross-sectional residual return over `horizon` days.
    """
    if horizons is None:
        horizons = HORIZONS
    features = build_residual_momentum_features(close, returns)
    attr_set = set(pd.DatetimeIndex(attribution_dates))
    rows = []

    for h in horizons:
        feat_name = f"res_mom_{h}d"
        if feat_name not in features:
            continue
        feat = features[feat_name]

        future_raw = close.pct_change(h).shift(-h)
        residual_future = future_raw.sub(future_raw.mean(axis=1), axis=0)
        target = residual_future.rank(axis=1, pct=True).sub(0.5)

        ics: list[float] = []
        for date in feat.index:
            if date not in attr_set or date not in target.index:
                continue
            f_row = feat.loc[date].replace([np.inf, -np.inf], np.nan)
            t_row = target.loc[date].replace([np.inf, -np.inf], np.nan)
            valid = f_row.notna() & t_row.notna()
            if int(valid.sum()) < 5:
                continue
            ics.append(float(f_row[valid].corr(t_row[valid], method="spearman")))

        if ics:
            arr = np.asarray(ics, dtype=float)
            rows.append({
                "horizon_days": h,
                "IC_mean": float(np.nanmean(arr)),
                "IC_std": float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0,
                "IC_IR": float(np.nanmean(arr) / (np.nanstd(arr, ddof=1) + 1e-12))
                         if len(arr) > 1 else float("nan"),
                "IC_pos_frac": float(np.mean(arr > 0.0)),
                "n_obs": len(ics),
            })

    return (
        pd.DataFrame(rows).set_index("horizon_days")
        if rows else pd.DataFrame()
    )


# ---------------------------------------------------------------------------
# 2.  IC by feature (all features, sorted)
# ---------------------------------------------------------------------------

def compute_ic_by_feature(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    attribution_dates: pd.Index,
    horizon: int = 21,
) -> pd.DataFrame:
    """Spearman IC of every individual feature on the attribution dates.

    Allows direct comparison of residual vs raw momentum contributions.
    """
    features = build_residual_momentum_features(close, returns)
    attr_set = set(pd.DatetimeIndex(attribution_dates))

    future_raw = close.pct_change(horizon).shift(-horizon)
    residual_future = future_raw.sub(future_raw.mean(axis=1), axis=0)
    target = residual_future.rank(axis=1, pct=True).sub(0.5)

    rows = []
    for feat_name, feat in features.items():
        ics: list[float] = []
        for date in feat.index:
            if date not in attr_set or date not in target.index:
                continue
            f_row = feat.loc[date].replace([np.inf, -np.inf], np.nan)
            t_row = target.loc[date].replace([np.inf, -np.inf], np.nan)
            valid = f_row.notna() & t_row.notna()
            if int(valid.sum()) < 5:
                continue
            ics.append(float(f_row[valid].corr(t_row[valid], method="spearman")))

        if ics:
            arr = np.asarray(ics, dtype=float)
            rows.append({
                "feature": feat_name,
                "is_residual": feat_name.startswith("res_"),
                "IC_mean": float(np.nanmean(arr)),
                "IC_std": float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0,
                "IC_IR": float(np.nanmean(arr) / (np.nanstd(arr, ddof=1) + 1e-12))
                         if len(arr) > 1 else float("nan"),
                "IC_pos_frac": float(np.mean(arr > 0.0)),
                "n_obs": len(ics),
            })

    return (
        pd.DataFrame(rows).set_index("feature").sort_values("IC_mean", ascending=False)
        if rows else pd.DataFrame()
    )


# ---------------------------------------------------------------------------
# 3.  Residual vs raw comparison
# ---------------------------------------------------------------------------

def compute_residual_vs_raw_comparison(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    attribution_dates: pd.Index,
) -> pd.DataFrame:
    """Side-by-side IC comparison of residual vs raw momentum at each horizon.

    The key test: does beta-neutralization add predictive power?
    Positive IC_improvement means residual > raw; negative means raw wins.
    """
    features = build_residual_momentum_features(close, returns)
    attr_set = set(pd.DatetimeIndex(attribution_dates))
    rows = []

    for h in HORIZONS:
        future_raw = close.pct_change(h).shift(-h)
        residual_future = future_raw.sub(future_raw.mean(axis=1), axis=0)
        target = residual_future.rank(axis=1, pct=True).sub(0.5)

        for signal_type, feat_name in [("residual", f"res_mom_{h}d"), ("raw", f"raw_mom_{h}d")]:
            if feat_name not in features:
                continue
            feat = features[feat_name]
            ics: list[float] = []
            for date in feat.index:
                if date not in attr_set or date not in target.index:
                    continue
                f_row = feat.loc[date].replace([np.inf, -np.inf], np.nan)
                t_row = target.loc[date].replace([np.inf, -np.inf], np.nan)
                valid = f_row.notna() & t_row.notna()
                if int(valid.sum()) < 5:
                    continue
                ics.append(float(f_row[valid].corr(t_row[valid], method="spearman")))

            if ics:
                arr = np.asarray(ics, dtype=float)
                rows.append({
                    "horizon_days": h,
                    "signal_type": signal_type,
                    "IC_mean": float(np.nanmean(arr)),
                    "IC_std": float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0,
                    "n_obs": len(ics),
                })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    pivot = df.pivot(index="horizon_days", columns="signal_type", values="IC_mean")
    if "residual" in pivot.columns and "raw" in pivot.columns:
        pivot["IC_improvement"] = pivot["residual"] - pivot["raw"]
    return pivot.reset_index()


# ---------------------------------------------------------------------------
# 4.  Regime-conditional IC
# ---------------------------------------------------------------------------

def compute_ic_by_regime(
    alpha: pd.DataFrame,
    close: pd.DataFrame,
    attribution_dates: pd.Index,
    regime_labels: pd.Series,
    horizon: int = 21,
) -> pd.DataFrame:
    """IC of a pre-computed alpha signal split by discrete regime label.

    `regime_labels` is a Series with the same index as returns, integer labels.
    This reveals whether the alpha is regime-dependent.
    """
    future_raw = close.pct_change(horizon).shift(-horizon)
    residual_future = future_raw.sub(future_raw.mean(axis=1), axis=0)
    target = residual_future.rank(axis=1, pct=True).sub(0.5)

    attr_set = set(pd.DatetimeIndex(attribution_dates))
    rows = []
    for regime_id in sorted(regime_labels.dropna().unique()):
        regime_dates_all = set(regime_labels[regime_labels == regime_id].index)
        ics: list[float] = []
        for date in alpha.index:
            if date not in attr_set or date not in regime_dates_all:
                continue
            if date not in target.index:
                continue
            a = alpha.loc[date].replace([np.inf, -np.inf], np.nan)
            t = target.loc[date].replace([np.inf, -np.inf], np.nan)
            valid = a.notna() & t.notna()
            if int(valid.sum()) < 5:
                continue
            ics.append(float(a[valid].corr(t[valid], method="spearman")))

        if ics:
            arr = np.asarray(ics, dtype=float)
            rows.append({
                "regime": int(regime_id),
                "IC_mean": float(np.nanmean(arr)),
                "IC_std": float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0,
                "IC_IR": float(np.nanmean(arr) / (np.nanstd(arr, ddof=1) + 1e-12))
                         if len(arr) > 1 else float("nan"),
                "IC_pos_frac": float(np.mean(arr > 0.0)),
                "n_obs": len(ics),
            })

    return (
        pd.DataFrame(rows).set_index("regime")
        if rows else pd.DataFrame()
    )


# ---------------------------------------------------------------------------
# 5.  IC time series (for stability analysis)
# ---------------------------------------------------------------------------

def compute_rolling_ic_timeseries(
    alpha: pd.DataFrame,
    close: pd.DataFrame,
    attribution_dates: pd.Index,
    horizon: int = 21,
    rolling_window: int = 63,
) -> pd.DataFrame:
    """Rolling Spearman IC over the attribution period.

    Shows whether IC is stable across time or concentrated in specific periods.
    """
    future_raw = close.pct_change(horizon).shift(-horizon)
    residual_future = future_raw.sub(future_raw.mean(axis=1), axis=0)
    target = residual_future.rank(axis=1, pct=True).sub(0.5)

    attr_set = set(pd.DatetimeIndex(attribution_dates))
    daily_ics: list[tuple] = []

    for date in alpha.index:
        if date not in attr_set or date not in target.index:
            continue
        a = alpha.loc[date].replace([np.inf, -np.inf], np.nan)
        t = target.loc[date].replace([np.inf, -np.inf], np.nan)
        valid = a.notna() & t.notna()
        if int(valid.sum()) < 5:
            continue
        daily_ics.append((date, float(a[valid].corr(t[valid], method="spearman"))))

    if not daily_ics:
        return pd.DataFrame()

    ic_series = pd.Series(
        [x[1] for x in daily_ics],
        index=pd.DatetimeIndex([x[0] for x in daily_ics]),
        name="daily_IC",
    ).sort_index()

    rolling_mean = ic_series.rolling(rolling_window, min_periods=max(rolling_window // 3, 5)).mean()
    return pd.DataFrame({"daily_IC": ic_series, "rolling_IC_mean": rolling_mean})


# ---------------------------------------------------------------------------
# 6.  Turnover attribution
# ---------------------------------------------------------------------------

def compute_turnover_metrics(
    weights: pd.DataFrame,
    strategy_name: str,
) -> dict[str, float]:
    """Detailed turnover statistics for a weight series."""
    diff = weights.diff().fillna(0.0)
    daily_turnover = diff.abs().sum(axis=1)
    rebalance_mask = daily_turnover > 1e-6

    return {
        "strategy": strategy_name,
        "mean_daily_turnover": float(daily_turnover.mean()),
        "annualized_two_way_turnover": float(daily_turnover.mean() * 252),
        "rebalance_day_avg_turnover": float(daily_turnover[rebalance_mask].mean())
                                       if rebalance_mask.any() else 0.0,
        "n_rebalance_days": int(rebalance_mask.sum()),
        "max_single_day_turnover": float(daily_turnover.max()),
        "pct_zero_turnover_days": float((~rebalance_mask).mean()),
    }


# ---------------------------------------------------------------------------
# 7.  Full attribution report
# ---------------------------------------------------------------------------

def generate_attribution_report(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    alpha_scores: pd.DataFrame,
    weights_dict: dict[str, pd.DataFrame],
    test_dates: pd.Index,
    fold_id: str,
    output_dir: Path | None = None,
    regime_labels: pd.Series | None = None,
    val_ic_by_feature: dict[str, float] | None = None,
) -> dict[str, pd.DataFrame | dict]:
    """Generate and optionally save the complete attribution report for one fold.

    Returns a dict of named DataFrames/dicts. All diagnostics are OOS (test fold).
    Never used for weight construction — pure measurement and reporting.
    """
    report: dict[str, pd.DataFrame | dict] = {}

    # IC by horizon (residual momentum, test fold)
    ic_horizon = compute_ic_by_horizon(close, returns, test_dates)
    if not ic_horizon.empty:
        report["ic_by_horizon"] = ic_horizon

    # IC by feature (all features, test fold)
    ic_feature = compute_ic_by_feature(close, returns, test_dates, horizon=21)
    if not ic_feature.empty:
        report["ic_by_feature"] = ic_feature

    # Residual vs raw comparison
    res_vs_raw = compute_residual_vs_raw_comparison(close, returns, test_dates)
    if not res_vs_raw.empty:
        report["residual_vs_raw"] = res_vs_raw

    # Rolling IC time series for the primary alpha signal
    if "Residual Alpha Tilt" in weights_dict:
        ic_ts = compute_rolling_ic_timeseries(alpha_scores, close, test_dates, horizon=21)
        if not ic_ts.empty:
            report["ic_timeseries"] = ic_ts

    # Regime-conditional IC
    if regime_labels is not None:
        ic_regime = compute_ic_by_regime(alpha_scores, close, test_dates, regime_labels)
        if not ic_regime.empty:
            report["ic_by_regime"] = ic_regime

    # Turnover attribution
    turnover_rows = [compute_turnover_metrics(w, name) for name, w in weights_dict.items()]
    if turnover_rows:
        report["turnover_attribution"] = pd.DataFrame(turnover_rows).set_index("strategy")

    # Validation-IC feature weights (from training phase)
    if val_ic_by_feature:
        ic_df = (
            pd.Series(val_ic_by_feature, name="val_IC")
            .sort_values(ascending=False)
            .to_frame()
        )
        ic_df["is_residual"] = ic_df.index.str.startswith("res_")
        report["val_ic_feature_weights"] = ic_df

    # Save to disk
    if output_dir is not None:
        output_dir = Path(output_dir)
        summary: dict = {}
        for name, obj in report.items():
            if isinstance(obj, pd.DataFrame):
                path = output_dir / f"{fold_id}_attr_{name}.csv"
                obj.to_csv(path)
                summary[name] = str(path)
            elif isinstance(obj, dict):
                summary[name] = obj

        (output_dir / f"{fold_id}_attr_summary.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8"
        )

    return report


# ---------------------------------------------------------------------------
# 8.  Cross-fold aggregation
# ---------------------------------------------------------------------------

def aggregate_attribution_across_folds(
    fold_reports: list[dict],
    output_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Concatenate attribution DataFrames across all folds for a full-period view."""
    aggregated: dict[str, list[pd.DataFrame]] = {}
    for report in fold_reports:
        for key, obj in report.items():
            if isinstance(obj, pd.DataFrame) and not obj.empty:
                aggregated.setdefault(key, []).append(obj)

    out: dict[str, pd.DataFrame] = {}
    for key, frames in aggregated.items():
        try:
            if key in ("ic_by_horizon", "residual_vs_raw", "ic_by_feature",
                       "val_ic_feature_weights", "ic_by_regime", "turnover_attribution"):
                # Average numeric columns across folds
                combined = pd.concat(frames)
                numeric = combined.select_dtypes(include="number")
                out[key] = numeric.groupby(combined.index).mean()
            elif key == "ic_timeseries":
                out[key] = pd.concat(frames).sort_index()
            else:
                out[key] = pd.concat(frames)
        except Exception:
            pass

    if output_dir is not None:
        output_dir = Path(output_dir)
        for key, df in out.items():
            df.to_csv(output_dir / f"aggregate_attr_{key}.csv")

    return out
