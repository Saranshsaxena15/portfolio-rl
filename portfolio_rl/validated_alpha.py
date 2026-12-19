"""Validation-gated alpha tilts over HRP.

This module is intentionally conservative.  It does not introduce a larger
neural model.  Instead, it asks a practical quant question before allowing any
alpha tilt into the test fold:

"Did this alpha signal add value on the validation fold net of costs?"

The candidate tilt strengths are fixed in advance and selected only with the
validation fold.  The test fold is never used for model choice.
"""
from __future__ import annotations

import json
import math
from collections import OrderedDict
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from alpha_forecast import alpha_ic_summary, hrp_alpha_tilt_weights
from backtest_engine import run_backtest
from config import ExperimentConfig, TABLE_DIR


@dataclass(frozen=True)
class ValidationGatedAlphaConfig:
    """Small, pre-registered alpha budget grid.

    The grid is deliberately tiny to reduce validation-fold overfitting.  A
    zero-tilt candidate is always included so the model can choose not to trade
    alpha when validation evidence is weak.
    """

    candidate_tilts: tuple[float, ...] = (0.0, 0.45, 0.70)
    max_weight: float = 0.16
    smoothing: float = 0.25
    no_trade_band: float = 0.10
    min_validation_ic: float = 0.0
    min_active_mean_daily: float = 0.0
    min_sharpe_improvement: float = 0.0
    turnover_penalty: float = 0.60
    drawdown_penalty: float = 0.10


def _ann_sharpe(returns: pd.Series, rf_annual: float) -> float:
    r = returns.dropna().astype(float)
    if len(r) < 3:
        return float("nan")
    excess = r - rf_annual / 252.0
    vol = float(r.std(ddof=1))
    if vol <= 1e-12:
        return float("nan")
    return float(excess.mean() / vol * math.sqrt(252.0))


def _max_drawdown(returns: pd.Series) -> float:
    r = returns.dropna().astype(float)
    if r.empty:
        return float("nan")
    wealth = (1.0 + r).cumprod()
    return float((wealth / wealth.cummax() - 1.0).min())


def _candidate_weights(
    name: str,
    tilt: float,
    hrp_weights: pd.DataFrame,
    alpha: pd.DataFrame,
    returns: pd.DataFrame,
    exp_cfg: ExperimentConfig,
    cfg: ValidationGatedAlphaConfig,
) -> pd.DataFrame:
    if tilt <= 1e-12:
        return hrp_weights.reindex(returns.index).ffill().bfill()
    return hrp_alpha_tilt_weights(
        hrp_weights,
        alpha,
        returns,
        exp_cfg,
        tilt_strength=tilt,
        max_weight=cfg.max_weight,
        smoothing=cfg.smoothing,
        no_trade_band=cfg.no_trade_band,
    )


def validation_gated_alpha_tilt_weights(
    hrp_weights: pd.DataFrame,
    alpha: pd.DataFrame,
    close: pd.DataFrame,
    returns: pd.DataFrame,
    val_index: pd.Index,
    fold_id: str,
    exp_cfg: ExperimentConfig,
    cfg: ValidationGatedAlphaConfig | None = None,
) -> tuple[OrderedDict[str, pd.DataFrame], dict[str, float]]:
    """Select a conservative alpha tilt using validation data only."""

    cfg = cfg or ValidationGatedAlphaConfig()
    val_index = pd.DatetimeIndex(val_index).intersection(returns.index)
    candidates: dict[str, pd.DataFrame] = {}
    candidate_rows: list[dict[str, float | str | bool]] = []

    hrp_bt = run_backtest(
        "validation_hrp_reference",
        fold_id,
        returns,
        hrp_weights,
        val_index,
        exp_cfg,
    )
    hrp_val = hrp_bt.returns
    hrp_sharpe = _ann_sharpe(hrp_val, exp_cfg.risk_free_rate_annual)
    val_ic = alpha_ic_summary(alpha, close, val_index, horizon=5)
    ic_mean = float(val_ic.get("IC Mean", float("nan")))

    for tilt in cfg.candidate_tilts:
        name = f"tilt_{tilt:.2f}"
        w = _candidate_weights(name, tilt, hrp_weights, alpha, returns, exp_cfg, cfg)
        candidates[name] = w
        bt = run_backtest(name, fold_id, returns, w, val_index, exp_cfg)
        aligned = pd.concat([bt.returns, hrp_val], axis=1).dropna()
        active = aligned.iloc[:, 0] - aligned.iloc[:, 1] if not aligned.empty else pd.Series(dtype=float)
        sharpe = _ann_sharpe(bt.returns, exp_cfg.risk_free_rate_annual)
        avg_turnover = float(bt.turnover.mean()) if len(bt.turnover) else 0.0
        drawdown = _max_drawdown(bt.returns)
        active_mean = float(active.mean()) if len(active) else float("nan")
        sharpe_improvement = float(sharpe - hrp_sharpe) if np.isfinite(sharpe) and np.isfinite(hrp_sharpe) else float("nan")
        eligible = (
            tilt <= 1e-12
            or (
                np.isfinite(ic_mean)
                and ic_mean > cfg.min_validation_ic
                and np.isfinite(active_mean)
                and active_mean > cfg.min_active_mean_daily
                and np.isfinite(sharpe_improvement)
                and sharpe_improvement > cfg.min_sharpe_improvement
            )
        )
        score = (
            (sharpe if np.isfinite(sharpe) else -99.0)
            - cfg.turnover_penalty * avg_turnover
            + cfg.drawdown_penalty * (drawdown if np.isfinite(drawdown) else -1.0)
        )
        candidate_rows.append(
            {
                "candidate": name,
                "tilt_strength": float(tilt),
                "validation_ic_mean": ic_mean,
                "validation_sharpe": float(sharpe),
                "hrp_validation_sharpe": float(hrp_sharpe),
                "validation_sharpe_improvement": sharpe_improvement,
                "validation_active_mean_daily": active_mean,
                "validation_avg_turnover": avg_turnover,
                "validation_max_drawdown": float(drawdown),
                "eligible": bool(eligible),
                "selection_score": float(score if eligible else -99.0),
            }
        )

    candidate_table = pd.DataFrame(candidate_rows)
    selected_row = candidate_table.sort_values(["selection_score", "tilt_strength"], ascending=[False, True]).iloc[0]
    selected_name = str(selected_row["candidate"])
    selected_weights = candidates[selected_name]

    out = OrderedDict()
    out["Validation-Gated Alpha Tilt"] = selected_weights
    diag = {
        "selected_candidate": selected_name,
        "selected_tilt_strength": float(selected_row["tilt_strength"]),
        "validation_ic_mean": ic_mean,
        "validation_ic_ir": float(val_ic.get("IC IR", float("nan"))),
        "validation_ic_positive_fraction": float(val_ic.get("IC Positive Fraction", float("nan"))),
        "hrp_validation_sharpe": float(hrp_sharpe),
        "selected_validation_sharpe": float(selected_row["validation_sharpe"]),
        "selected_validation_active_mean_daily": float(selected_row["validation_active_mean_daily"]),
        "selected_validation_avg_turnover": float(selected_row["validation_avg_turnover"]),
        **{f"cfg_{k}": str(v) if isinstance(v, tuple) else float(v) for k, v in asdict(cfg).items()},
    }
    candidate_table.to_csv(TABLE_DIR / f"{fold_id}_validation_gated_alpha_candidates.csv", index=False)
    (TABLE_DIR / f"{fold_id}_validation_gated_alpha_diagnostics.json").write_text(
        json.dumps(diag, indent=2),
        encoding="utf-8",
    )
    return out, diag
