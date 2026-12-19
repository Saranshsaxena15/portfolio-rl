"""Leakage-free walk-forward evaluation and publication outputs."""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from advanced_experts import generate_advanced_experts
from alpha_forecast import (
    alpha_ic_summary,
    alpha_to_sparse_weights,
    hrp_alpha_tilt_weights,
    train_predict_alpha,
)
from backtest_engine import BacktestResult, run_backtest
from benchmarks_modern import (
    TorchAllocatorConfig,
    deep_allocator_weights,
    generate_classical_benchmark_weights,
)
from config import ExperimentConfig, MODEL_DIR, PLOT_DIR, RESULTS_DIR, TABLE_DIR, ensure_dirs
from data_pipeline import (
    build_panel,
    default_universe,
    load_market_index_returns,
    load_price_data,
    write_data_manifest,
)
from ensemble_gate import MixtureOfExpertsGate, RegimeStateModel, blend_expert_weights
from feature_engineering import CausalFeatureScaler, build_asset_features, feature_tensor
from macro_features import build_macro_state_features, load_macro_proxy_prices
from metrics import metrics_table
from research_v2 import generate_research_v2_weights
from robust_alpha import generate_robust_meta_alpha_weights
from residual_alpha import generate_residual_alpha_weights, residual_alpha_ic_summary
from factor_attribution import generate_attribution_report, aggregate_attribution_across_folds
from alpha_signal_v2 import generate_v2_alpha_weights
from stat_tests import newey_west_ttest, paired_block_bootstrap, spa_test, white_reality_check
from validated_alpha import validation_gated_alpha_tilt_weights
from walk_forward import make_walk_forward_folds


PRIMARY_LEARNED_STRATEGIES = [
    "V2 Alpha Tilt",
    "V2 Sparse Tilt",
    "V2 Alpha Vol Target",
    "Residual Alpha Tilt",
    "Sparse Conviction Tilt",
    "Residual Alpha Vol Target",
    "Sparse Conv Vol Target",
    "Validation-Gated Alpha Tilt",
    "Robust Meta Alpha Tilt",
    "Dynamic Graph Alpha Tilt",
    "HRP Alpha Tilt",
    "Alpha Forecast Sparse",
    "Alpha-MoE",
    "ML Factor Ranker",
    "Graph Momentum",
    "Factor Momentum",
    "Factor Reversal",
    "Crisis Defense",
    "Regime-Adaptive MoE",
]

PRIMARY_RISK_BASELINES = [
    "HRP",
    "Equal Weight",
    "Risk Parity",
    "Minimum Variance",
    "Real NIFTY50 Index",
]


def _fold_segment(panel: dict[str, pd.DataFrame], fold) -> dict[str, pd.DataFrame]:
    idx = panel["returns"].index
    mask = (idx >= fold.train_start) & (idx <= fold.test_end)
    dates = idx[mask]
    return {
        "close": panel["close"].loc[dates],
        "returns": panel["returns"].loc[dates],
        "volume": panel["volume"].loc[dates] if "volume" in panel else None,
    }


def _expert_realized_returns(
    segment_returns: pd.DataFrame,
    expert_weights: OrderedDict[str, pd.DataFrame],
    fit_index: pd.Index,
    cfg: ExperimentConfig,
    fold_id: str,
) -> pd.DataFrame:
    data = {}
    for name, weights in expert_weights.items():
        bt = run_backtest(name, fold_id, segment_returns, weights, fit_index, cfg)
        data[name] = bt.returns
    return pd.DataFrame(data)


def _save_plots(all_returns: pd.DataFrame, table: pd.DataFrame) -> None:
    wealth = (1.0 + all_returns.fillna(0.0)).cumprod()
    ax = wealth.plot(figsize=(14, 7), linewidth=1.6)
    ax.set_title("Walk-Forward Net Cumulative Returns")
    ax.set_ylabel("Growth of 1.0")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "wf_cumulative_returns.png", dpi=150)
    plt.close()

    dd = wealth.div(wealth.cummax()).sub(1.0)
    ax = dd.plot(figsize=(14, 7), linewidth=1.3)
    ax.set_title("Walk-Forward Drawdowns")
    ax.set_ylabel("Drawdown")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "wf_drawdowns.png", dpi=150)
    plt.close()

    cols = ["CAGR", "Sharpe", "Calmar", "Max Drawdown", "Avg Turnover"]
    plot_df = table[cols].copy()
    ax = plot_df.sort_values("Sharpe").plot(kind="barh", figsize=(12, 8))
    ax.set_title("Key Metrics by Strategy")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "wf_metrics_bar.png", dpi=150)
    plt.close()


def _write_pairwise_superiority_tests(oos_returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for strategy in PRIMARY_LEARNED_STRATEGIES:
        if strategy not in oos_returns:
            continue
        for baseline in PRIMARY_RISK_BASELINES:
            if baseline not in oos_returns or strategy == baseline:
                continue
            aligned = oos_returns[[strategy, baseline]].dropna()
            if aligned.empty:
                continue
            diff = aligned[strategy] - aligned[baseline]
            nw = newey_west_ttest(diff)
            boot = paired_block_bootstrap(aligned[strategy], aligned[baseline], n_boot=1000)
            rows.append(
                {
                    "Strategy": strategy,
                    "Baseline": baseline,
                    "Mean Daily Excess": nw.get("mean", np.nan),
                    "Newey-West t": nw.get("t", np.nan),
                    "Newey-West p approx": nw.get("p_approx", np.nan),
                    "Bootstrap Mean Excess": boot.get("observed_mean", np.nan),
                    "Bootstrap p one-sided": boot.get("p_value_one_sided", np.nan),
                    "Bootstrap CI Low": boot.get("ci_low", np.nan),
                    "Bootstrap CI High": boot.get("ci_high", np.nan),
                    "Observations": float(len(aligned)),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "pairwise_superiority_tests.csv", index=False)
    return out


def _write_key_claims(table: pd.DataFrame, pairwise: pd.DataFrame) -> None:
    claims: dict[str, object] = {
        "allowed_claim": (
            "The cross-sectional alpha forecast combined with HRP risk allocation is "
            "promising in this run, but superiority is not established after broad "
            "multiple-testing correction."
        ),
        "forbidden_claim": "Do not claim universal or proven superiority over all baselines.",
        "top_sharpe": {},
        "critical_pairwise_tests": [],
    }
    for strategy in [
        "V2 Alpha Tilt",
        "V2 Sparse Tilt",
        "V2 Alpha Vol Target",
        "Residual Alpha Tilt",
        "Sparse Conviction Tilt",
        "Residual Alpha Vol Target",
        "Sparse Conv Vol Target",
        "Validation-Gated Alpha Tilt",
        "HRP Alpha Tilt",
        "HRP",
        "Equal Weight",
        "Risk Parity",
        "Minimum Variance",
        "Real NIFTY50 Index",
    ]:
        if strategy in table.index:
            claims["top_sharpe"][strategy] = {
                "CAGR": float(table.loc[strategy, "CAGR"]),
                "Sharpe": float(table.loc[strategy, "Sharpe"]),
                "Max Drawdown": float(table.loc[strategy, "Max Drawdown"]),
                "Avg Turnover": float(table.loc[strategy, "Avg Turnover"]),
            }
    if not pairwise.empty:
        critical = pairwise[
            (pairwise["Strategy"].isin([
                "Residual Alpha Tilt", "Sparse Conviction Tilt",
                "Residual Alpha Vol Target", "Sparse Conv Vol Target",
                "Validation-Gated Alpha Tilt", "HRP Alpha Tilt",
            ]))
            & pairwise["Baseline"].isin([
                "HRP", "Equal Weight", "Risk Parity", "Minimum Variance", "Real NIFTY50 Index",
            ])
        ]
        claims["critical_pairwise_tests"] = critical.to_dict("records")
    (TABLE_DIR / "key_claims.json").write_text(json.dumps(claims, indent=2), encoding="utf-8")


def _write_multiple_testing_by_baseline(oos_returns: pd.DataFrame) -> None:
    out = {}
    for baseline in PRIMARY_RISK_BASELINES:
        if baseline not in oos_returns:
            continue
        competitors = oos_returns.drop(columns=[baseline], errors="ignore")
        out[baseline] = {
            "white_reality_check": white_reality_check(competitors, oos_returns[baseline], n_boot=500),
            "spa": spa_test(competitors, oos_returns[baseline], n_boot=500),
        }
    (TABLE_DIR / "multiple_testing_by_baseline.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def _load_rl_weights(
    segment_returns: pd.DataFrame,
    segment_features: np.ndarray,
    fold_id: str,
    cfg: ExperimentConfig,
    lookback: int = 20,
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    try:
        from stable_baselines3 import A2C, DDPG, PPO, SAC, TD3
        from train_rl import CostAwarePortfolioEnv
    except Exception:
        return out
    algo_map = {"PPO": PPO, "A2C": A2C, "DDPG": DDPG, "SAC": SAC, "TD3": TD3}
    for algo, cls in algo_map.items():
        path = MODEL_DIR / f"{fold_id}_{algo.lower()}.zip"
        if not path.exists():
            continue
        try:
            model = cls.load(path)
            env = CostAwarePortfolioEnv(
                segment_returns.values,
                segment_features,
                cfg.costs,
                lookback=lookback,
                cash_rate_daily=cfg.cash_rate_annual / 252.0,
            )
            rows = []
            obs, _ = env.reset()
            done = False
            while not done:
                date = segment_returns.index[env.t]
                action, _ = model.predict(obs, deterministic=True)
                action = np.clip(np.asarray(action, dtype=float), 0.0, None)
                if action.sum() <= 1e-12:
                    action = np.r_[np.ones(segment_returns.shape[1]) / segment_returns.shape[1], 0.0]
                action = action / action.sum()
                row = pd.Series(action[:-1], index=segment_returns.columns, name=date)
                row[cfg.cash_name] = action[-1]
                rows.append(row)
                obs, _, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)
            if rows:
                w = pd.DataFrame(rows).reindex(segment_returns.index).ffill().bfill()
                out[f"RL {algo}"] = w
        except Exception as exc:
            skip_path = TABLE_DIR / f"{fold_id}_{algo.lower()}_rl_skip.txt"
            skip_path.write_text(str(exc), encoding="utf-8")
    return out


def evaluate(
    cfg: ExperimentConfig,
    n_tickers: int | None,
    allow_download: bool,
    max_folds: int | None,
    include_deep: bool,
    include_rl: bool,
    include_flagship: bool,
) -> None:
    ensure_dirs()
    tickers = default_universe(n_tickers)
    raw = load_price_data(tickers, cfg, allow_download=allow_download)
    tickers = [t for t in tickers if t in raw]
    if len(tickers) < 5:
        raise RuntimeError("Too few tickers loaded. Check cached data or allow downloads.")
    panel = build_panel({t: raw[t] for t in tickers})
    write_data_manifest(tickers, cfg)
    macro_close = load_macro_proxy_prices(cfg, allow_download=allow_download)
    macro_state = build_macro_state_features(macro_close, panel["returns"].index)

    raw_features = build_asset_features(panel["close"], panel["returns"])
    folds = make_walk_forward_folds(panel["returns"].index, cfg.folds)
    if max_folds is not None:
        folds = folds[:max_folds]
    if not folds:
        raise RuntimeError("No valid walk-forward folds available.")

    all_results: list[BacktestResult] = []
    regime_rows = []
    fold_rows = []
    alpha_ic_rows = []
    residual_ic_rows = []
    fold_attribution_reports = []
    for fold in folds:
        train_mask, val_mask, test_mask = fold.masks(panel["returns"].index)
        train_idx = panel["returns"].index[train_mask.values]
        val_idx = panel["returns"].index[val_mask.values]
        test_idx = panel["returns"].index[test_mask.values]
        segment = _fold_segment(panel, fold)

        scaler = CausalFeatureScaler().fit(raw_features, train_idx)
        scaled_features = scaler.transform(raw_features)
        seg_features = feature_tensor(scaled_features, tickers, segment["returns"].index)

        weights = generate_classical_benchmark_weights(segment["returns"], cfg)
        advanced_weights, factor_state = generate_advanced_experts(
            segment["close"],
            segment["returns"],
            segment["volume"],
            train_idx,
            val_idx,
            cfg,
        )
        weights.update(advanced_weights)

        alpha_score, alpha_diag = train_predict_alpha(
            segment["close"],
            segment["returns"],
            segment["volume"],
            train_idx,
        )
        alpha_diag_path = TABLE_DIR / f"{fold.fold_id}_alpha_forecast_diagnostics.json"
        alpha_diag_path.write_text(json.dumps(alpha_diag, indent=2), encoding="utf-8")
        alpha_score.to_csv(TABLE_DIR / f"{fold.fold_id}_alpha_forecasts.csv")
        for split, idx in (("Train", train_idx), ("Validation", val_idx), ("Test", test_idx)):
            alpha_ic_rows.append(
                {
                    "Fold": fold.fold_id,
                    "Split": split,
                    **alpha_ic_summary(alpha_score, segment["close"], idx, horizon=5),
                }
            )
        weights["Alpha Forecast Sparse"] = alpha_to_sparse_weights(alpha_score, segment["returns"], cfg)
        weights["HRP Alpha Tilt"] = hrp_alpha_tilt_weights(
            weights["HRP"],
            alpha_score,
            segment["returns"],
            cfg,
        )
        validated_weights, validated_diag = validation_gated_alpha_tilt_weights(
            weights["HRP"],
            alpha_score,
            segment["close"],
            segment["returns"],
            val_idx,
            fold.fold_id,
            cfg,
        )
        weights.update(validated_weights)
        robust_weights, robust_diag = generate_robust_meta_alpha_weights(
            segment["close"],
            segment["returns"],
            segment["volume"],
            weights["HRP"],
            train_idx,
            val_idx,
            fold.fold_id,
            cfg,
        )
        weights.update(robust_weights)

        # --- Residual alpha engine (Phase 6 research direction) ---
        try:
            res_alpha_weights, res_alpha_diag = generate_residual_alpha_weights(
                segment["close"],
                segment["returns"],
                segment["volume"],
                weights["HRP"],
                train_idx,
                val_idx,
                fold.fold_id,
                cfg,
            )
            weights.update(res_alpha_weights)
            (TABLE_DIR / f"{fold.fold_id}_residual_alpha_diag.json").write_text(
                json.dumps(res_alpha_diag, indent=2, default=str), encoding="utf-8"
            )
            # IC diagnostics for residual alpha (train / val / test splits)
            res_scores = res_alpha_weights.get("Residual Alpha Tilt")
            if res_scores is None:
                # Use the first available residual strategy's score proxy
                res_scores = list(res_alpha_weights.values())[0] if res_alpha_weights else None
            # Recompute alpha scores from diag (use IC-fusion fallback for IC measurement)
            from residual_alpha import build_residual_momentum_features, _ic_weighted_fusion
            res_features = build_residual_momentum_features(segment["close"], segment["returns"])
            val_ic_map = res_alpha_diag.get("val_ic_by_feature", {})
            res_alpha_proxy = _ic_weighted_fusion(
                res_features, val_ic_map,
                [n for n in val_ic_map if n in res_features],
            )
            for split, idx in (("Train", train_idx), ("Validation", val_idx), ("Test", test_idx)):
                ic_row = residual_alpha_ic_summary(res_alpha_proxy, segment["close"], idx, horizon=21)
                residual_ic_rows.append({
                    "Fold": fold.fold_id,
                    "Split": split,
                    **ic_row,
                })
            # Factor attribution (OOS test fold only)
            attr_report = generate_attribution_report(
                segment["close"],
                segment["returns"],
                res_alpha_proxy,
                {k: v for k, v in res_alpha_weights.items()},
                test_idx,
                fold.fold_id,
                output_dir=TABLE_DIR,
                val_ic_by_feature=val_ic_map,
            )
            fold_attribution_reports.append(attr_report)
        except Exception as exc:
            (TABLE_DIR / f"{fold.fold_id}_residual_alpha_skip.txt").write_text(
                str(exc), encoding="utf-8"
            )

        # --- V2 enhanced alpha (GBT + focused features + IC filtering) ---
        try:
            v2_weights, v2_diag = generate_v2_alpha_weights(
                segment["close"],
                segment["returns"],
                segment["volume"],
                weights["HRP"],
                train_idx,
                val_idx,
                fold.fold_id,
                cfg,
            )
            weights.update(v2_weights)
            (TABLE_DIR / f"{fold.fold_id}_v2_alpha_diag.json").write_text(
                json.dumps(v2_diag, indent=2, default=str), encoding="utf-8"
            )
        except Exception as exc:
            (TABLE_DIR / f"{fold.fold_id}_v2_alpha_skip.txt").write_text(
                str(exc), encoding="utf-8"
            )

        if include_flagship:
            try:
                flagship_weights, flagship_regimes, flagship_diag = generate_research_v2_weights(
                    segment["close"],
                    segment["returns"],
                    segment["volume"],
                    weights["HRP"],
                    train_idx,
                    val_idx,
                    fold.fold_id,
                    cfg,
                )
                weights.update(flagship_weights)
                flagship_regimes.add_prefix("research_v2_").to_csv(TABLE_DIR / f"{fold.fold_id}_research_v2_state.csv")
            except Exception as exc:
                (TABLE_DIR / f"{fold.fold_id}_research_v2_skip.txt").write_text(str(exc), encoding="utf-8")

        if include_deep:
            seg_train = pd.Series(segment["returns"].index.isin(train_idx), index=segment["returns"].index)
            seg_val = pd.Series(segment["returns"].index.isin(val_idx), index=segment["returns"].index)
            for kind in ("LSTM", "GRU", "Vanilla Transformer", "EIIE"):
                weights[kind] = deep_allocator_weights(
                    seg_features,
                    segment["returns"],
                    seg_train,
                    seg_val,
                    TorchAllocatorConfig(kind=kind),
                )

        if include_rl:
            weights.update(_load_rl_weights(segment["returns"], seg_features, fold.fold_id, cfg))

        regime_model = RegimeStateModel(cfg.n_regimes, cfg.seed).fit(segment["returns"], train_idx)
        regime_probs = regime_model.predict_proba(segment["returns"])
        regime_probs.to_csv(TABLE_DIR / f"{fold.fold_id}_regime_probabilities.csv")
        regime_rows.append(regime_probs.assign(Fold=fold.fold_id))

        gate_experts = OrderedDict(
            (k, weights[k])
            for k in weights.keys()
            if k in {"Equal Weight", "HRP", "Shrinkage MVO", "Risk Parity", "Momentum", "Black-Litterman"}
        )
        fit_idx = segment["returns"].index[segment["returns"].index.isin(val_idx)]
        expert_fit_returns = _expert_realized_returns(segment["returns"], gate_experts, fit_idx, cfg, fold.fold_id)
        gate = MixtureOfExpertsGate(cfg.gate_turnover_smoothing, cfg.seed).fit(regime_probs, expert_fit_returns, fit_idx)
        gate_probs = gate.probabilities(regime_probs)
        gate_probs.to_csv(TABLE_DIR / f"{fold.fold_id}_gate_probabilities.csv")
        weights["Regime-Adaptive MoE"] = blend_expert_weights(gate_experts, gate_probs, cfg)

        alpha_experts = OrderedDict(
            (k, weights[k])
            for k in weights.keys()
            if k
            in {
                "HRP",
                "Risk Parity",
                "Factor Momentum",
                "Factor Reversal",
                "Factor LowVol",
                "Trend Breakout",
                "Graph Momentum",
                "ML Factor Ranker",
                "Alpha Forecast Sparse",
                "HRP Alpha Tilt",
                "Crisis Defense",
            }
        )
        alpha_state = pd.concat(
            [
                regime_probs,
                factor_state.reindex(regime_probs.index).fillna(0.0),
                macro_state.reindex(regime_probs.index).fillna(0.0),
            ],
            axis=1,
        )
        alpha_fit_returns = _expert_realized_returns(segment["returns"], alpha_experts, fit_idx, cfg, fold.fold_id)
        alpha_gate = MixtureOfExpertsGate(cfg.gate_turnover_smoothing, cfg.seed + 17).fit(
            alpha_state,
            alpha_fit_returns,
            fit_idx,
        )
        alpha_gate_probs = alpha_gate.probabilities(alpha_state)
        alpha_gate_probs.to_csv(TABLE_DIR / f"{fold.fold_id}_alpha_gate_probabilities.csv")
        weights["Alpha-MoE"] = blend_expert_weights(alpha_experts, alpha_gate_probs, cfg)

        for name, w in weights.items():
            result = run_backtest(name, fold.fold_id, segment["returns"], w, test_idx, cfg)
            all_results.append(result)
            fold_rows.append(
                {
                    "Fold": fold.fold_id,
                    "Strategy": name,
                    "Train": f"{fold.train_start.date()}:{fold.train_end.date()}",
                    "Validation": f"{fold.val_start.date()}:{fold.val_end.date()}",
                    "Test": f"{fold.test_start.date()}:{fold.test_end.date()}",
                    "Observations": len(result.returns),
                }
            )

    returns_by_strategy: dict[str, list[pd.Series]] = {}
    turnover_by_strategy: dict[str, list[pd.Series]] = {}
    for result in all_results:
        returns_by_strategy.setdefault(result.strategy, []).append(result.returns)
        turnover_by_strategy.setdefault(result.strategy, []).append(result.turnover)
    oos_returns = pd.DataFrame({k: pd.concat(v).sort_index() for k, v in returns_by_strategy.items()})
    oos_turnover = {k: pd.concat(v).sort_index() for k, v in turnover_by_strategy.items()}

    index_returns = load_market_index_returns(cfg, allow_download=allow_download)
    benchmark = None
    if index_returns is not None:
        benchmark = index_returns.reindex(oos_returns.index).dropna()
        benchmark.name = "Real NIFTY50 Index"
        oos_returns["Real NIFTY50 Index"] = benchmark
        oos_turnover["Real NIFTY50 Index"] = pd.Series(0.0, index=benchmark.index)
    else:
        benchmark = oos_returns["Cap-Weighted Proxy"] if "Cap-Weighted Proxy" in oos_returns else None

    table = metrics_table(oos_returns.to_dict("series"), oos_turnover, benchmark, cfg.risk_free_rate_annual)
    table.to_csv(TABLE_DIR / "walk_forward_metrics.csv")
    table.to_latex(TABLE_DIR / "walk_forward_metrics.tex", float_format="%.4f")
    oos_returns.to_csv(TABLE_DIR / "walk_forward_net_returns.csv")
    pd.DataFrame(fold_rows).to_csv(TABLE_DIR / "fold_manifest.csv", index=False)
    if regime_rows:
        pd.concat(regime_rows).to_csv(TABLE_DIR / "regime_probabilities_all_folds.csv")
    if alpha_ic_rows:
        pd.DataFrame(alpha_ic_rows).to_csv(TABLE_DIR / "alpha_forecast_ic.csv", index=False)
    if residual_ic_rows:
        pd.DataFrame(residual_ic_rows).to_csv(TABLE_DIR / "residual_alpha_ic.csv", index=False)
    if fold_attribution_reports:
        try:
            agg = aggregate_attribution_across_folds(fold_attribution_reports, output_dir=TABLE_DIR)
            summary_rows = []
            if "residual_vs_raw" in agg:
                summary_rows.append(("residual_vs_raw", agg["residual_vs_raw"].to_dict()))
            if "ic_by_horizon" in agg:
                summary_rows.append(("ic_by_horizon", agg["ic_by_horizon"].to_dict()))
            (TABLE_DIR / "attribution_aggregate_summary.json").write_text(
                json.dumps(dict(summary_rows), indent=2, default=str), encoding="utf-8"
            )
        except Exception:
            pass
    pairwise = _write_pairwise_superiority_tests(oos_returns)
    _write_key_claims(table, pairwise)
    _write_multiple_testing_by_baseline(oos_returns)

    if benchmark is not None:
        stats_rows = []
        for col in oos_returns.columns:
            if col == benchmark.name:
                continue
            aligned = pd.concat([oos_returns[col], benchmark], axis=1).dropna()
            if aligned.empty:
                continue
            diff = aligned.iloc[:, 0] - aligned.iloc[:, 1]
            nw = newey_west_ttest(diff)
            boot = paired_block_bootstrap(aligned.iloc[:, 0], aligned.iloc[:, 1], n_boot=500)
            stats_rows.append({"Strategy": col, **nw, **boot})
        pd.DataFrame(stats_rows).to_csv(TABLE_DIR / "significance_vs_benchmark.csv", index=False)
        rc = white_reality_check(oos_returns.drop(columns=[benchmark.name], errors="ignore"), benchmark, n_boot=500)
        spa = spa_test(oos_returns.drop(columns=[benchmark.name], errors="ignore"), benchmark, n_boot=500)
        (TABLE_DIR / "multiple_testing_report.json").write_text(json.dumps({"white_reality_check": rc, "spa": spa}, indent=2), encoding="utf-8")

    _save_plots(oos_returns, table)
    methodology = {
        "question": "Does cross-sectional residual momentum (market- and sector-beta neutralized) with sparse conviction tilting over HRP improve realistic portfolio performance compared to raw momentum tilting and complex allocation architectures?",
        "phase_6_hypothesis": (
            "Cross-sectional residual alpha fusion combined with sparse confidence-weighted "
            "tilting over robust diversification (HRP) can improve realistic portfolio "
            "performance more effectively than increasingly complex allocation architectures."
        ),
        "timing": "Weights dated t use information through close t and earn returns from t+1.",
        "scaling": "Feature scaler is fit only on each fold's train dates.",
        "regime_model": "Gaussian mixture latent regime model fit only on train dates, then used causally.",
        "alpha_experts": "Adds causal factor momentum, mean-reversion, low-volatility, trend-breakout, graph-smoothed momentum, ML factor-ranker, cross-sectional rank alpha forecasts, HRP alpha tilt, validation-gated HRP alpha tilt, robust residual meta-label alpha tilt, and crisis-defense experts.",
        "validation_gated_alpha": "A tiny pre-registered alpha-tilt grid is selected using validation-fold net returns and validation IC only; if validation evidence is weak, the strategy can choose the zero-tilt HRP fallback before the test fold.",
        "research_v2": "Optional flagship path adds self-supervised dynamic graph alpha forecasting, latent regime conditioning, and a regime-aware HRP tilt allocator when --include-flagship is used.",
        "macro_state": "Lagged India VIX, USDINR, crude, gold, US rates, S&P 500, and NIFTY Bank proxies are used as gate state features when available.",
        "ensemble": "Logistic mixture-of-experts gates trained on validation fold expert net returns only; no test outcomes used.",
        "costs": "All strategies are evaluated by the same backtest engine with transaction cost, slippage, and brokerage.",
        "survivorship_limitation": "Point-in-time NIFTY constituents are not available in this repository; real ^NSEI index is used when data is cached/downloaded.",
        "deep_rl_note": "Deep and RL training hooks are provided; full SB3 retraining should be run explicitly and evaluated by this same engine.",
    }
    (RESULTS_DIR / "methodology_report.json").write_text(json.dumps(methodology, indent=2), encoding="utf-8")
    print(f"Wrote fair OOS results to {RESULTS_DIR}")
    print(table.head(12).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-tickers", type=int, default=None)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--include-deep", action="store_true")
    parser.add_argument("--include-rl", action="store_true")
    parser.add_argument("--include-flagship", action="store_true")
    args = parser.parse_args()
    evaluate(
        ExperimentConfig(),
        args.n_tickers,
        args.allow_download,
        args.max_folds,
        args.include_deep,
        args.include_rl,
        args.include_flagship,
    )


if __name__ == "__main__":
    main()
