"""Statistical tests for strategy comparison.

These implementations are intentionally transparent and conservative. They are
adequate for research diagnostics; final papers should report exact settings.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def newey_west_ttest(diff: pd.Series, lags: int | None = None) -> dict[str, float]:
    x = diff.dropna().astype(float).values
    n = len(x)
    if n < 5:
        return {"mean": float("nan"), "t": float("nan"), "p_approx": float("nan")}
    if lags is None:
        lags = int(4 * (n / 100.0) ** (2.0 / 9.0))
    demeaned = x - x.mean()
    gamma0 = float(np.dot(demeaned, demeaned) / n)
    var = gamma0
    for lag in range(1, lags + 1):
        cov = float(np.dot(demeaned[lag:], demeaned[:-lag]) / n)
        var += 2.0 * (1.0 - lag / (lags + 1.0)) * cov
    se = math.sqrt(max(var, 1e-18) / n)
    t_stat = float(x.mean() / se)
    # Normal approximation keeps the dependency footprint small.
    p = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
    return {"mean": float(x.mean()), "t": t_stat, "p_approx": p, "lags": float(lags)}


def paired_block_bootstrap(
    strategy: pd.Series,
    benchmark: pd.Series,
    n_boot: int = 2000,
    block: int = 20,
    seed: int = 42,
) -> dict[str, float]:
    df = pd.concat([strategy, benchmark], axis=1).dropna()
    if len(df) < block + 5:
        return {"p_value": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    diff = df.iloc[:, 0] - df.iloc[:, 1]
    observed = float(diff.mean())
    rng = np.random.default_rng(seed)
    starts = np.arange(0, len(diff) - block + 1)
    n_blocks = int(np.ceil(len(diff) / block))
    samples = []
    vals = diff.values
    for _ in range(n_boot):
        sample = np.concatenate([vals[s : s + block] for s in rng.choice(starts, n_blocks)])
        samples.append(float(sample[: len(vals)].mean()))
    p = float(np.mean(np.array(samples) <= 0.0)) if observed > 0 else float(np.mean(np.array(samples) >= 0.0))
    return {
        "observed_mean": observed,
        "p_value_one_sided": p,
        "ci_low": float(np.percentile(samples, 2.5)),
        "ci_high": float(np.percentile(samples, 97.5)),
    }


def white_reality_check(
    returns: pd.DataFrame,
    benchmark: pd.Series,
    n_boot: int = 1000,
    block: int = 20,
    seed: int = 42,
) -> dict[str, float]:
    aligned = returns.join(benchmark.rename("__benchmark__"), how="inner").dropna()
    if aligned.shape[0] < block + 5 or aligned.shape[1] < 3:
        return {"best_strategy": "", "best_mean": float("nan"), "p_value": float("nan")}
    bench = aligned.pop("__benchmark__")
    excess = aligned.sub(bench, axis=0)
    means = excess.mean()
    best = str(means.idxmax())
    observed = float(means.max())
    centered = excess - means
    vals = centered.values
    rng = np.random.default_rng(seed)
    starts = np.arange(0, len(centered) - block + 1)
    n_blocks = int(np.ceil(len(centered) / block))
    boot_max = []
    for _ in range(n_boot):
        sample = np.concatenate([vals[s : s + block] for s in rng.choice(starts, n_blocks)], axis=0)
        boot_max.append(float(sample[: len(vals)].mean(axis=0).max()))
    p = float(np.mean(np.array(boot_max) >= observed))
    return {"best_strategy": best, "best_mean": observed, "p_value": p}


def spa_test(
    returns: pd.DataFrame,
    benchmark: pd.Series,
    n_boot: int = 1000,
    block: int = 20,
    seed: int = 42,
) -> dict[str, float]:
    """Simplified Hansen SPA-style studentized bootstrap diagnostic."""
    aligned = returns.join(benchmark.rename("__benchmark__"), how="inner").dropna()
    if aligned.shape[0] < block + 5 or aligned.shape[1] < 3:
        return {"best_strategy": "", "t_stat": float("nan"), "p_value": float("nan")}
    bench = aligned.pop("__benchmark__")
    perf = aligned.sub(bench, axis=0)
    se = perf.std(ddof=1).replace(0, np.nan) / math.sqrt(len(perf))
    t_stats = perf.mean() / se
    best = str(t_stats.idxmax())
    observed = float(t_stats.max())
    centered = perf.sub(perf.mean().clip(upper=0), axis=1).fillna(0.0)
    vals = centered.values
    rng = np.random.default_rng(seed)
    starts = np.arange(0, len(centered) - block + 1)
    n_blocks = int(np.ceil(len(centered) / block))
    boot_t = []
    for _ in range(n_boot):
        sample = np.concatenate([vals[s : s + block] for s in rng.choice(starts, n_blocks)], axis=0)
        sample = sample[: len(vals)]
        sample_se = sample.std(axis=0, ddof=1) / math.sqrt(len(sample))
        boot_t.append(float(np.nanmax(sample.mean(axis=0) / np.maximum(sample_se, 1e-12))))
    return {"best_strategy": best, "t_stat": observed, "p_value": float(np.mean(np.array(boot_t) >= observed))}


def annualized_sharpe(
    returns: pd.Series,
    rf_daily: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    x = returns.dropna().astype(float).values - rf_daily
    if len(x) < 5:
        return float("nan")
    vol = float(np.std(x, ddof=1))
    if vol <= 1e-12:
        return float("nan")
    return float(np.mean(x) / vol * math.sqrt(periods_per_year))


def deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int,
    rf_daily: float = 0.0,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Approximate Bailey-Lopez de Prado deflated Sharpe diagnostic.

    The output is a diagnostic, not a theorem. It adjusts the observed Sharpe
    for non-normality and the number of tried strategies.
    """
    x = returns.dropna().astype(float).values - rf_daily
    n = len(x)
    if n < 30:
        return {
            "sharpe": float("nan"),
            "expected_max_sharpe": float("nan"),
            "deflated_sharpe_z": float("nan"),
            "deflated_sharpe_p": float("nan"),
            "n_trials": float(n_trials),
        }
    sr = annualized_sharpe(pd.Series(x), 0.0, periods_per_year)
    sr_daily = sr / math.sqrt(periods_per_year)
    skew = float(stats.skew(x, bias=False))
    kurt = float(stats.kurtosis(x, fisher=False, bias=False))
    sr_std_daily = math.sqrt(max(1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * sr_daily**2, 1e-12) / max(n - 1, 1))
    trials = max(int(n_trials), 1)
    if trials <= 1:
        expected_max_daily = 0.0
    else:
        gamma = 0.5772156649015329
        expected_max_daily = sr_std_daily * (
            (1.0 - gamma) * stats.norm.ppf(1.0 - 1.0 / trials)
            + gamma * stats.norm.ppf(1.0 - 1.0 / (trials * math.e))
        )
    z = (sr_daily - expected_max_daily) / max(sr_std_daily, 1e-12)
    p = float(1.0 - stats.norm.cdf(z))
    return {
        "sharpe": float(sr),
        "expected_max_sharpe": float(expected_max_daily * math.sqrt(periods_per_year)),
        "deflated_sharpe_z": float(z),
        "deflated_sharpe_p": p,
        "skew": skew,
        "kurtosis": kurt,
        "observations": float(n),
        "n_trials": float(trials),
    }


def probability_of_backtest_overfitting(
    strategy_returns: pd.DataFrame,
    n_splits: int = 8,
    rf_daily: float = 0.0,
) -> dict[str, float]:
    """Combinatorially symmetric cross-validation PBO diagnostic.

    Splits time into n_splits contiguous blocks. For each half-block training
    combination, select the best in-sample Sharpe strategy and measure its
    out-of-sample rank. PBO is the fraction of logit ranks below zero.
    """
    from itertools import combinations

    data = strategy_returns.dropna(axis=0, how="any")
    if data.shape[0] < n_splits * 10 or data.shape[1] < 2 or n_splits % 2 != 0:
        return {"pbo": float("nan"), "combinations": 0.0, "median_logit_rank": float("nan")}
    blocks = np.array_split(np.arange(len(data)), n_splits)
    half = n_splits // 2
    logits = []
    selected = []
    for train_blocks in combinations(range(n_splits), half):
        train_idx = np.concatenate([blocks[i] for i in train_blocks])
        test_blocks = [i for i in range(n_splits) if i not in train_blocks]
        test_idx = np.concatenate([blocks[i] for i in test_blocks])
        train_perf = data.iloc[train_idx].apply(lambda s: annualized_sharpe(s, rf_daily))
        chosen = str(train_perf.idxmax())
        test_perf = data.iloc[test_idx].apply(lambda s: annualized_sharpe(s, rf_daily))
        ranks = test_perf.rank(method="average")
        relative_rank = float(ranks[chosen] / (len(ranks) + 1.0))
        relative_rank = min(max(relative_rank, 1e-6), 1.0 - 1e-6)
        logits.append(math.log(relative_rank / (1.0 - relative_rank)))
        selected.append(chosen)
    arr = np.asarray(logits, dtype=float)
    return {
        "pbo": float(np.mean(arr < 0.0)),
        "combinations": float(len(arr)),
        "median_logit_rank": float(np.median(arr)),
        "mean_logit_rank": float(np.mean(arr)),
        "unique_selected": float(len(set(selected))),
    }
