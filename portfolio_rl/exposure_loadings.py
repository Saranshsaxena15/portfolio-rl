"""How strongly does each arm load on the characteristic?

The substitution control subtracts what a characteristic rule earns.  Whether
that subtraction is too large or too small depends on how the two arms' loadings
on the characteristic compare: if the substitution arm leans on the
characteristic harder than the strategy does, the control over-subtracts and
under-credits the model, and if it leans less hard it over-credits it.  The
loadings are observable, so the direction is checkable.

For each date we regress the active weight on the demeaned within-date rank of
the characteristic,
    b_t = <a_t, c_t> / ||c_t||^2,    a_t = w_t - 1/N,
for the strategy C1 and for the volatility rule, and report the mean loading of
each, their ratio, and the rank correlation of each active weight with the
characteristic.

Writes: results/fair_oos/broad_universe/exposure_loadings.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from alpha_forecast import hrp_alpha_tilt_weights
from broad_universe_test import OUT, load_universe
from config import ExperimentConfig
from walk_forward import make_walk_forward_folds

WINDOW = 63


def loadings(W: pd.DataFrame, Cbar: pd.DataFrame) -> pd.DataFrame:
    """Per-date loading of the active weight on the characteristic, and rank corr."""
    rows = []
    for d in W.index:
        if d not in Cbar.index:
            continue
        c = Cbar.loc[d]
        w = W.loc[d]
        ok = c.notna() & w.notna()
        if ok.sum() < 30:
            continue
        cc = c[ok] - c[ok].mean()
        a = w[ok] - 1.0 / ok.sum()
        denom = float((cc ** 2).sum())
        if denom <= 0:
            continue
        rows.append({"date": d,
                     "loading": float((a * cc).sum() / denom),
                     "spearman": float(a.corr(cc, method="spearman"))})
    return pd.DataFrame(rows).set_index("date")


def main() -> None:
    cfg = ExperimentConfig()
    p = load_universe("2026-01-01")
    R = p["returns"]
    idx = R.index
    vol = R.rolling(WINDOW, min_periods=30).std()
    char = vol.rank(axis=1, pct=True).sub(0.5)          # the observable characteristic

    # the volatility rule's weight path, reproduced fold by fold as in the paper
    parts = []
    for f in make_walk_forward_folds(idx, cfg.folds):
        dates = idx[(idx >= f.train_start) & (idx <= f.test_end)]
        _, _, te = f.masks(idx)
        sr = R.loc[dates]
        ew = pd.DataFrame(1.0 / sr.shape[1], index=sr.index, columns=sr.columns)
        s = char.loc[dates].fillna(0.0).ewm(alpha=0.25, adjust=False).mean()
        w = hrp_alpha_tilt_weights(ew, s, sr, cfg)
        parts.append(w.loc[w.index.intersection(idx[te.values])])
    W_rule = pd.concat(parts).sort_index()

    W_c1 = pd.read_csv(OUT / "c1_weights.csv", index_col=0, parse_dates=True)
    W_c1 = W_c1.reindex(columns=R.columns)

    L_c1 = loadings(W_c1, char)
    L_rule = loadings(W_rule.reindex(columns=R.columns), char)
    common = L_c1.index.intersection(L_rule.index)

    b_m = float(L_c1.loc[common, "loading"].mean())
    b_c = float(L_rule.loc[common, "loading"].mean())
    ratio = b_c / b_m if b_m != 0 else float("nan")
    res = {
        "n_days": int(len(common)),
        "loading_C1": b_m,
        "loading_rule": b_c,
        "loading_ratio_rule_over_C1": ratio,
        "spearman_C1": float(L_c1.loc[common, "spearman"].mean()),
        "spearman_rule": float(L_rule.loc[common, "spearman"].mean()),
        "rho_squared_for_neutrality": 1.0 / ratio if ratio not in (0.0, float("nan")) else float("nan"),
    }
    (OUT / "exposure_loadings.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print("\nThe substitution control is conservative (understates the characteristic "
          f"channel) when the proxy quality satisfies rho^2 <= {res['rho_squared_for_neutrality']:.3f}.")


if __name__ == "__main__":
    main()
