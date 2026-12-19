"""Does the score predict returns beyond the five characteristics?

Referee point: the paper rests "no forecasting skill" on a five-day information
coefficient of -0.010, while the raw IC rises to +0.088 at six months, and calls the
pattern a slow-moving attribute without testing it. The direct test is a
Fama-MacBeth regression of forward returns on the score and the five
characteristics: the score's average slope is its contribution at that horizon
holding the characteristics fixed, and the partial IC is the same regression run on
within-date ranks.

For each horizon h and date t we run the cross-sectional regression

    r_{t->t+h,i} = a_t + b_t s_{t,i} + c_t' x_{t,i} + e_{t,i}

on within-date ranks of the score s and of the five characteristics x, then average
b_t over dates with a Newey-West standard error at lag h to handle the overlap.

Writes: results/fair_oos/broad_universe/partial_ic.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from broad_universe_test import OUT, load_universe

HORIZONS = (5, 10, 21, 63, 126)


def nw_mean(x: np.ndarray, lag: int) -> tuple[float, float]:
    """Mean and Newey-West standard error of a series of cross-sectional slopes."""
    x = x[np.isfinite(x)]
    n = len(x)
    m = float(x.mean())
    e = x - m
    s = float(e @ e) / n
    for l in range(1, min(lag, n - 1) + 1):
        s += 2.0 * (1 - l / (lag + 1.0)) * float(e[l:] @ e[:-l]) / n
    return m, float(np.sqrt(max(s, 1e-24) / n))


def ranks(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=1, pct=True).sub(0.5)


def main() -> None:
    panel = load_universe("2026-01-01")
    R, C, V = panel["returns"], panel["close"], panel["volume"]
    scores = pd.read_csv(OUT / "oos_scores.csv", index_col=0, parse_dates=True)
    scores = scores.reindex(columns=R.columns)

    mkt = R.mean(axis=1)
    chars = {
        "volatility_63d": R.rolling(63, min_periods=30).std(),
        "momentum_12_1": C.shift(21) / C.shift(252) - 1.0,
        "reversal_1m": C / C.shift(21) - 1.0,
        "log_traded_value": np.log((C * V).rolling(63, min_periods=30).median().replace(0, np.nan)),
        "beta_252d": R.rolling(252, min_periods=120).cov(mkt).div(
            mkt.rolling(252, min_periods=120).var(), axis=0),
    }
    S = ranks(scores)
    X = {k: ranks(v) for k, v in chars.items()}
    names = list(X)

    out: dict = {"n_dates": int(len(S)), "horizons": {}}
    for h in HORIZONS:
        fwd = C.shift(-h) / C - 1.0
        fwd = fwd.sub(fwd.mean(axis=1), axis=0)
        Y = ranks(fwd)

        raw, partial, cross = [], [], []
        for d in S.index:
            if d not in Y.index:
                continue
            y, s = Y.loc[d], S.loc[d]
            xs = [X[k].loc[d] for k in names]
            ok = y.notna() & s.notna()
            for x in xs:
                ok &= x.notna()
            if ok.sum() < 40:
                continue
            yv, sv = y[ok].to_numpy(), s[ok].to_numpy()
            Xv = np.column_stack([np.ones(ok.sum()), sv] + [x[ok].to_numpy() for x in xs])
            raw.append(float(np.corrcoef(sv, yv)[0, 1]))
            b = np.linalg.lstsq(Xv, yv, rcond=None)[0]
            partial.append(float(b[1]))
            cross.append([float(v) for v in b[2:]])

        raw = np.array(raw)
        partial = np.array(partial)
        cross = np.array(cross)
        m_raw, se_raw = nw_mean(raw, h)
        m_par, se_par = nw_mean(partial, h)
        out["horizons"][h] = {
            "n": int(len(partial)),
            "raw_ic": m_raw, "raw_t": m_raw / se_raw,
            "partial_slope": m_par, "partial_t": m_par / se_par,
            "share_of_raw_surviving": m_par / m_raw if m_raw != 0 else float("nan"),
            "characteristic_slopes": {
                k: {"slope": float(cross[:, j].mean()),
                    "t": float(nw_mean(cross[:, j], h)[0] / nw_mean(cross[:, j], h)[1])}
                for j, k in enumerate(names)},
        }
        print(f"  h={h:>3}d  n={len(partial):4d}  raw IC {m_raw:+.4f} (t {m_raw/se_raw:+.2f})   "
              f"partial {m_par:+.4f} (t {m_par/se_par:+.2f})", flush=True)

    (OUT / "partial_ic.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwritten {OUT / 'partial_ic.json'}")


if __name__ == "__main__":
    main()
