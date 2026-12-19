"""Post hoc diagnostic (not a test): out-of-sample cross-sectional IC of the frozen
ranker in each test fold of the broad universe, for the fundamental-law comparison
with the 49-stock study."""
from __future__ import annotations
import json, multiprocessing as mp, os
import numpy as np, pandas as pd
from broad_universe_test import OUT, load_universe
from config import ExperimentConfig

def job(i):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import torch; torch.set_num_threads(2)
    from alpha_forecast import alpha_ic_summary, train_predict_alpha
    from walk_forward import make_walk_forward_folds
    cfg = ExperimentConfig(); p = load_universe("2026-01-01"); idx = p["returns"].index
    f = make_walk_forward_folds(idx, cfg.folds)[i]
    dates = idx[(idx >= f.train_start) & (idx <= f.test_end)]
    tr, _, te = f.masks(idx)
    alpha, diag = train_predict_alpha(p["close"].loc[dates], p["returns"].loc[dates], p["volume"].loc[dates], idx[tr.values])
    ic = alpha_ic_summary(alpha, p["close"].loc[dates], idx[te.values], horizon=5)
    return f.fold_id, {"train_ic": diag.get("train_spearman_ic"), **ic}

if __name__ == "__main__":
    with mp.get_context("spawn").Pool(6) as pool:
        res = dict(pool.map(job, range(6)))
    df = pd.DataFrame(res).T; df.to_csv(OUT / "oos_ic_by_fold.csv")
    print(df.round(4).to_string())
    m = df["IC Mean"].astype(float); print("pooled mean OOS IC (fold average): %.4f ; IC IR (fold avg): %.3f" % (m.mean(), df["IC IR"].astype(float).mean()))
