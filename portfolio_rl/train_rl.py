"""Optional cost-aware RL training entrypoint.

The fair evaluator does not silently invent RL results. Run this script to train
SB3 baselines and proposed policies per fold, then evaluate them with
evaluate_oos.py --include-rl.
"""
from __future__ import annotations

import argparse
import json

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import ExperimentConfig, MODEL_DIR, ensure_dirs
from data_pipeline import build_panel, default_universe, load_price_data
from feature_engineering import CausalFeatureScaler, build_asset_features, feature_tensor
from walk_forward import make_walk_forward_folds


class CostAwarePortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, returns: np.ndarray, features: np.ndarray, costs, lookback: int = 20, cash_rate_daily: float = 0.0):
        super().__init__()
        self.returns = returns.astype(np.float32)
        self.features = features.astype(np.float32)
        self.costs = costs
        self.lookback = lookback
        self.cash_rate_daily = cash_rate_daily
        self.t = lookback
        self.n_assets = returns.shape[1]
        self.action_space = spaces.Box(0.0, 1.0, shape=(self.n_assets + 1,), dtype=np.float32)
        obs_dim = lookback * self.n_assets * features.shape[2] + self.n_assets + 1
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.prev_w = np.r_[np.ones(self.n_assets) / self.n_assets, 0.0].astype(np.float32)

    def _obs(self) -> np.ndarray:
        feat = self.features[self.t - self.lookback + 1 : self.t + 1].reshape(-1)
        return np.r_[feat, self.prev_w].astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = self.lookback
        self.prev_w = np.r_[np.ones(self.n_assets) / self.n_assets, 0.0].astype(np.float32)
        return self._obs(), {}

    def step(self, action):
        action = np.clip(action, 0.0, None)
        if action.sum() <= 1e-12:
            w = np.r_[np.ones(self.n_assets) / self.n_assets, 0.0]
        else:
            w = action / action.sum()
        turnover = float(np.abs(w - self.prev_w).sum())
        cost = float(self.costs.proportional_rate * turnover + self.costs.fixed_rate)
        next_t = self.t + 1
        risky_ret = self.returns[next_t] if next_t < len(self.returns) else np.zeros(self.n_assets)
        gross = float(np.dot(w[:-1], risky_ret) + w[-1] * self.cash_rate_daily)
        net = gross - cost
        denom = max(1.0 + gross, 1e-12)
        next_vec = np.r_[risky_ret, self.cash_rate_daily]
        self.prev_w = (w * (1.0 + next_vec) / denom).astype(np.float32)
        self.t = next_t
        terminated = self.t >= len(self.returns) - 2
        reward = net - 2.0 * max(-net, 0.0) ** 2
        return self._obs(), reward, terminated, False, {"net_return": net, "gross_return": gross, "cost": cost, "turnover": turnover, "weights": w}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", default="PPO", choices=["PPO", "A2C", "DDPG", "SAC", "TD3", "ALL"])
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--n-tickers", type=int, default=None)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--lookback", type=int, default=20)
    args = parser.parse_args()
    ensure_dirs()

    try:
        from stable_baselines3 import A2C, DDPG, PPO, SAC, TD3
    except ImportError as exc:
        raise RuntimeError("stable-baselines3 is required for RL baseline training") from exc

    algo_map = {"PPO": PPO, "A2C": A2C, "DDPG": DDPG, "SAC": SAC, "TD3": TD3}
    algos = list(algo_map) if args.algo == "ALL" else [args.algo]

    cfg = ExperimentConfig()
    tickers = default_universe(args.n_tickers)
    raw = load_price_data(tickers, cfg, allow_download=args.allow_download)
    tickers = [t for t in tickers if t in raw]
    panel = build_panel({t: raw[t] for t in tickers})
    raw_features = build_asset_features(panel["close"], panel["returns"])
    folds = make_walk_forward_folds(panel["returns"].index, cfg.folds)
    if args.max_folds is not None:
        folds = folds[: args.max_folds]

    trained = []
    for fold in folds:
        train_mask, _, _ = fold.masks(panel["returns"].index)
        train_idx = panel["returns"].index[train_mask.values]
        scaler = CausalFeatureScaler().fit(raw_features, train_idx)
        scaled = scaler.transform(raw_features)
        train_returns = panel["returns"].loc[train_idx]
        train_features = feature_tensor(scaled, tickers, train_idx)
        env = CostAwarePortfolioEnv(
            train_returns.values,
            train_features,
            cfg.costs,
            lookback=args.lookback,
            cash_rate_daily=cfg.cash_rate_annual / 252.0,
        )
        for algo in algos:
            cls = algo_map[algo]
            model = cls("MlpPolicy", env, seed=cfg.seed, verbose=0)
            model.learn(total_timesteps=args.timesteps, progress_bar=False)
            path = MODEL_DIR / f"{fold.fold_id}_{algo.lower()}.zip"
            model.save(path)
            trained.append({"fold": fold.fold_id, "algo": algo, "path": str(path), "timesteps": args.timesteps})
            print(f"Saved {algo} for {fold.fold_id}: {path}")

    manifest = {
        "status": "trained",
        "trained_models": trained,
        "methodology": "SB3 policies trained only on each fold's train dates with train-only feature scaling and cost-aware rewards.",
    }
    path = MODEL_DIR / f"rl_training_manifest_{args.algo.lower()}.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote RL training manifest: {path}")


if __name__ == "__main__":
    main()
