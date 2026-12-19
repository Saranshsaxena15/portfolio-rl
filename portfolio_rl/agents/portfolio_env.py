"""
portfolio_env.py — RL environment for portfolio optimization.
Uses gymnasium (modern maintained fork of gym).
"""
import numpy as np
try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces


class PortfolioEnv(gym.Env):
    def __init__(self, returns, features, corr_matrices, market_vol,
                 lookback=10, beta=0.5, transaction_cost=0.001):
        super().__init__()
        self.R    = returns.astype(np.float32)        # [T, N]
        self.feat = features.astype(np.float32)       # [T, N, F]
        self.corr = corr_matrices.astype(np.float32)  # [T, N, N]
        self.vol  = market_vol.astype(np.float32)     # [T]
        self.L    = lookback
        self.beta = beta
        self.tc   = transaction_cost
        self.T, self.N = self.R.shape
        self.F    = features.shape[2]
        obs_size  = self.L*self.N*self.F + self.N*self.N + 1 + self.N
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_size,), np.float32)
        self.action_space      = spaces.Box(0, 1, (self.N,), np.float32)
        self._t = self.L
        self._w = np.ones(self.N, np.float32)/self.N

    def _obs(self):
        feat_w  = self.feat[self._t-self.L:self._t].reshape(-1)
        corr_f  = self.corr[self._t].reshape(-1)
        vol_f   = np.array([self.vol[self._t]], np.float32)
        return np.concatenate([feat_w, corr_f, vol_f, self._w])

    def reset(self, **kwargs):
        self._t = self.L
        self._w = np.ones(self.N, np.float32)/self.N
        self._ret_hist = []
        obs = self._obs()
        return (obs, {}) if hasattr(self, '_gymnasium') else obs

    def step(self, action):
        action = np.clip(action, 0, None)
        s = action.sum()
        w_new = action/s if s > 1e-9 else np.ones(self.N)/self.N
        port_ret = float(np.dot(self.R[self._t], w_new))
        tc_cost  = float(np.abs(w_new - self._w).sum() * self.tc)
        self._ret_hist.append(port_ret)
        if len(self._ret_hist) >= 20:
            tail = np.array(self._ret_hist)
            cvar = tail[tail <= np.percentile(tail, 5)].mean()
        else:
            cvar = port_ret
        reward = port_ret - self.beta*abs(min(cvar,0)) - tc_cost
        self._w = w_new
        self._t += 1
        done = self._t >= self.T
        info = {"portfolio_return": port_ret, "weights": w_new.copy(),
                "cvar": cvar, "tc": tc_cost}
        return self._obs() if not done else np.zeros(self.observation_space.shape), \
               reward, done, info
