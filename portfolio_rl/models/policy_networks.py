"""policy_networks.py — Three policy architectures for comparison."""
import torch, torch.nn as nn
import numpy as np
from torch.distributions import Dirichlet


def _to_simplex(x: torch.Tensor) -> torch.Tensor:
    """
    Project weights onto the simplex so they are valid for Dirichlet.log_prob.
    Steps:
      1. Clamp to (eps, 1) to remove zeros/negatives
      2. Renormalise so they sum to exactly 1.0
    Without renormalisation, clamping alone breaks the simplex constraint
    and causes: ValueError: Expected value to be within support (Simplex())
    """
    eps = 1e-6
    x   = x.clamp(min=eps)
    return x / x.sum(dim=-1, keepdim=True).clamp(min=eps)


class SimplePolicy(nn.Module):
    """Baseline B: plain MLP, no attention."""
    def __init__(self, obs_dim, n_stocks, hidden=256):
        super().__init__()
        self.N  = n_stocks
        self.pi = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden),  nn.Tanh(),
            nn.Linear(hidden, n_stocks), nn.Softplus())
        self.vf = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, 1))

    def get_deterministic_action(self, obs):
        """Returns Dirichlet mean = alpha/sum(alpha). Fully reproducible."""
        alpha = self.pi(obs).clamp(min=0.1)
        return alpha / alpha.sum(dim=-1, keepdim=True)

    def get_action_and_value(self, obs, action=None):
        alpha   = self.pi(obs).clamp(min=0.1)
        dist    = Dirichlet(alpha)
        act     = dist.sample() if action is None else action
        log_p   = dist.log_prob(_to_simplex(act))
        entropy = dist.entropy()
        value   = self.vf(obs).squeeze(-1)
        return act, log_p, entropy, value


class StandardAttnPolicy(nn.Module):
    """Baseline C: vanilla Transformer attention."""
    def __init__(self, n_stocks, feat_dim, d_model=64, n_heads=4,
                 lookback=10, extra_dim=0):
        super().__init__()
        from attention.spatio_temporal import StandardAttention
        self.N       = n_stocks
        self.L       = lookback
        self.feat_dim= feat_dim
        self.d_model = d_model
        self.attn    = StandardAttention(n_stocks, feat_dim, d_model, n_heads)
        pi_in = n_stocks*d_model + extra_dim
        self.pi = nn.Sequential(
            nn.Linear(pi_in, 256), nn.Tanh(),
            nn.Linear(256, n_stocks), nn.Softplus())
        self.vf = nn.Sequential(
            nn.Linear(pi_in, 256), nn.Tanh(),
            nn.Linear(256, 1))

    def _split_obs(self, obs):
        N, L, F = self.N, self.L, self.feat_dim
        feat = obs[:, :L*N*F].reshape(-1, L, N, F)
        rest = obs[:, L*N*F:]
        return feat, rest

    def get_deterministic_action(self, obs):
        """Returns Dirichlet mean = alpha/sum(alpha). Fully reproducible."""
        feat, rest = self._split_obs(obs)
        ctx, _     = self.attn(feat)
        x          = torch.cat([ctx.reshape(obs.shape[0], -1), rest], dim=-1)
        alpha      = self.pi(x).clamp(min=0.1)
        return alpha / alpha.sum(dim=-1, keepdim=True)

    def get_action_and_value(self, obs, action=None):
        feat, rest = self._split_obs(obs)
        ctx, _ = self.attn(feat)
        x      = torch.cat([ctx.reshape(obs.shape[0], -1), rest], dim=-1)
        alpha  = self.pi(x).clamp(min=0.1)
        dist   = Dirichlet(alpha)
        act    = dist.sample() if action is None else action
        log_p  = dist.log_prob(_to_simplex(act))
        value  = self.vf(x).squeeze(-1)
        return act, log_p, dist.entropy(), value


class SpatioTemporalPolicy(nn.Module):
    """Novel model: ST-Attention with correlation + volatility biases."""
    def __init__(self, n_stocks, feat_dim, d_model=64, n_heads=4,
                 lookback=10, lambda1=0.3, lambda2=0.2, lambda3=0.05):
        super().__init__()
        from attention.spatio_temporal import SpatioTemporalAttention
        self.N       = n_stocks
        self.L       = lookback
        self.feat_dim= feat_dim
        self.attention = SpatioTemporalAttention(
            n_stocks, feat_dim, d_model, n_heads, lookback,
            lambda1, lambda2, lambda3)
        pi_in = n_stocks*d_model + n_stocks  # context + current weights
        self.pi = nn.Sequential(
            nn.Linear(pi_in, 256), nn.Tanh(),
            nn.Linear(256, 256),   nn.Tanh(),
            nn.Linear(256, n_stocks), nn.Softplus())
        self.vf = nn.Sequential(
            nn.Linear(pi_in, 256), nn.Tanh(),
            nn.Linear(256, 1))

    def _split_obs(self, obs):
        N, L, F = self.N, self.L, self.feat_dim
        B       = obs.shape[0]
        feat    = obs[:, :L*N*F].reshape(B, L, N, F)
        corr    = obs[:, L*N*F:L*N*F+N*N].reshape(B, N, N)
        vol     = obs[:, L*N*F+N*N:L*N*F+N*N+1].squeeze(-1)
        w       = obs[:, -N:]
        return feat, corr, vol, w

    def get_deterministic_action(self, obs):
        """Returns Dirichlet mean = alpha/sum(alpha). Fully reproducible."""
        feat, corr, vol, w = self._split_obs(obs)
        ctx, attn_w        = self.attention(feat, corr, vol)
        x                  = torch.cat([ctx.reshape(obs.shape[0], -1), w], dim=-1)
        alpha              = self.pi(x).clamp(min=0.1)
        return alpha / alpha.sum(dim=-1, keepdim=True), attn_w

    def get_action_and_value(self, obs, action=None):
        feat, corr, vol, w = self._split_obs(obs)
        ctx, attn_w = self.attention(feat, corr, vol)
        x     = torch.cat([ctx.reshape(obs.shape[0], -1), w], dim=-1)
        alpha = self.pi(x).clamp(min=0.1)
        dist  = Dirichlet(alpha)
        act   = dist.sample() if action is None else action
        log_p = dist.log_prob(_to_simplex(act))
        value = self.vf(x).squeeze(-1)
        return act, log_p, dist.entropy(), value, attn_w