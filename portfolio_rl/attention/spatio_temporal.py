"""
spatio_temporal.py — Novel ST-Attention for Portfolio RL.

Formula:
  e_{i,j,t,tau} = (Q x_{i,t})^T (K x_{j,tau}) / sqrt(d)
                  + lambda1 * rho_{i,j,t}   (correlation bias)
                  + lambda2 * sigma_t        (volatility bias)
                  - lambda3 * (t - tau)      (temporal decay)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class SpatioTemporalAttention(nn.Module):
    def __init__(self, n_stocks, feat_dim, d_model=64, n_heads=4,
                 lookback=10, lambda1=0.3, lambda2=0.2, lambda3=0.05):
        super().__init__()
        self.N       = n_stocks
        self.d_model = d_model
        self.n_heads = n_heads
        self.lookback= lookback
        self.d_head  = d_model // n_heads
        self.lambda1 = nn.Parameter(torch.tensor(lambda1))
        self.lambda2 = nn.Parameter(torch.tensor(lambda2))
        self.lambda3 = nn.Parameter(torch.tensor(lambda3))
        self.W_Q     = nn.Linear(feat_dim, d_model, bias=False)
        self.W_K     = nn.Linear(feat_dim, d_model, bias=False)
        self.W_V     = nn.Linear(feat_dim, d_model, bias=False)
        self.W_O     = nn.Linear(d_model, d_model)
        self.norm    = nn.LayerNorm(d_model)

    def forward(self, x, corr_matrix, market_vol):
        # x: [B, T, N, feat_dim]  NOTE: renamed from F to feat_dim to avoid
        # shadowing torch.nn.functional as F (critical bug fix)
        B, T, N, feat_dim = x.shape
        assert N == self.N

        x_flat = x.reshape(B*T*N, feat_dim)
        Q = self.W_Q(x_flat).reshape(B, T, N, self.d_model)
        K = self.W_K(x_flat).reshape(B, T, N, self.d_model)
        V = self.W_V(x_flat).reshape(B, T, N, self.d_model)

        Q_t    = Q[:, -1, :, :]              # [B, N, d]
        K_flat = K.reshape(B, T*N, self.d_model)
        V_flat = V.reshape(B, T*N, self.d_model)

        scale  = self.d_head ** 0.5
        scores = torch.bmm(Q_t, K_flat.transpose(1,2)) / scale  # [B,N,T*N]

        # Correlation bias
        corr_bias = corr_matrix.unsqueeze(2).expand(B, N, T, N).reshape(B, N, T*N)

        # Temporal decay
        time_gaps = torch.arange(T-1, -1, -1, dtype=torch.float32, device=x.device)
        tg = time_gaps.unsqueeze(0).unsqueeze(0).expand(B, N, T)
        tg = tg.unsqueeze(-1).expand(B, N, T, N).reshape(B, N, T*N)

        # Volatility bias
        vol_bias = market_vol.reshape(B,1,1).expand(B, N, T*N)

        scores = (scores
                  + self.lambda1 * corr_bias
                  + self.lambda2 * vol_bias
                  - self.lambda3 * tg)

        attn_weights = F.softmax(scores, dim=-1)    # F is torch.nn.functional here
        context      = torch.bmm(attn_weights, V_flat)
        context      = self.W_O(context)
        context      = self.norm(context)
        return context, attn_weights


class StandardAttention(nn.Module):
    def __init__(self, n_stocks, feat_dim, d_model=64, n_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.proj = nn.Linear(feat_dim, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, **kwargs):
        if x.dim() == 4:
            x = x[:, -1, :, :]      # use last timestep [B, N, feat_dim]
        x_proj = self.proj(x)
        out, w  = self.attn(x_proj, x_proj, x_proj)
        return self.norm(out + x_proj), w
