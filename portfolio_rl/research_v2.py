"""Research-v2 flagship model: dynamic graph alpha + regime-aware HRP tilt.

This module is intentionally conservative. It adds a modern research direction
without weakening the existing evaluation protocol:

- all feature scaling is fit on train dates only;
- the latent regime model is fit on train dates only;
- the neural model is selected by validation loss only;
- weights dated t use information through t and earn returns from t+1;
- the final allocator is a low-turnover HRP tilt, not an unconstrained neural
  portfolio.

The implementation is a compact research prototype, not a final top-tier model.
It is meant to make the architecture testable under the same fair backtester.
"""
from __future__ import annotations

import copy
import json
import math
from collections import OrderedDict
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from advanced_experts import _rebalance_dates, _rolling_corr_mean
from alpha_forecast import build_alpha_feature_cube
from config import ExperimentConfig, SECTOR_MAP, TABLE_DIR


@dataclass(frozen=True)
class GraphAlphaConfig:
    """Hyperparameters fixed before OOS testing."""

    lookback: int = 20
    horizon: int = 5
    hidden: int = 48
    heads: int = 4
    regimes: int = 5
    pretrain_epochs: int = 5
    alpha_epochs: int = 18
    batch_size: int = 16
    lr: float = 8e-4
    rank_temperature: float = 0.04
    dropout: float = 0.10
    edge_window: int = 63
    seed: int = 42
    tilt_strength: float = 0.55
    stress_tilt_cut: float = 0.45
    smoothing: float = 0.22
    no_trade_band: float = 0.10
    max_weight: float = 0.16
    sector_cap: float = 0.38
    use_dynamic_graph: bool = True
    use_latent_regime: bool = True
    use_self_supervision: bool = True
    use_regime_conditioning: bool = True
    use_stress_overlay: bool = True


def research_v2_ablation_configs(seed: int = 42) -> OrderedDict[str, GraphAlphaConfig]:
    """Pre-registered ablation set for publication experiments."""
    base = GraphAlphaConfig(seed=seed)
    return OrderedDict(
        [
            ("full_dynamic_graph_regime_ssl", base),
            ("no_dynamic_graph_edges", GraphAlphaConfig(seed=seed, use_dynamic_graph=False)),
            ("no_latent_regime_conditioning", GraphAlphaConfig(seed=seed, use_latent_regime=False, use_regime_conditioning=False, use_stress_overlay=False)),
            ("no_self_supervised_pretraining", GraphAlphaConfig(seed=seed, use_self_supervision=False, pretrain_epochs=0)),
            ("no_regime_stress_overlay", GraphAlphaConfig(seed=seed, use_stress_overlay=False)),
            ("lower_turnover_more_conservative", GraphAlphaConfig(seed=seed, tilt_strength=0.40, smoothing=0.15, no_trade_band=0.14)),
            ("higher_alpha_tilt", GraphAlphaConfig(seed=seed, tilt_strength=0.70)),
        ]
    )


def _cs_rank(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rank(axis=1, pct=True).sub(0.5).fillna(0.0)


def market_state_features(returns: pd.DataFrame) -> pd.DataFrame:
    """Causal market-level states for latent regime discovery."""
    mkt = returns.mean(axis=1)
    wealth = (1.0 + mkt).cumprod()
    state = pd.DataFrame(index=returns.index)
    state["market_return_5"] = wealth.pct_change(5)
    state["market_return_21"] = wealth.pct_change(21)
    state["market_return_63"] = wealth.pct_change(63)
    state["vol_20"] = mkt.rolling(20, min_periods=10).std()
    state["vol_63"] = mkt.rolling(63, min_periods=20).std()
    state["downside_vol_63"] = mkt.clip(upper=0.0).rolling(63, min_periods=20).std()
    state["breadth"] = (returns > 0.0).mean(axis=1)
    state["avg_abs_corr_63"] = _rolling_corr_mean(returns, window=63)
    state["drawdown_126"] = wealth / wealth.rolling(126, min_periods=30).max() - 1.0
    return state.replace([np.inf, -np.inf], np.nan).fillna(0.0)


class CausalLatentRegimeModel:
    """Gaussian latent states fit only on training dates."""

    def __init__(self, n_regimes: int, seed: int) -> None:
        self.n_regimes = n_regimes
        self.seed = seed
        self.scaler = StandardScaler()
        self.model = GaussianMixture(n_components=n_regimes, covariance_type="full", random_state=seed, reg_covar=1e-5)
        self.columns: list[str] = []
        self.risk_scores: np.ndarray | None = None

    def fit(self, state: pd.DataFrame, train_index: pd.Index) -> "CausalLatentRegimeModel":
        self.columns = list(state.columns)
        idx = pd.DatetimeIndex(train_index).intersection(state.index)
        x = state.loc[idx, self.columns].values.astype(float)
        x_scaled = self.scaler.fit_transform(x)
        self.model.fit(x_scaled)
        probs = self.model.predict_proba(x_scaled)
        stress_raw = (
            state.loc[idx, "vol_20"].rank(pct=True).fillna(0.5)
            + state.loc[idx, "avg_abs_corr_63"].rank(pct=True).fillna(0.5)
            - state.loc[idx, "market_return_21"].rank(pct=True).fillna(0.5)
            - state.loc[idx, "drawdown_126"].rank(pct=True).fillna(0.5)
        )
        scores = []
        for k in range(self.n_regimes):
            w = probs[:, k]
            scores.append(float(np.dot(w, stress_raw.values) / max(w.sum(), 1e-12)))
        arr = np.asarray(scores, dtype=float)
        arr = (arr - arr.min()) / max(arr.max() - arr.min(), 1e-12)
        self.risk_scores = arr
        return self

    def predict_proba(self, state: pd.DataFrame) -> pd.DataFrame:
        x = state.reindex(columns=self.columns).fillna(0.0).values.astype(float)
        probs = self.model.predict_proba(self.scaler.transform(x))
        cols = [f"latent_regime_{i}" for i in range(self.n_regimes)]
        return pd.DataFrame(probs, index=state.index, columns=cols)

    def stress_probability(self, probs: pd.DataFrame) -> pd.Series:
        if self.risk_scores is None:
            return pd.Series(0.0, index=probs.index)
        vals = probs.values @ self.risk_scores
        return pd.Series(vals, index=probs.index, name="latent_stress")


def _sector_matrix(tickers: list[str]) -> np.ndarray:
    sectors = [SECTOR_MAP.get(t, "Other") for t in tickers]
    mat = np.zeros((len(tickers), len(tickers)), dtype=np.float32)
    for i, s_i in enumerate(sectors):
        for j, s_j in enumerate(sectors):
            mat[i, j] = 1.0 if i != j and s_i == s_j else 0.0
    return mat


def dynamic_edge_tensor(returns: pd.DataFrame, tickers: list[str], window: int = 63) -> np.ndarray:
    """Causal dynamic edge features: corr, abs-corr, sector, lead-lag."""
    arr = returns.reindex(columns=tickers).fillna(0.0).values.astype(np.float32)
    t_count, n_assets = arr.shape
    sector = _sector_matrix(tickers)
    edges = np.zeros((t_count, n_assets, n_assets, 4), dtype=np.float32)
    edges[:, :, :, 2] = sector[None, :, :]
    for t in range(t_count):
        start = max(0, t - window + 1)
        hist = arr[start : t + 1]
        if hist.shape[0] < 10:
            continue
        corr = np.nan_to_num(np.corrcoef(hist.T), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        np.fill_diagonal(corr, 0.0)
        edges[t, :, :, 0] = corr
        edges[t, :, :, 1] = np.abs(corr)
        if hist.shape[0] >= 15:
            left = hist[:-1]
            right = hist[1:]
            lead_lag = np.zeros((n_assets, n_assets), dtype=np.float32)
            for i in range(n_assets):
                x = left[:, i]
                x_std = float(x.std())
                if x_std <= 1e-12:
                    continue
                for j in range(n_assets):
                    y = right[:, j]
                    y_std = float(y.std())
                    if i == j or y_std <= 1e-12:
                        continue
                    lead_lag[i, j] = float(np.corrcoef(x, y)[0, 1])
            lead_lag = np.nan_to_num(lead_lag, nan=0.0, posinf=0.0, neginf=0.0)
            edges[t, :, :, 3] = lead_lag
    return edges


def _fit_scale_cube(cube: np.ndarray, index: pd.Index, train_index: pd.Index) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_dates = set(pd.DatetimeIndex(train_index))
    rows = [i for i, date in enumerate(index) if date in train_dates]
    x = cube[rows].reshape(-1, cube.shape[-1])
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    scaled = (cube - mean) / std
    return np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), mean, std


def _sample_indices(index: pd.Index, fit_index: pd.Index, lookback: int, horizon: int) -> list[int]:
    fit_dates = set(pd.DatetimeIndex(fit_index))
    out = []
    for i in range(lookback - 1, len(index) - horizon):
        if index[i] in fit_dates and index[i + horizon] in fit_dates:
            out.append(i)
    return out


class GraphAlphaDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        x: np.ndarray,
        edges: np.ndarray,
        regimes: np.ndarray,
        target_rank: np.ndarray,
        future_returns: np.ndarray,
        sample_idx: list[int],
        lookback: int,
    ) -> None:
        self.x = x
        self.edges = edges
        self.regimes = regimes
        self.target_rank = target_rank
        self.future_returns = future_returns
        self.sample_idx = sample_idx
        self.lookback = lookback

    def __len__(self) -> int:
        return len(self.sample_idx)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        i = self.sample_idx[item]
        sl = slice(i - self.lookback + 1, i + 1)
        return (
            torch.tensor(self.x[sl], dtype=torch.float32),
            torch.tensor(self.edges[sl], dtype=torch.float32),
            torch.tensor(self.regimes[sl], dtype=torch.float32),
            torch.tensor(self.target_rank[i], dtype=torch.float32),
            torch.tensor(self.future_returns[i], dtype=torch.float32),
        )


class RegimeConditionedGraphAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, edge_dim: int, regime_dim: int, dropout: float) -> None:
        super().__init__()
        if hidden % heads != 0:
            raise ValueError("hidden must be divisible by heads")
        self.hidden = hidden
        self.heads = heads
        self.head_dim = hidden // heads
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, hidden)
        self.edge_bias = nn.Linear(edge_dim, heads, bias=False)
        self.regime_edge_gate = nn.Linear(regime_dim, heads * edge_dim)
        self.out = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge: torch.Tensor, regime: torch.Tensor) -> torch.Tensor:
        # h: [B,L,N,H], edge: [B,L,N,N,E], regime: [B,L,R]
        bsz, steps, n_assets, _ = h.shape
        q = self.q(h).view(bsz, steps, n_assets, self.heads, self.head_dim).permute(0, 1, 3, 2, 4)
        k = self.k(h).view(bsz, steps, n_assets, self.heads, self.head_dim).permute(0, 1, 3, 2, 4)
        v = self.v(h).view(bsz, steps, n_assets, self.heads, self.head_dim).permute(0, 1, 3, 2, 4)
        score = torch.einsum("blhnd,blhmd->blhnm", q, k) / math.sqrt(self.head_dim)
        direct_bias = self.edge_bias(edge).permute(0, 1, 4, 2, 3)
        gate = self.regime_edge_gate(regime).view(bsz, steps, self.heads, edge.shape[-1])
        regime_bias = torch.einsum("blnme,blhe->blhnm", edge, gate)
        eye = torch.eye(n_assets, device=h.device).view(1, 1, 1, n_assets, n_assets)
        score = score + direct_bias + 0.25 * regime_bias - 1e4 * eye
        attn = torch.softmax(score, dim=-1)
        mixed = torch.einsum("blhnm,blhmd->blhnd", self.drop(attn), v)
        mixed = mixed.permute(0, 1, 3, 2, 4).contiguous().view(bsz, steps, n_assets, self.hidden)
        return self.norm(h + self.drop(self.out(mixed)))


class DynamicGraphAlphaModel(nn.Module):
    def __init__(self, n_features: int, n_regimes: int, cfg: GraphAlphaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.input = nn.Linear(n_features, cfg.hidden)
        self.graph = RegimeConditionedGraphAttention(cfg.hidden, cfg.heads, edge_dim=4, regime_dim=n_regimes, dropout=cfg.dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden,
            nhead=cfg.heads,
            dim_feedforward=cfg.hidden * 3,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.temporal = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.regime_proj = nn.Linear(n_regimes, cfg.hidden)
        self.alpha_head = nn.Sequential(
            nn.LayerNorm(cfg.hidden),
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, 1),
        )
        self.recon_head = nn.Sequential(
            nn.LayerNorm(cfg.hidden),
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.GELU(),
            nn.Linear(cfg.hidden, n_features),
        )

    def encode(self, x: torch.Tensor, edge: torch.Tensor, regime: torch.Tensor) -> torch.Tensor:
        bsz, steps, n_assets, _ = x.shape
        h = self.input(x)
        h = self.graph(h, edge, regime)
        h = h.permute(0, 2, 1, 3).contiguous().view(bsz * n_assets, steps, self.cfg.hidden)
        h = self.temporal(h)[:, -1]
        h = h.view(bsz, n_assets, self.cfg.hidden)
        h = h + self.regime_proj(regime[:, -1]).unsqueeze(1)
        return h

    def forward(self, x: torch.Tensor, edge: torch.Tensor, regime: torch.Tensor) -> torch.Tensor:
        h = self.encode(x, edge, regime)
        return self.alpha_head(h).squeeze(-1)

    def reconstruct_last(self, x: torch.Tensor, edge: torch.Tensor, regime: torch.Tensor) -> torch.Tensor:
        h = self.encode(x, edge, regime)
        return self.recon_head(h)


def _train_model(
    x: np.ndarray,
    edges: np.ndarray,
    regimes: pd.DataFrame,
    target_rank: pd.DataFrame,
    future_returns: pd.DataFrame,
    index: pd.Index,
    train_index: pd.Index,
    val_index: pd.Index,
    cfg: GraphAlphaConfig,
) -> tuple[DynamicGraphAlphaModel | None, dict[str, float]]:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_idx = _sample_indices(index, train_index, cfg.lookback, cfg.horizon)
    val_idx = _sample_indices(index, val_index, cfg.lookback, cfg.horizon)
    diag: dict[str, float] = {
        "train_samples": float(len(train_idx)),
        "validation_samples": float(len(val_idx)),
        "device_cuda": float(device.type == "cuda"),
    }
    if len(train_idx) < 100 or len(val_idx) < 20:
        diag["fallback"] = 1.0
        return None, diag

    y_rank = target_rank.reindex(index).fillna(0.0).values.astype(np.float32)
    y_future = future_returns.reindex(index).fillna(0.0).values.astype(np.float32)
    r_arr = regimes.reindex(index).fillna(0.0).values.astype(np.float32)
    train_ds = GraphAlphaDataset(x, edges, r_arr, y_rank, y_future, train_idx, cfg.lookback)
    val_ds = GraphAlphaDataset(x, edges, r_arr, y_rank, y_future, val_idx, cfg.lookback)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False)

    model = DynamicGraphAlphaModel(x.shape[-1], r_arr.shape[-1], cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-3)

    pretrain_epochs = cfg.pretrain_epochs if cfg.use_self_supervision else 0
    for _ in range(pretrain_epochs):
        model.train()
        for xb, eb, rb, _, _ in train_loader:
            xb, eb, rb = xb.to(device), eb.to(device), rb.to(device)
            target = xb[:, -1].detach()
            mask = (torch.rand_like(target[..., :1]) < 0.20).float()
            x_masked = xb.clone()
            x_masked[:, -1] = xb[:, -1] * (1.0 - mask)
            recon = model.reconstruct_last(x_masked, eb, rb)
            loss = (((recon - target) ** 2) * mask).sum() / mask.sum().clamp_min(1.0)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    for epoch in range(cfg.alpha_epochs):
        model.train()
        train_losses = []
        for xb, eb, rb, yb, yf in train_loader:
            xb, eb, rb, yb, yf = xb.to(device), eb.to(device), rb.to(device), yb.to(device), yf.to(device)
            pred = model(xb, eb, rb)
            target = torch.softmax(yb / cfg.rank_temperature, dim=1)
            rank_loss = -(target * torch.log_softmax(pred, dim=1)).sum(dim=1).mean()
            alloc = torch.softmax(pred / 0.12, dim=1)
            port_ret = (alloc * yf).sum(dim=1).mean()
            concentration = (alloc**2).sum(dim=1).mean()
            loss = rank_loss - 0.10 * port_ret + 0.02 * concentration
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        val_losses = []
        val_ic = []
        with torch.no_grad():
            for xb, eb, rb, yb, _ in val_loader:
                xb, eb, rb, yb = xb.to(device), eb.to(device), rb.to(device), yb.to(device)
                pred = model(xb, eb, rb)
                target = torch.softmax(yb / cfg.rank_temperature, dim=1)
                val_loss = -(target * torch.log_softmax(pred, dim=1)).sum(dim=1).mean()
                val_losses.append(float(val_loss.detach().cpu()))
                for p_row, y_row in zip(pred.detach().cpu().numpy(), yb.detach().cpu().numpy()):
                    val_ic.append(float(pd.Series(p_row).corr(pd.Series(y_row), method="spearman")))
        mean_val = float(np.nanmean(val_losses))
        if mean_val < best_val:
            best_val = mean_val
            best_state = copy.deepcopy(model.state_dict())
        diag[f"epoch_{epoch + 1}_train_loss"] = float(np.nanmean(train_losses))
        diag[f"epoch_{epoch + 1}_val_loss"] = mean_val
    model.load_state_dict(best_state)
    diag["best_validation_loss"] = best_val
    diag["validation_spearman_ic"] = float(np.nanmean(val_ic)) if val_ic else float("nan")
    diag["fallback"] = 0.0
    return model, diag


def _predict_alpha(
    model: DynamicGraphAlphaModel,
    x: np.ndarray,
    edges: np.ndarray,
    regimes: pd.DataFrame,
    index: pd.Index,
    tickers: list[str],
    cfg: GraphAlphaConfig,
) -> pd.DataFrame:
    device = next(model.parameters()).device
    model.eval()
    r_arr = regimes.reindex(index).fillna(0.0).values.astype(np.float32)
    rows = []
    dates = []
    with torch.no_grad():
        for i in range(cfg.lookback - 1, len(index)):
            sl = slice(i - cfg.lookback + 1, i + 1)
            xb = torch.tensor(x[sl][None, ...], dtype=torch.float32, device=device)
            eb = torch.tensor(edges[sl][None, ...], dtype=torch.float32, device=device)
            rb = torch.tensor(r_arr[sl][None, ...], dtype=torch.float32, device=device)
            pred = model(xb, eb, rb).detach().cpu().numpy()[0]
            rows.append(pred)
            dates.append(index[i])
    alpha = pd.DataFrame(rows, index=pd.DatetimeIndex(dates), columns=tickers)
    alpha = alpha.reindex(index).ffill().fillna(0.0)
    return alpha.rank(axis=1, pct=True).sub(0.5).ewm(alpha=0.25, adjust=False).mean().fillna(0.0)


def _enforce_sector_cap(weights: pd.Series, cap: float) -> pd.Series:
    out = weights.copy()
    sectors = pd.Series({t: SECTOR_MAP.get(t, "Other") for t in out.index})
    for _ in range(3):
        changed = False
        for sector in sectors.unique():
            cols = [c for c in out.index if sectors[c] == sector]
            total = float(out[cols].sum())
            if total > cap:
                out[cols] *= cap / max(total, 1e-12)
                changed = True
        if not changed:
            break
        residual = 1.0 - float(out.sum())
        if residual > 1e-12:
            room = pd.Series(0.0, index=out.index)
            for sector in sectors.unique():
                cols = [c for c in out.index if sectors[c] == sector]
                room[cols] = max(cap - float(out[cols].sum()), 0.0)
            if room.sum() > 0:
                out += residual * room / room.sum()
    return out.clip(lower=0.0) / max(float(out.sum()), 1e-12)


def regime_conditioned_hrp_tilt_weights(
    hrp_weights: pd.DataFrame,
    alpha: pd.DataFrame,
    returns: pd.DataFrame,
    stress: pd.Series,
    exp_cfg: ExperimentConfig,
    model_cfg: GraphAlphaConfig,
) -> pd.DataFrame:
    """Low-turnover risk-constrained alpha tilt over HRP."""
    rebalance_dates = _rebalance_dates(returns.index, "2W-FRI")
    current = hrp_weights.iloc[0].reindex(returns.columns).fillna(1.0 / returns.shape[1])
    current = current / current.sum()
    rows = []
    mkt = returns.mean(axis=1)
    realized_vol = (mkt.rolling(20, min_periods=10).std() * np.sqrt(252)).fillna(0.16)
    vol_scale = (0.16 / (realized_vol + 1e-12)).clip(0.55, 1.0)
    for i, date in enumerate(returns.index):
        if date in rebalance_dates and i >= exp_cfg.min_history:
            base = hrp_weights.loc[date].reindex(returns.columns).fillna(0.0)
            base = base / max(float(base.sum()), 1e-12)
            s = alpha.loc[date].reindex(returns.columns).fillna(0.0)
            z = (s - s.mean()) / (s.std() + 1e-12)
            stress_level = float(stress.reindex([date]).fillna(0.0).iloc[0]) if model_cfg.use_stress_overlay else 0.0
            tilt = model_cfg.tilt_strength * (1.0 - model_cfg.stress_tilt_cut * stress_level)
            raw = base * np.exp(tilt * z.clip(-2.0, 2.0))
            raw = raw.clip(upper=model_cfg.max_weight)
            target = raw / max(float(raw.sum()), 1e-12)
            target = _enforce_sector_cap(target, model_cfg.sector_cap)
            exposure = float(vol_scale.loc[date]) * (1.0 - 0.18 * stress_level)
            target = target * np.clip(exposure, 0.50, 1.0)
            blended = (1.0 - model_cfg.smoothing) * current + model_cfg.smoothing * target
            blended = blended / max(float(blended.sum()), 1e-12)
            if float(np.abs(blended - current).sum()) >= model_cfg.no_trade_band:
                current = blended
        rows.append(current.rename(date))
    return pd.DataFrame(rows)


def generate_research_v2_weights(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    volume: pd.DataFrame | None,
    hrp_weights: pd.DataFrame,
    train_index: pd.Index,
    val_index: pd.Index,
    fold_id: str,
    exp_cfg: ExperimentConfig,
    model_cfg: GraphAlphaConfig | None = None,
) -> tuple[OrderedDict[str, pd.DataFrame], pd.DataFrame, dict[str, float]]:
    """Train and infer the dynamic graph alpha model for one fold."""
    model_cfg = model_cfg or GraphAlphaConfig(seed=exp_cfg.seed)
    cube, feature_names, index, tickers = build_alpha_feature_cube(close, returns, volume)
    x_scaled, _, _ = _fit_scale_cube(cube, index, train_index)

    state = market_state_features(returns)
    if model_cfg.use_latent_regime or model_cfg.use_regime_conditioning or model_cfg.use_stress_overlay:
        regime_model = CausalLatentRegimeModel(model_cfg.regimes, model_cfg.seed).fit(state, train_index)
        regime_probs = regime_model.predict_proba(state)
        stress = regime_model.stress_probability(regime_probs)
    else:
        regime_probs = pd.DataFrame(1.0, index=state.index, columns=["latent_regime_0"])
        stress = pd.Series(0.0, index=state.index, name="latent_stress")
    if not model_cfg.use_regime_conditioning:
        regime_probs = pd.DataFrame(1.0, index=state.index, columns=["latent_regime_0"])

    edges = dynamic_edge_tensor(returns.reindex(columns=tickers), tickers, window=model_cfg.edge_window)
    if not model_cfg.use_dynamic_graph:
        edges = np.zeros_like(edges)

    future = close.shift(-model_cfg.horizon) / close - 1.0
    residual = future.sub(future.mean(axis=1), axis=0)
    target_rank = residual.rank(axis=1, pct=True).sub(0.5).fillna(0.0)
    future_returns = future.reindex(index).fillna(0.0)

    model, diag = _train_model(
        x_scaled,
        edges,
        regime_probs,
        target_rank,
        future_returns,
        index,
        train_index,
        val_index,
        model_cfg,
    )
    diag.update({f"cfg_{k}": float(v) if isinstance(v, (int, float)) else str(v) for k, v in asdict(model_cfg).items()})
    diag["n_features"] = float(len(feature_names))
    diag["n_assets"] = float(len(tickers))

    if model is None:
        # Causal fallback: use the strongest transparent factor feature.
        alpha = pd.DataFrame(cube[:, :, 0], index=index, columns=tickers)
    else:
        alpha = _predict_alpha(model, x_scaled, edges, regime_probs, index, tickers, model_cfg)

    weights = OrderedDict()
    weights["Dynamic Graph Alpha Tilt"] = regime_conditioned_hrp_tilt_weights(
        hrp_weights.reindex(index),
        alpha,
        returns.reindex(index),
        stress.reindex(index).fillna(0.0),
        exp_cfg,
        model_cfg,
    )

    alpha.to_csv(TABLE_DIR / f"{fold_id}_dynamic_graph_alpha_scores.csv")
    regime_probs.assign(latent_stress=stress).to_csv(TABLE_DIR / f"{fold_id}_research_v2_regimes.csv")
    (TABLE_DIR / f"{fold_id}_research_v2_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    return weights, regime_probs.assign(latent_stress=stress), diag
