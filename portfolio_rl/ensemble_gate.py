"""Probabilistic regimes and learned mixture-of-experts gating."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from config import ExperimentConfig
from feature_engineering import market_state_features


@dataclass
class RegimeStateModel:
    n_states: int = 5
    seed: int = 42
    scaler: StandardScaler | None = None
    model: GaussianMixture | None = None
    state_order_: list[int] | None = None

    def fit(self, returns: pd.DataFrame, train_index: pd.Index) -> "RegimeStateModel":
        feats = market_state_features(returns).reindex(train_index).fillna(0.0)
        self.scaler = StandardScaler().fit(feats.values)
        x = self.scaler.transform(feats.values)
        n = min(self.n_states, max(2, len(feats) // 60))
        self.model = GaussianMixture(n_components=n, covariance_type="full", random_state=self.seed, reg_covar=1e-5)
        self.model.fit(x)
        probs = self.model.predict_proba(x)
        realized_vol = feats["vol_20"].values
        risk_score = probs.T @ realized_vol / np.maximum(probs.sum(axis=0), 1e-12)
        self.state_order_ = list(np.argsort(risk_score))
        return self

    def predict_proba(self, returns: pd.DataFrame) -> pd.DataFrame:
        if self.scaler is None or self.model is None:
            raise RuntimeError("RegimeStateModel must be fit before predict_proba")
        feats = market_state_features(returns).fillna(0.0)
        probs = self.model.predict_proba(self.scaler.transform(feats.values))
        order = self.state_order_ or list(range(probs.shape[1]))
        probs = probs[:, order]
        names = ["regime_bull", "regime_sideways", "regime_high_vol", "regime_bear", "regime_crisis"]
        names = names[: probs.shape[1]]
        return pd.DataFrame(probs, index=returns.index, columns=names)


@dataclass
class MixtureOfExpertsGate:
    smoothing: float = 0.35
    seed: int = 42
    scaler: StandardScaler | None = None
    clf: LogisticRegression | None = None
    expert_names_: list[str] | None = None

    def fit(
        self,
        state_features: pd.DataFrame,
        expert_returns: pd.DataFrame,
        fit_index: pd.Index,
    ) -> "MixtureOfExpertsGate":
        common = state_features.index.intersection(expert_returns.index).intersection(fit_index)
        x = state_features.reindex(common).fillna(0.0)
        y_returns = expert_returns.reindex(common).fillna(-1.0)
        labels = y_returns.values.argmax(axis=1)
        self.expert_names_ = list(y_returns.columns)
        if len(np.unique(labels)) < 2:
            self.scaler = StandardScaler().fit(x.values)
            self.clf = None
            return self
        self.scaler = StandardScaler().fit(x.values)
        self.clf = LogisticRegression(max_iter=500, random_state=self.seed)
        self.clf.fit(self.scaler.transform(x.values), labels)
        return self

    def probabilities(self, state_features: pd.DataFrame) -> pd.DataFrame:
        if self.expert_names_ is None or self.scaler is None:
            raise RuntimeError("MixtureOfExpertsGate must be fit before probabilities")
        x = self.scaler.transform(state_features.fillna(0.0).values)
        n = len(self.expert_names_)
        if self.clf is None:
            probs = np.ones((len(state_features), n)) / n
        else:
            raw = self.clf.predict_proba(x)
            probs = np.zeros((len(state_features), n))
            for col, klass in enumerate(self.clf.classes_):
                probs[:, int(klass)] = raw[:, col]
            missing = probs.sum(axis=1) <= 0
            probs[missing] = 1.0 / n
            probs = probs / probs.sum(axis=1, keepdims=True)
        p = pd.DataFrame(probs, index=state_features.index, columns=self.expert_names_)
        return p.ewm(alpha=self.smoothing, adjust=False).mean().div(
            p.ewm(alpha=self.smoothing, adjust=False).mean().sum(axis=1), axis=0
        )


def blend_expert_weights(
    expert_weights: dict[str, pd.DataFrame],
    gate_probs: pd.DataFrame,
    cfg: ExperimentConfig,
) -> pd.DataFrame:
    names = [n for n in gate_probs.columns if n in expert_weights]
    if not names:
        raise ValueError("No gate experts match supplied expert weights")
    columns = expert_weights[names[0]].columns
    blended = pd.DataFrame(0.0, index=gate_probs.index, columns=columns)
    for name in names:
        w = expert_weights[name].reindex(gate_probs.index).ffill().fillna(0.0).reindex(columns=columns).fillna(0.0)
        blended += w.mul(gate_probs[name], axis=0)
    blended = blended.clip(lower=0.0)
    blended = blended.div(blended.sum(axis=1).replace(0, np.nan), axis=0).fillna(1.0 / len(columns))
    return blended
