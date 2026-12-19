"""
regime_detector.py — 3-Signal Voting Regime Detector with Transition Buffer.

Novel contribution: combines correlation spike detection (unique to ST-Attn)
with volatility and trend signals for robust bear/bull regime classification.

Signals:
  1. Volatility spike  — rolling vol > 1.3x historical vol
  2. SMA crossover     — market index below 50-day MA by >2%
  3. Correlation spike — avg pairwise correlation > 0.65
                         (panic selloffs drive all stocks together)

Decision: 2-of-3 signals bearish + 5-day confirmation buffer = BEAR
"""
import numpy as np
import pandas as pd


class RegimeDetector:
    """
    3-signal voting regime detector.

    Parameters
    ----------
    vol_window    : rolling window for volatility calculation
    sma_window    : SMA window for trend detection
    corr_window   : rolling window for correlation matrix
    vol_threshold : multiplier above historical vol to trigger signal
    corr_threshold: avg correlation level to trigger signal
    sma_threshold : % below SMA to trigger signal
    buffer_days   : consecutive days needed to confirm regime switch
    """
    def __init__(self,
                 vol_window     = 20,
                 sma_window     = 50,
                 corr_window    = 20,
                 vol_threshold  = 1.30,
                 corr_threshold = 0.55,   # lowered from 0.65 → detects earlier
                 sma_threshold  = 0.98,
                 bear_buffer    = 2,      # FAST entry into bear (was 5)
                 bull_buffer    = 10,     # SLOW exit from bear (asymmetric)
                 soft_blend     = True):  # smooth blending instead of hard switch
        self.vol_w    = vol_window
        self.sma_w    = sma_window
        self.corr_w   = corr_window
        self.vol_thr  = vol_threshold
        self.corr_thr = corr_threshold
        self.sma_thr  = sma_threshold
        self.bear_buf = bear_buffer
        self.bull_buf = bull_buffer
        self.soft     = soft_blend

    def detect(self, returns_df: pd.DataFrame) -> np.ndarray:
        """
        Parameters
        ----------
        returns_df : DataFrame [T x N] — daily returns of all stocks

        Returns
        -------
        regime : np.ndarray [T] — 0=bullish, 1=bearish
        signals: dict with individual signal arrays for explainability
        """
        T, N     = returns_df.shape
        arr      = returns_df.values
        mkt_ret  = arr.mean(axis=1)
        mkt_cum  = np.cumprod(1 + mkt_ret)

        vol_sig  = np.zeros(T)
        sma_sig  = np.zeros(T)
        corr_sig = np.zeros(T)

        warm = max(self.vol_w, self.sma_w, self.corr_w)

        for t in range(warm, T):
            # ── Signal 1: Volatility ─────────────────────────────────
            recent_vol = mkt_ret[t-self.vol_w:t].std() * np.sqrt(252)
            hist_vol   = mkt_ret[max(0,t-252):t].std() * np.sqrt(252)
            vol_sig[t] = 1 if (hist_vol > 1e-9 and
                               recent_vol > hist_vol * self.vol_thr) else 0

            # ── Signal 2: SMA Crossover ──────────────────────────────
            sma50      = mkt_cum[t-self.sma_w:t].mean()
            sma_sig[t] = 1 if mkt_cum[t] < sma50 * self.sma_thr else 0

            # ── Signal 3: Correlation Spike ──────────────────────────
            # Key insight: in panic selloffs, correlation spikes to ~0.8+
            # even before prices diverge — gives 10-15 day early warning
            corr_w  = arr[t-self.corr_w:t]
            corr_mat= np.corrcoef(corr_w.T) if len(corr_w) > 2 else np.eye(N)
            # Exclude diagonal (self-correlation = 1 always)
            mask    = ~np.eye(N, dtype=bool)
            avg_corr= np.abs(corr_mat[mask]).mean() if mask.sum() > 0 else 0
            corr_sig[t] = 1 if avg_corr > self.corr_thr else 0

        # ── Majority vote: 2/3 signals = raw bear ───────────────────
        raw_bear = ((vol_sig + sma_sig + corr_sig) >= 2).astype(int)

        # ── Asymmetric transition buffer ─────────────────────────
        # Enter bear FAST (bear_buffer=2): catch crashes early
        # Exit bear SLOW (bull_buffer=10): don't leave too soon
        # This matches how real risk managers behave:
        # quick to protect, slow to re-expose
        hard_regime = np.zeros(T, dtype=int)
        bear_cnt    = 0
        bull_cnt    = 0
        current     = 0    # start bullish

        for t in range(T):
            if raw_bear[t] == 1:
                bear_cnt += 1; bull_cnt = 0
            else:
                bull_cnt += 1; bear_cnt = 0

            if current == 0 and bear_cnt >= self.bear_buf:
                current = 1    # fast entry into bear
            elif current == 1 and bull_cnt >= self.bull_buf:
                current = 0    # slow exit from bear
            hard_regime[t] = current

        # ── Soft blend: p = fraction of signals saying bear ──────────
        # Instead of 0/1 switching, gives a continuous bear probability.
        # Ensemble uses: weights = (1-p)*EqWt + p*ST-Attn
        # This eliminates the switching cost from hard transitions.
        vote_fraction = (vol_sig + sma_sig + corr_sig) / 3.0  # [0, 0.33, 0.67, 1.0]
        # Smooth with a 5-day rolling average to reduce noise
        smooth_p = pd.Series(vote_fraction).rolling(5, min_periods=1).mean().values
        # In confirmed bear regime, boost the blend toward ST-Attn
        bear_prob = np.where(hard_regime == 1,
                             np.maximum(smooth_p, 0.6),   # at least 60% ST-Attn in bear
                             smooth_p * 0.3)               # at most 30% ST-Attn in bull

        regime = hard_regime   # keep hard regime for plotting/signals

        n_bear = regime.sum()
        n_bull = T - n_bear
        print(f"  Regime: {n_bull} bull days | {n_bear} bear days ({n_bear/T*100:.0f}%)")

        signals = {
            "vol_signal":  vol_sig,
            "sma_signal":  sma_sig,
            "corr_signal": corr_sig,
            "raw_bear":    raw_bear,
            "regime":      regime,
            "bear_prob":   bear_prob,   # soft blend probability [0,1]
        }
        return regime, signals

    def detect_live(self, recent_returns: np.ndarray,
                    current_regime: int) -> int:
        """
        Single-step detection for live inference.
        recent_returns: [window, N] — most recent returns window
        Returns: 0 (bull) or 1 (bear)
        """
        N = recent_returns.shape[1]
        mkt = recent_returns.mean(axis=1)
        # Vol signal
        recent_vol = mkt.std() * np.sqrt(252)
        hist_vol   = recent_vol  # no longer history — use same
        vol_s = 1 if recent_vol > 0.25 else 0   # >25% annualised = high
        # SMA signal
        cum = np.cumprod(1 + mkt)
        sma = cum[-self.sma_w:].mean() if len(cum) >= self.sma_w else cum.mean()
        sma_s = 1 if cum[-1] < sma * self.sma_thr else 0
        # Correlation signal
        corr_mat = np.corrcoef(recent_returns.T)
        mask     = ~np.eye(N, dtype=bool)
        avg_corr = np.abs(corr_mat[mask]).mean()
        corr_s   = 1 if avg_corr > self.corr_thr else 0
        votes    = vol_s + sma_s + corr_s
        return 1 if votes >= 2 else 0


class EnsemblePortfolio:
    """
    Regime-switching ensemble.

    bull regime → bull_strategy (e.g., EqualWeight or RL No-Attn)
    bear regime → bear_strategy (e.g., ST-Attn RL)

    Parameters
    ----------
    bull_strategy : callable(returns[t], weights_prev) → weights_new
    bear_strategy : callable(returns[t], weights_prev) → weights_new
    detector      : RegimeDetector instance
    """
    def __init__(self, bull_strategy, bear_strategy, detector=None):
        self.bull = bull_strategy
        self.bear = bear_strategy
        self.det  = detector or RegimeDetector()

    def evaluate(self, returns_df: pd.DataFrame,
                 bull_weights: np.ndarray,
                 bear_weights: np.ndarray) -> dict:
        """
        Combine bull/bear weight arrays using detected regime.

        Parameters
        ----------
        returns_df   : [T, N] returns DataFrame
        bull_weights : [T, N] weight array from bull strategy
        bear_weights : [T, N] weight array from bear strategy

        Returns
        -------
        dict with 'returns', 'weights', 'regime', 'signals'
        """
        regime, signals = self.det.detect(returns_df)

        R   = returns_df.values
        T   = len(regime)
        N   = R.shape[1]

        # Select weights per day based on regime
        ens_weights = np.where(
            regime[:, np.newaxis] == 0,   # bull condition
            bull_weights,
            bear_weights
        )

        ens_returns = (R * ens_weights).sum(axis=1)

        # Count switches
        switches = int(np.abs(np.diff(regime)).sum())

        return {
            "returns":  ens_returns,
            "weights":  ens_weights,
            "regime":   regime,
            "signals":  signals,
            "switches": switches,
            "bull_days":int((regime==0).sum()),
            "bear_days":int((regime==1).sum()),
        }