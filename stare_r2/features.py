"""Causal features for STARE round 2.

Every feature at date t is a function of bars dated <= t only, computed ONCE on
the full continuous history (2008-03-19 onward), so train, validation and test
segments share one construction and no history is restarted at a segment
boundary.  Warm-up: a date is usable only when every feature of every asset is
defined (no zero or 50 filling).

Per asset (n = 28):
  norm_price  close_t / max(close_{t-251..t})       rolling 252-day maximum, causal
  macd_rel    (EMA12 - EMA26 of close)_t / close_t   MACD line (12, 26), scale-free
  rsi         RSI(14, Wilder smoothing)_t / 100
  stoch_k     fast %K(14) = (close - min low14) / (max high14 - min low14)
  fr20        (close - min low20) / (max high20 - min low20)   20-day range position
Market:
  turbulence  SQUARED Mahalanobis distance of the day's 28 close-to-close returns from
              the mean of the previous 252 returns, using the pseudo-inverse of
              their covariance (Kritzman and Li 2010); uses returns up to t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Market

ASSET_FEATURES = ["norm_price", "macd_rel", "rsi", "stoch_k", "fr20"]
NORM_WINDOW = 252
TURB_WINDOW = 252


def _rsi_wilder(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    d = close.diff()
    up = d.clip(lower=0.0)
    dn = (-d).clip(lower=0.0)
    au = up.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    ad = dn.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = au / ad.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return rsi.where(ad > 0, 100.0).where(au.notna())


def asset_features(m: Market) -> dict[str, pd.DataFrame]:
    c, h, l = m.close, m.high, m.low
    norm_price = c / c.rolling(NORM_WINDOW, min_periods=NORM_WINDOW).max()
    ema12 = c.ewm(span=12, adjust=False, min_periods=26).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=26).mean()
    macd_rel = (ema12 - ema26) / c
    rsi = _rsi_wilder(c, 14) / 100.0
    ll14, hh14 = l.rolling(14, min_periods=14).min(), h.rolling(14, min_periods=14).max()
    stoch_k = (c - ll14) / (hh14 - ll14).replace(0.0, np.nan)
    ll20, hh20 = l.rolling(20, min_periods=20).min(), h.rolling(20, min_periods=20).max()
    fr20 = (c - ll20) / (hh20 - ll20).replace(0.0, np.nan)
    return {"norm_price": norm_price, "macd_rel": macd_rel, "rsi": rsi, "stoch_k": stoch_k, "fr20": fr20}


def turbulence(m: Market, window: int = TURB_WINDOW) -> pd.Series:
    r = m.close.pct_change()
    vals = np.full(len(r), np.nan)
    R = r.to_numpy()
    for i in range(window + 1, len(r)):
        past = R[i - window:i]
        mu = past.mean(axis=0)
        cov = np.cov(past.T)
        diff = R[i] - mu
        vals[i] = float(diff @ np.linalg.pinv(cov) @ diff)
    return pd.Series(vals, index=r.index, name="turbulence")


class FeatureStore:
    """All features on the common calendar, plus the first usable date."""

    def __init__(self, m: Market):
        self.market = m
        self.asset = asset_features(m)
        self.turb = turbulence(m)
        valid = pd.concat([f.notna().all(axis=1) for f in self.asset.values()] + [self.turb.notna()], axis=1).all(axis=1)
        # first date after which every feature stays defined
        bad = valid[~valid]
        self.first_valid = valid.index[valid.index > bad.index.max()][0] if len(bad) else valid.index[0]

    def asset_matrix(self, date: pd.Timestamp) -> np.ndarray:
        """(n_assets, n_features) at date, feature order ASSET_FEATURES."""
        return np.column_stack([self.asset[f].loc[date].to_numpy(dtype=float) for f in ASSET_FEATURES])

    def check_segment(self, start: str, end: str) -> None:
        if pd.Timestamp(start) < self.first_valid:
            raise ValueError(f"segment starts {start} before first fully valid feature date {self.first_valid.date()}")
