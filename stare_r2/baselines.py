"""Reference strategies, executed by the same engine as the agents.

Each policy maps the decision date d_k (close) to a target weight vector or to
None (no trade).  Every statistic uses closes dated <= d_k from the full history,
so the first test-window decision already has its look-back window.
Rebalancing frequency "M": the first decision of each calendar month (and the
first decision of the segment).  Costs: the engine's cost_rate on every trade,
including the initial purchase.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from .engine import Episode


class Policy:
    name = "policy"

    def __call__(self, ep: Episode) -> np.ndarray | None:
        raise NotImplementedError


def _ew(n: int) -> np.ndarray:
    return np.r_[np.full(n, 1.0 / n), 0.0]


def _is_rebalance_day(ep: Episode, freq: str) -> bool:
    if ep.k == 0 or freq == "D":
        return True
    if freq == "M":
        return ep.dates[ep.k].month != ep.dates[ep.k - 1].month
    raise ValueError(freq)


def _hist_returns(ep: Episode, lookback: int) -> pd.DataFrame:
    c = ep.fs.market.close
    d = ep.dates[ep.k]
    past = c.loc[:d].iloc[-(lookback + 1):]
    if len(past) < lookback + 1:
        raise ValueError(f"not enough history at {d.date()} for lookback {lookback}")
    return past.pct_change().iloc[1:]


class BuyAndHold(Policy):
    """Equal weight bought at the first open of the segment, never rebalanced."""
    name = "buy_and_hold"

    def __call__(self, ep):
        return _ew(ep.n) if ep.k == 0 else None


class BuyAndHoldReenter(Policy):
    """Buy-and-hold that, after a liquidation by the rule, buys equal weight again at the
    first decision whose signal is back at or below tau (otherwise identical to BuyAndHold).
    Without the rule it is exactly BuyAndHold."""
    name = "buy_and_hold_reenter"

    def __call__(self, ep):
        if ep.k == 0:
            return _ew(ep.n)
        last = ep.records[-1] if ep.records else None
        tau = ep.cfg.tau
        if last is not None and last["override"] and tau is not None and ep.turb[ep.k] <= tau:
            return _ew(ep.n)
        return None


class EqualWeight(Policy):
    def __init__(self, freq: str = "M"):
        self.freq = freq
        self.name = f"equal_weight_rebal_{freq}"

    def __call__(self, ep):
        return _ew(ep.n) if _is_rebalance_day(ep, self.freq) else None


class InverseVol(Policy):
    def __init__(self, lookback: int = 63, freq: str = "M"):
        self.lookback, self.freq = lookback, freq
        self.name = f"inverse_vol_{lookback}d_{freq}"

    def __call__(self, ep):
        if not _is_rebalance_day(ep, self.freq):
            return None
        sd = _hist_returns(ep, self.lookback).std(ddof=1).to_numpy()
        w = (1.0 / sd) / (1.0 / sd).sum()
        return np.r_[w, 0.0]


class MinVariance(Policy):
    """Long-only minimum variance on a Ledoit-Wolf shrunk covariance."""

    def __init__(self, lookback: int = 252, freq: str = "M"):
        self.lookback, self.freq = lookback, freq
        self.name = f"min_variance_lw_{lookback}d_{freq}"

    def __call__(self, ep):
        if not _is_rebalance_day(ep, self.freq):
            return None
        R = _hist_returns(ep, self.lookback).to_numpy()
        S = LedoitWolf().fit(R).covariance_
        n = S.shape[0]
        res = minimize(lambda w: w @ S @ w, np.full(n, 1.0 / n), jac=lambda w: 2 * S @ w, method="SLSQP",
                       bounds=[(0.0, 1.0)] * n, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                       options={"ftol": 1e-14, "maxiter": 500})
        if not res.success:
            raise RuntimeError(f"min-variance optimisation failed at {ep.dates[ep.k].date()}: {res.message}")
        w = np.clip(res.x, 0.0, None)
        return np.r_[w / w.sum(), 0.0]


class Momentum(Policy):
    """12-1 momentum: return from close t-252 to close t-21; top-k equal weight."""

    def __init__(self, top: int = 10, freq: str = "M"):
        self.top, self.freq = top, freq
        self.name = f"momentum_12_1_top{top}_{freq}"

    def __call__(self, ep):
        if not _is_rebalance_day(ep, self.freq):
            return None
        c = ep.fs.market.close.loc[: ep.dates[ep.k]]
        if len(c) < 253:
            raise ValueError("not enough history for 12-1 momentum")
        mom = c.iloc[-22] / c.iloc[-253] - 1.0
        sel = mom.nlargest(self.top).index
        w = np.array([1.0 / self.top if t in sel else 0.0 for t in ep.tickers])
        return np.r_[w, 0.0]


class AllCash(Policy):
    name = "all_cash"

    def __call__(self, ep):
        return np.r_[np.zeros(ep.n), 1.0] if ep.k == 0 else None


def run_policy(ep: Episode, policy: Policy) -> Episode:
    ep.reset()
    while not ep.done:
        t = policy(ep)
        ep.step(t, proposed=t, meta={"policy": policy.name})
    return ep


def legacy_ew_daily_no_cost(fs, start: str, end: str) -> pd.Series:
    """The submission's 'benchmark' (audit reference only): mean close-to-close
    return compounded, equal weight re-established at every close, no costs."""
    c = fs.market.close.loc[start:end]
    r = c.pct_change().fillna(0.0).mean(axis=1)
    return 1_000_000.0 * (1 + r).cumprod()


ALL_BASELINES = [BuyAndHold, lambda: EqualWeight("M"), lambda: EqualWeight("D"), InverseVol, MinVariance, Momentum, AllCash]
