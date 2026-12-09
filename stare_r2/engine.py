"""One execution and accounting engine for every agent family and baseline.

Chronology of a segment with dates d_0 .. d_{N-1} (common calendar):
  * close d_0: capital C0 in cash, V(d_0) = C0.  First decision.
  * step k (k = 0 .. N-2):
      - decision at the close of d_k from the observation built from bars <= d_k
        (features at d_k, holdings and cash marked at the close of d_k);
      - optional liquidation rule: signal = turbulence(d_k) (returns up to d_k);
        if signal > tau the executed target is 100% cash;
      - execution at the OPEN of d_{k+1}: the portfolio is first marked at the
        open (overnight move accrues to the old holdings), then rebalanced to
        the executed target weights;
      - mark at the CLOSE of d_{k+1}: V(d_{k+1}).
  * close d_{N-1}: last mark; no decision (there is no later open in the data).
Action interface (all families): a target weight vector over [assets..., CASH],
non-negative, summing to 1.  Holdings are fractional shares (no integer lots).
Costs: proportional rate `cost_rate` on the traded notional at the open price
(commission + spread + slippage in one explicit rate).  The post-trade value
solves V_post = V_open - cost_rate * sum_i |w_i V_post - h_i o_i|, so the cash
weight is exactly the target and cash never goes negative.
A target of None means "no trade" (used by buy-and-hold after entry).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import Market
from .features import ASSET_FEATURES, FeatureStore


@dataclass
class EngineConfig:
    initial_capital: float = 1_000_000.0
    cost_rate: float = 0.0005            # 5 bps of traded notional
    tau: float | None = None             # liquidation-rule threshold on turbulence; None = rule off


@dataclass
class Episode:
    fs: FeatureStore
    start: str
    end: str
    cfg: EngineConfig = field(default_factory=EngineConfig)

    def __post_init__(self):
        self.fs.check_segment(self.start, self.end)
        m = self.fs.market.window(self.start, self.end)
        self.dates = m.dates
        if len(self.dates) < 2:
            raise ValueError("segment needs at least two dates")
        self.open = m.open.to_numpy(float)
        self.close = m.close.to_numpy(float)
        self.tickers = m.tickers
        self.n = len(self.tickers)
        self.turb = self.fs.turb.reindex(self.dates).to_numpy(float)
        self.feat = np.stack([self.fs.asset[f].reindex(self.dates).to_numpy(float) for f in ASSET_FEATURES], axis=2)  # (T, n, 5)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.k = 0
        self.cash = float(self.cfg.initial_capital)
        self.h = np.zeros(self.n)
        self.values = [self.cash]          # V(d_0) .. marked at closes
        self.records: list[dict] = []
        return self.observation()

    @property
    def done(self) -> bool:
        return self.k >= len(self.dates) - 1

    def value_at_close(self, k: int | None = None) -> float:
        k = self.k if k is None else k
        return float(self.cash + self.h @ self.close[k])

    def weights_at_close(self) -> np.ndarray:
        v = self.value_at_close()
        return np.r_[self.h * self.close[self.k] / v, self.cash / v]

    def observation(self) -> np.ndarray:
        """Flattened, feature-major: [5 asset features x n] + [asset weights (n)] + [cash weight]."""
        w = self.weights_at_close()
        return np.concatenate([self.feat[self.k].T.reshape(-1), w]).astype(np.float64)

    def observation_table(self) -> pd.DataFrame:
        """The same numbers as observation(), one row per asset (used for LLM prompts)."""
        w = self.weights_at_close()
        df = pd.DataFrame(self.feat[self.k], columns=ASSET_FEATURES)
        df["weight"] = w[:-1]
        df.attrs["cash_weight"] = float(w[-1])
        return df

    def obs_hash(self) -> str:
        return hashlib.sha256(np.round(self.observation(), 12).tobytes()).hexdigest()[:16]

    # ------------------------------------------------------------------ step
    def step(self, target: np.ndarray | None, proposed=None, meta: dict | None = None) -> dict:
        if self.done:
            raise RuntimeError("episode finished: no open after the last date")
        k = self.k
        d_dec, d_exe = self.dates[k], self.dates[k + 1]
        signal = float(self.turb[k])
        override = self.cfg.tau is not None and signal > self.cfg.tau
        if target is not None:
            target = np.asarray(target, float)
            if target.shape != (self.n + 1,) or np.any(target < -1e-12) or not np.isclose(target.sum(), 1.0, atol=1e-9):
                raise ValueError("target must be n+1 non-negative weights summing to 1 (assets..., CASH)")
            target = np.clip(target, 0.0, None)
            target = target / target.sum()
        executed = np.r_[np.zeros(self.n), 1.0] if override else target
        o = self.open[k + 1]
        v_open = float(self.cash + self.h @ o)
        h_old = self.h.copy()
        if executed is None:                              # no trade
            cost, v_post, h_new, cash_new = 0.0, v_open, h_old, self.cash
        else:
            v_post = v_open
            for _ in range(50):
                notional = np.abs(executed[:-1] * v_post - h_old * o).sum()
                v_new = v_open - self.cfg.cost_rate * notional
                if abs(v_new - v_post) <= 4 * np.spacing(abs(v_post)):      # relative: a few ulps at any scale
                    v_post = v_new
                    break
                v_post = v_new
            else:
                raise RuntimeError(f"post-trade value did not converge at step {k} (cost_rate {self.cfg.cost_rate})")
            h_new = executed[:-1] * v_post / o
            cash_new = float(executed[-1] * v_post)
            cost = v_open - v_post
        traded = (h_new - h_old) * o
        self.h, self.cash = h_new, cash_new
        self.k = k + 1
        v_close = self.value_at_close()
        v_prev = self.values[-1]
        self.values.append(v_close)
        rec = {
            "step": k, "decision_date": str(d_dec.date()), "execution_date": str(d_exe.date()),
            "turbulence_signal": signal, "tau": self.cfg.tau, "override": bool(override),
            "proposed": None if proposed is None else np.asarray(proposed, float).tolist(),
            "target": None if target is None else target.tolist(),
            "executed": None if executed is None else executed.tolist(),
            "value_prev_close": v_prev, "value_open_pre_trade": v_open, "value_post_trade": v_post,
            "cost": float(cost), "gross_traded_notional": float(np.abs(traded).sum()),
            "fill_prices_open": o.tolist(), "shares_delta": (h_new - h_old).tolist(),
            "cash_after": cash_new, "value_close": v_close, "log_return": float(np.log(v_close / v_prev)),
        }
        if meta:
            rec["meta"] = meta
        self.records.append(rec)
        return rec

    # ------------------------------------------------------------------ outputs
    def value_series(self) -> pd.Series:
        return pd.Series(self.values, index=self.dates[: len(self.values)], name="value")

    def trades_frame(self) -> pd.DataFrame:
        rows = []
        for r in self.records:
            for i, t in enumerate(self.tickers):
                dq = r["shares_delta"][i]
                if abs(dq) > 0:
                    rows.append({"step": r["step"], "decision_date": r["decision_date"], "execution_date": r["execution_date"],
                                 "ticker": t, "shares": dq, "price": r["fill_prices_open"][i], "notional": dq * r["fill_prices_open"][i],
                                 "cost_rate": self.cfg.cost_rate})
        return pd.DataFrame(rows)


def softmax_weights(action: np.ndarray, kappa: float = 3.0) -> np.ndarray:
    """DRL output a in [-1,1]^(n+1) -> target weights softmax(kappa * a)."""
    z = kappa * np.asarray(action, float)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def rebuild_values_from_trades(ep: Episode) -> np.ndarray:
    """Recompute V(d_1..d_{N-1}) from the logged executions only (verification)."""
    h = np.zeros(ep.n)
    cash = ep.cfg.initial_capital
    out = []
    for r in ep.records:
        dq = np.asarray(r["shares_delta"])
        o = np.asarray(r["fill_prices_open"])
        cash = cash - dq @ o - r["cost"]
        h = h + dq
        out.append(cash + h @ ep.close[r["step"] + 1])
    return np.array(out)
