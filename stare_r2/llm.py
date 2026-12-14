"""LLM agent for STARE round 2: prompt, output schema, API client, logging, resume.

Information parity: the decision prompt carries exactly the numbers of the DRL
observation (5 features x 28 assets, 28 asset weights, cash weight), one row per
asset; macd_rel is printed with 5 decimals (its magnitude is ~1e-2), the other
columns with 4.  No calendar date, no day index, no portfolio value, no extra
feedback.  Rows appear in one fixed, seeded random order that is the SAME in both
conditions, so a row's position does not reveal the asset.  The two conditions
differ ONLY in the asset labels: "pseudonym" (A01..A28, seeded permutation) or
"ticker" (the symbols).

Output schema: {"weights": [w_1, ..., w_28, w_cash]} in the table's row order;
mapped back to the engine's asset order before execution.  Validation: exactly
29 finite non-boolean numbers >= 0 with a positive sum; the engine receives them
normalised.  Invalid output is retried with the error appended (logged); after
`max_attempts` the decision is a LOGGED fallback (no trade).

Transport failures (HTTP errors after retries, provider errors, a served model,
provider or price tier different from the pin) are NOT decision attempts: they
are logged as `transport_error` / `provider_mismatch`, the run is marked
"aborted" and the process stops; relaunching resumes from the logs.
Secrets: the API key is read from an environment variable at call time and is
never written to any file.

Spending control (protocol v4): every paid HTTP attempt first reserves its MAXIMUM
cost (prompt-token upper bound = characters + overhead, times the pinned prompt
price, plus max_tokens times the completion price, times 1.10) in a file-locked,
append-only ledger shared by all runs of the phase.  An attempt whose reservation,
added to the spend and to the pending reservations, could exceed the cap is never
sent: the run stops ("stopped_budget", resumable).  After the response the
reservation is settled with the reported cost, with the full reservation when the
cost is unknown (timeout, connection error, no usage), or with 0 for an HTTP error
status.  Reservations left pending by a crash are charged in full.  The ledger is
reconciled with the key's usage reported by OpenRouter (GET /api/v1/key, free).
"""
from __future__ import annotations

import fcntl
import hashlib
import math
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .engine import Episode

STRATEGIES = ["trend_following", "mean_reversion", "breakout", "volatility_scalping", "risk_off"]
FEATURE_DOC = (
    "Columns, all computed from daily data up to and including today's close:\n"
    "- norm_price: today's close divided by the highest close of the last 252 trading days (<= 1).\n"
    "- macd_rel: MACD line (12-day EMA minus 26-day EMA of the close) divided by today's close.\n"
    "- rsi: 14-day relative strength index divided by 100 (0 to 1).\n"
    "- stoch_k: position of today's close in the 14-day low-high range (0 = low, 1 = high).\n"
    "- fr20: position of today's close in the 20-day low-high range (0 = low, 1 = high).\n"
    "- weight: the asset's current weight in your portfolio at today's close."
)
COST_RATIO_BOUNDS = (0.6, 1.5)   # reported cost / list-price cost; flex tiers are ~0.5, priority/fast ~1.8-2.0


class TransportError(RuntimeError):
    """The provider could not answer, or answered from the wrong model/provider/tier: the run is aborted, not degraded."""


@dataclass
class LLMConfig:
    model_id: str
    condition: str                      # "pseudonym" | "ticker"
    temperature: float | None = 0.1
    max_tokens: int = 600
    max_attempts: int = 3
    strategy_stage: bool = True
    pseudonym_seed: int = 20261104
    row_order_seed: int = 20261105
    cost_bps: float = 5.0
    extra_params: dict = field(default_factory=dict)   # e.g. {"provider": {...}, "reasoning": {"effort": "low"}}
    expected_provider: str | None = None                # provider name as returned by the API, e.g. "OpenAI"
    accepted_models: list = field(default_factory=list) # served-model ids accepted (exact, or followed by a dated "-YYYYMMDD")
    list_price: dict | None = None                      # USD per token of the pinned endpoint: prompt, completion, cache_read

    def to_dict(self):
        return asdict(self)


def labels_for(tickers: list[str], condition: str, seed: int) -> list[str]:
    """Label of each asset in ENGINE order."""
    if condition == "ticker":
        return list(tickers)
    if condition == "pseudonym":
        perm = np.random.default_rng(seed).permutation(len(tickers))
        return [f"A{int(i) + 1:02d}" for i in perm]
    raise ValueError(condition)


def row_order(n: int, seed: int) -> list[int]:
    """Engine indices in the order the rows are shown (identical in both conditions)."""
    return [int(i) for i in np.random.default_rng(seed).permutation(n)]


def state_table_text(ep: Episode, labels: list[str], order: list[int] | None = None) -> str:
    df = ep.observation_table()
    order = list(range(ep.n)) if order is None else order
    lines = ["asset,norm_price,macd_rel,rsi,stoch_k,fr20,weight"]
    for i in order:
        r = df.iloc[i]
        lines.append(f"{labels[i]},{r.norm_price:.4f},{r.macd_rel:.5f},{r.rsi:.4f},{r.stoch_k:.4f},{r.fr20:.4f},{r.weight:.4f}")
    lines.append(f"CASH,,,,,,{df.attrs['cash_weight']:.4f}")
    return "\n".join(lines)


def system_prompt(cfg: LLMConfig, n: int) -> str:
    return (
        f"You manage a long-only portfolio of {n} stocks plus cash. Each trading day you see one table of "
        "technical features computed from past prices, and you choose target portfolio weights. "
        f"Your weights are executed at the next trading day's open; every trade costs {cfg.cost_bps:g} basis points "
        "of the traded value. The objective is the risk-adjusted return (Sharpe ratio of daily returns) of the "
        "portfolio over the whole episode.\n" + FEATURE_DOC
    )


def strategy_messages(cfg: LLMConfig, table: str, n: int) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt(cfg, n)},
        {"role": "user", "content": "Before trading starts, commit to ONE style for the whole episode, chosen from: "
         + ", ".join(STRATEGIES) + ".\nReturn only JSON: {\"strategy\": \"<one value>\"}.\n\nToday's table:\n" + table},
    ]


def decision_messages(cfg: LLMConfig, table: str, n: int, shown_labels: list[str], strategy: str | None) -> list[dict]:
    """shown_labels: labels in the table's row order."""
    order = ", ".join(shown_labels + ["CASH"])
    u = ""
    if strategy:
        u += f"Committed style: {strategy}.\n"
    u += ("Choose target weights for the next open. Return only JSON with one key, \"weights\": a list of "
          f"{n + 1} non-negative numbers summing to 1, in this order: {order}.\n\nToday's table:\n{table}")
    return [{"role": "system", "content": system_prompt(cfg, n)}, {"role": "user", "content": u}]


def correction_messages(first_two: list[dict], bad_text: str | None, err: str, what: str) -> list[dict]:
    """Retry prompt: the original request, the invalid answer (omitted when empty; some providers reject an
    empty assistant turn) and the validation error."""
    tail = [{"role": "assistant", "content": bad_text}] if bad_text else []
    return list(first_two) + tail + [{"role": "user", "content": f"Your output was invalid ({err}). {what}"}]


RETRY_WEIGHTS = "Return only the JSON object."
RETRY_STRATEGY = "Return only the JSON object with one allowed value."


def _json_objects(text: str):
    """Top-level JSON objects in the text, left to right (objects nested inside another object are not yielded)."""
    dec = json.JSONDecoder()
    i = 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return
        try:
            obj, end = dec.raw_decode(text, i)
        except (json.JSONDecodeError, RecursionError):
            i += 1
            continue
        if isinstance(obj, dict):
            yield obj
        i = end


def parse_weights(text: str | None, n_out: int) -> tuple[np.ndarray | None, str | None]:
    if not text:
        return None, "empty response"
    cands = [o for o in _json_objects(text) if isinstance(o.get("weights"), list)]
    if not cands:
        return None, "no JSON object with a list 'weights'"
    w = cands[-1]["weights"]
    if len(w) != n_out:
        return None, f"'weights' has {len(w)} values, expected {n_out}"
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in w):
        return None, "every weight must be a JSON number"
    try:
        arr = np.array([float(x) for x in w])
    except OverflowError:
        return None, "weights must be finite and >= 0"
    with np.errstate(over="ignore"):
        tot = arr.sum()
    if not np.all(np.isfinite(arr)) or np.any(arr < 0) or not np.isfinite(tot):
        return None, "weights must be finite and >= 0"
    if tot <= 0:
        return None, "weights sum to zero"
    return arr, None


def parse_strategy(text: str | None) -> tuple[str | None, str | None]:
    """Same rule as parse_weights: the LAST top-level object carrying the key."""
    cands = [o["strategy"] for o in _json_objects(text or "") if isinstance(o.get("strategy"), str)]
    if not cands:
        return None, "no JSON object with a string 'strategy'"
    s = cands[-1]
    norm = re.sub(r"[\s\-]+", "_", s.strip().lower())
    if norm in STRATEGIES:
        return norm, None
    return None, f"strategy not in menu: {s!r}"


def _safe_parse(fn, *args):
    try:
        return fn(*args)
    except Exception as e:                 # never lose a paid response to a parser exception
        return None, f"unparseable answer ({type(e).__name__})"


# ---------------------------------------------------------------------- spending control
class BudgetExhausted(RuntimeError):
    """The next attempt could exceed the authorized cap: it was NOT sent; the run stops and can resume later."""


RESERVATION_MARGIN = 1.10
MAYBE_BILLED_STATUSES = (408, 500, 502, 504, 520, 521, 522, 523, 524)   # 400-403, 429 and 503 are refused before generation
PROMPT_TOKEN_OVERHEAD = 64          # chat formatting tokens per request (upper-bound allowance)
PER_MESSAGE_OVERHEAD = 16


def max_attempt_cost(cfg: "LLMConfig", msgs: list[dict]) -> float:
    """Upper bound of one attempt's cost in USD at the pinned list price.  Prompt tokens are bounded by the number of
    characters (every tokenizer used here emits at most one token per character of ASCII text) plus overheads;
    completion tokens (reasoning included) by max_tokens."""
    lp = cfg.list_price
    if not lp:
        raise ValueError("paid runs need the pinned list price to reserve their maximum cost")
    chars = sum(len(m.get("content") or "") for m in msgs)
    ptok = chars + PER_MESSAGE_OVERHEAD * len(msgs) + PROMPT_TOKEN_OVERHEAD
    return RESERVATION_MARGIN * (ptok * lp["prompt"] + cfg.max_tokens * lp["completion"])


class BudgetLedger:
    """Append-only JSONL ledger with an exclusive lock, shared by every run of one paid phase.
    Lines: reserve {id, amount, run, model}; settle {id, cost, basis}; key {usage, limit, limit_remaining}
    (snapshots of the key, the first one is the baseline); adjust {amount, reason} (reconciliation with the key).
    The state is updated incrementally from the bytes appended since the last read (by any process)."""

    def __init__(self, path, cap_usd: float, read_only: bool = False):
        cap = float(cap_usd) if cap_usd is not None else float("nan")
        if not read_only and not (math.isfinite(cap) and cap > 0):
            raise ValueError(f"the spending cap must be a finite positive number, got {cap_usd!r}")
        self.path, self.cap = Path(path), cap
        self._lock_p = self.path.with_suffix(self.path.suffix + ".lock")
        self._init_state()
        if read_only:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lf = self._locked()
        try:
            self.path.touch(exist_ok=True)
            _drop_partial_tail(self.path)            # a line cut by a crash would corrupt the next append
            first = _read_jsonl(self.path)[:1]
            if not first:                            # the cap is part of the ledger: every process must use the same one
                _append(self.path, {"op": "init", "cap_usd": cap, "utc": _now()})
            elif first[0].get("op") != "init" or float(first[0]["cap_usd"]) != cap:
                raise ValueError(f"ledger {self.path} was created with cap {first[0].get('cap_usd')!r}; refusing cap {cap}")
        finally:
            self._unlock(lf)

    def _init_state(self):
        self._off = 0
        self._res, self._settled, self._keys = {}, {}, []
        self._adjust, self._exceeded, self._spent_settled, self._pending_sum = 0.0, 0, 0.0, 0.0
        self._by_model: dict[str, float] = {}
        self._bases: dict[str, int] = {}

    def _locked(self):
        lf = open(self._lock_p, "w")
        fcntl.flock(lf, fcntl.LOCK_EX)
        return lf

    @staticmethod
    def _unlock(lf):
        fcntl.flock(lf, fcntl.LOCK_UN)
        lf.close()

    def _apply(self, l: dict) -> None:
        op = l["op"]
        if op == "init":
            self.cap_recorded = float(l["cap_usd"])
        elif op == "reserve":
            self._res[l["id"]] = l
            self._pending_sum += float(l["amount"])
        elif op == "settle":
            if l["id"] in self._settled:          # never written by settle(); tolerated (first settlement wins)
                return
            self._settled[l["id"]] = l
            r = self._res.get(l["id"])
            if r is not None:
                self._pending_sum -= float(r["amount"])
            c = float(l["cost"])
            self._spent_settled += c
            m = (r or {}).get("model", "?")
            self._by_model[m] = self._by_model.get(m, 0.0) + c
            self._exceeded += int(bool(l.get("exceeded_reservation")))
            self._bases[l["basis"]] = self._bases.get(l["basis"], 0) + 1
        elif op == "adjust":
            self._adjust += float(l["amount"])
        elif op == "key":
            self._keys.append(l)

    def _refresh(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, "rb") as f:
            f.seek(self._off)
            data = f.read()
        end = data.rfind(b"\n")
        if end < 0:
            return
        for line in data[: end + 1].decode().split("\n"):
            if line.strip():
                self._apply(json.loads(line))
        self._off += end + 1

    def _lines(self) -> list[dict]:
        return _read_jsonl(self.path)

    def state(self) -> dict:
        self._refresh()
        pending = {k: v for k, v in self._res.items() if k not in self._settled}
        return {"cap_usd": getattr(self, "cap_recorded", self.cap), "spent_usd": self._spent_settled + self._adjust, "pending_usd": max(self._pending_sum, 0.0),
                "pending": pending, "adjust_usd": self._adjust, "attempts": len(self._res), "by_model": dict(self._by_model),
                "key_baseline": self._keys[0] if self._keys else None, "key_last": self._keys[-1] if self._keys else None,
                "exceeded_reservations": self._exceeded, "settle_bases": dict(self._bases)}

    def reserve(self, amount: float, run: str, model: str) -> str:
        lf = self._locked()
        try:
            st = self.state()
            if st["spent_usd"] + st["pending_usd"] + amount > self.cap + 1e-12:
                raise BudgetExhausted(f"spent {st['spent_usd']:.4f} + pending {st['pending_usd']:.4f} + this attempt's "
                                      f"maximum {amount:.4f} USD would exceed the cap {self.cap:.2f} USD")
            rid = f"{time.time_ns()}-{os.getpid()}"
            _append(self.path, {"op": "reserve", "id": rid, "amount": amount, "run": run, "model": model, "utc": _now()})
            return rid
        finally:
            self._unlock(lf)

    def settle(self, rid: str, cost: float | None, basis: str, reserved: float) -> float:
        """Idempotent: a reservation already settled (e.g. charged as stale by a restart) is not settled again; if the
        reported cost exceeds what was charged then, the difference is added as an adjustment.  A reported cost that is
        not a finite non-negative number is treated as unknown: the full reservation is charged."""
        try:
            cost = None if cost is None else float(cost)
        except (TypeError, ValueError):
            cost, basis = None, basis + "_unparseable_cost"
        if cost is not None and not (math.isfinite(cost) and cost >= 0):
            cost, basis = None, basis + "_invalid_cost"
        charged = reserved if cost is None else cost
        lf = self._locked()
        try:
            self._refresh()
            prev = self._settled.get(rid)
            if prev is not None:
                extra = charged - float(prev["cost"])
                if extra > 0:
                    _append(self.path, {"op": "adjust", "amount": extra, "reason": f"late settlement of {rid} above the charge",
                                        "utc": _now()})
                return max(extra, 0.0)
            _append(self.path, {"op": "settle", "id": rid, "cost": charged, "basis": basis, "reported_cost": cost,
                                "exceeded_reservation": cost is not None and float(cost) > reserved, "utc": _now()})
        finally:
            self._unlock(lf)
        return charged

    def charge_stale(self, run: str) -> int:
        """Reservations of `run` left pending by a crash are charged in full (the attempt may have been billed)."""
        lf = self._locked()
        try:
            stale = [(k, v) for k, v in self.state()["pending"].items() if v.get("run") == run]
            for k, v in stale:
                _append(self.path, {"op": "settle", "id": k, "cost": float(v["amount"]), "basis": "stale_reservation_charged",
                                    "reported_cost": None, "exceeded_reservation": False, "utc": _now()})
            return len(stale)
        finally:
            self._unlock(lf)

    def record_key(self, info: dict | None) -> dict:
        """Store a key snapshot; if the key's usage since the first snapshot exceeds the ledger's spend, record the
        difference as an adjustment (the ledger never under-counts what OpenRouter reports)."""
        lf = self._locked()
        try:
            if not info or info.get("usage") is None:
                return self.state()
            _append(self.path, {"op": "key", "usage": float(info["usage"]), "limit": info.get("limit"),
                                "limit_remaining": info.get("limit_remaining"), "utc": _now()})
            st = self.state()
            delta = float(info["usage"]) - float(st["key_baseline"]["usage"])
            # compare with spend + pending: a call already billed by OpenRouter but not yet settled here is pending
            if delta > st["spent_usd"] + st["pending_usd"] + 1e-9:
                _append(self.path, {"op": "adjust", "amount": delta - st["spent_usd"] - st["pending_usd"],
                                    "reason": "key usage since baseline exceeds the ledger spend + pending", "utc": _now()})
            return self.state()
        finally:
            self._unlock(lf)


class CallBudget:
    """Reservation hooks for the attempts of ONE logical call (the client may retry HTTP several times)."""

    def __init__(self, ledger: BudgetLedger, amount: float, run: str, model: str):
        self.ledger, self.amount, self.run, self.model = ledger, amount, run, model
        self.charged = []

    def reserve(self) -> str:
        return self.ledger.reserve(self.amount, self.run, self.model)

    def settle(self, rid: str, cost: float | None, basis: str) -> None:
        self.charged.append({"basis": basis, "charged": self.ledger.settle(rid, cost, basis, self.amount),
                             "reported": cost, "reserved": self.amount})


def key_info(key_env: str = "OPENROUTER_API_KEY", timeout: float = 30.0) -> dict | None:
    """Usage and limit of the API key (OpenRouter GET /api/v1/key; no model call, no charge).  The key itself is
    never returned or logged."""
    import requests
    key = os.environ.get(key_env)
    if not key:
        return None
    try:
        r = requests.get("https://openrouter.ai/api/v1/key", timeout=timeout, headers={"Authorization": f"Bearer {key}"})
        if r.status_code != 200:
            return {"error": f"HTTP {r.status_code}"}
        d = (r.json() or {}).get("data") or {}
        return {k: d.get(k) for k in ("usage", "limit", "limit_remaining", "is_free_tier", "limit_reset")}
    except Exception as e:                       # never let a bookkeeping call break a run
        return {"error": type(e).__name__}


# ---------------------------------------------------------------------- clients
class OpenRouterClient:
    url = "https://openrouter.ai/api/v1/chat/completions"
    retryable = (408, 429, 500, 502, 503, 504)

    def __init__(self, key_env: str = "OPENROUTER_API_KEY", timeout: float = 180.0, max_http_retries: int = 6):
        self.key_env, self.timeout, self.max_http_retries = key_env, timeout, max_http_retries
        self.label = "openrouter"

    def complete(self, model: str, messages: list[dict], temperature: float | None, max_tokens: int, extra: dict,
                 budget: "CallBudget | None" = None) -> dict:
        import requests
        key = os.environ.get(self.key_env)
        if not key:
            raise RuntimeError(f"environment variable {self.key_env} is not set")
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "usage": {"include": True}, **extra}
        if temperature is not None:              # some endpoints (e.g. openai/gpt-5.4) do not accept temperature
            body["temperature"] = temperature
        attempts = []
        for a in range(self.max_http_retries):
            t0 = time.time()
            wait = None
            rid = budget.reserve() if budget is not None else None     # raises BudgetExhausted BEFORE the request
            try:
                r = requests.post(self.url, json=body, timeout=self.timeout,
                                  headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
                lat = time.time() - t0
                attempts.append(r.status_code)
                if r.status_code == 200:
                    try:
                        j = r.json()
                        if not isinstance(j, dict):
                            raise ValueError("JSON body is not an object")
                    except ValueError:
                        if budget is not None:
                            budget.settle(rid, None, "http200_non_json_unknown_billing")
                        return {"transport_error": True, "error": "HTTP 200 with a non-JSON body", "http_status": 200,
                                "latency_s": lat, "http_attempts": attempts}
                    if j.get("error"):               # provider error delivered with HTTP 200
                        if budget is not None:
                            budget.settle(rid, (j.get("usage") or {}).get("cost"), "http200_provider_error")
                        return {"transport_error": True, "error": str(j["error"])[:500], "http_status": 200,
                                "latency_s": lat, "http_attempts": attempts}
                    usage = j.get("usage") if isinstance(j.get("usage"), dict) else {}
                    if budget is not None:
                        c = usage.get("cost")
                        budget.settle(rid, c, "reported" if c is not None else "no_reported_cost_reservation_charged")
                    chs = j.get("choices")
                    if not isinstance(chs, list):
                        return {"transport_error": True, "error": f"HTTP 200 with malformed choices: {str(j)[:300]}",
                                "http_status": 200, "latency_s": lat, "http_attempts": attempts, "usage": usage}
                    ch = chs[0] if chs and isinstance(chs[0], dict) else {}
                    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
                    out = {"text": msg.get("content"), "finish_reason": ch.get("finish_reason"),
                           "native_finish_reason": ch.get("native_finish_reason"), "reasoning": msg.get("reasoning"),
                           "reasoning_details": msg.get("reasoning_details"), "served_model": j.get("model"),
                           "provider": j.get("provider"), "usage": usage, "response_id": j.get("id"),
                           "latency_s": lat, "http_status": 200, "http_attempts": attempts}
                    if ch.get("finish_reason") == "error":
                        out.update(transport_error=True, error="finish_reason=error")
                    return out
                if budget is not None:
                    if r.status_code in MAYBE_BILLED_STATUSES:     # the provider may have produced and billed an answer
                        budget.settle(rid, None, f"http_{r.status_code}_unknown_billing_reservation_charged")
                    else:
                        budget.settle(rid, 0.0, f"http_{r.status_code}_error_not_billed")
                if r.status_code not in self.retryable:
                    return {"transport_error": True, "error": f"HTTP {r.status_code}: {r.text[:300]}", "http_status": r.status_code,
                            "latency_s": lat, "http_attempts": attempts}
                ra = r.headers.get("Retry-After", "")
                wait = float(ra) if ra.replace(".", "", 1).isdigit() else None
            except requests.RequestException as e:
                attempts.append(type(e).__name__)        # a timed-out request may still be billed by the provider
                if budget is not None:
                    budget.settle(rid, None, f"{type(e).__name__}_unknown_billing_reservation_charged")
            if a < self.max_http_retries - 1:
                time.sleep(min(60.0, wait if wait is not None else 2 ** a + np.random.rand()))
        return {"transport_error": True, "error": f"gave up after {self.max_http_retries} HTTP attempts", "http_attempts": attempts}


class MockClient:
    """TEST ONLY. Deterministic synthetic responses for the offline checks; never used for results.
    fail_steps: call numbers that return an invalid answer; error_steps: call numbers that return a transport error;
    served: overrides of served_model / provider / usage for the mismatch checks."""

    def __init__(self, mode: str = "equal", fail_steps: set | None = None, seed: int = 0, error_steps: set | None = None,
                 served: dict | None = None, cost: float | None = 0.0):
        self.cost = cost                                 # reported cost per call for the budget tests (None = unknown)
        self.mode, self.fail_steps, self.rng = mode, set(fail_steps or ()), np.random.default_rng(seed)
        self.error_steps, self.served = set(error_steps or ()), dict(served or {})
        self.label = "MOCK"
        self.calls = 0
        self.seen = []                                   # messages of every call (for the tests)

    def _out(self, text):
        return {"text": text, "finish_reason": "stop", "served_model": "MOCK", "provider": "MOCK", "usage": {},
                "latency_s": 0.0, **self.served}

    def complete(self, model, messages, temperature, max_tokens, extra, budget=None):
        rid = budget.reserve() if budget is not None else None
        self.calls += 1
        self.seen.append(messages)
        if budget is not None:
            budget.settle(rid, self.cost, "mock" if self.cost is not None else "mock_unknown_cost")
        if self.calls in self.error_steps:
            return {"transport_error": True, "error": "HTTP 402: insufficient credits (mock)", "http_status": 402}
        if "commit to ONE style" in messages[1]["content"]:
            if self.calls in self.fail_steps:
                return self._out("")
            return self._out('{"strategy": "Trend following"}')
        n_out = next(int(m_.group(1)) for m_ in (re.search(r"a list of (\d+) non-negative", x["content"]) for x in messages) if m_)
        if self.calls in self.fail_steps:
            return self._out('thinking {not json} {"weights": [0.5, 0.5]}')
        if self.mode == "first_row":
            w = np.zeros(n_out)
            w[0] = 1.0
        else:
            w = np.full(n_out, 1.0 / n_out) if self.mode == "equal" else self.rng.dirichlet(np.ones(n_out))
        return self._out("Here: " + json.dumps({"weights": [round(float(x), 6) for x in w]}))


# ---------------------------------------------------------------------- runner
def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


def _read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    lines = p.read_text().split("\n")
    out = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if all(not x.strip() for x in lines[i + 1:]):   # last line cut by a crash: ignored and truncated below
                break
            raise RuntimeError(f"corrupt line {i + 1} in {p}")
    return out


def _drop_partial_tail(p: Path) -> None:
    """Remove a trailing line without newline (written by a crash) so the next append starts clean."""
    if not p.exists():
        return
    b = p.read_bytes()
    if b and not b.endswith(b"\n"):
        p.write_bytes(b[: b.rfind(b"\n") + 1])


def _append(p: Path, obj: dict) -> None:
    with p.open("a") as f:
        f.write(json.dumps(obj, default=float) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def cost_ratio(cfg: LLMConfig, usage: dict | None) -> float | None:
    """Reported cost / cost at the pinned endpoint's list price (None if either is unavailable)."""
    if not cfg.list_price or not usage or usage.get("cost") in (None, 0):
        return None
    p, c = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    lp = cfg.list_price
    exp = (p - cached) * lp["prompt"] + cached * lp.get("cache_read", lp["prompt"]) + c * lp["completion"]
    return float(usage["cost"]) / exp if exp > 0 else None


def check_served(cfg: LLMConfig, res: dict) -> str | None:
    """None if the response came from the pinned model, provider and price tier; otherwise the reason."""
    if cfg.accepted_models:
        served = res.get("served_model") or ""
        if not any(served == m or re.fullmatch(re.escape(m) + r"-\d{8}", served) for m in cfg.accepted_models):
            return f"served model {served!r} not in {cfg.accepted_models}"
    if cfg.expected_provider is not None and res.get("provider") != cfg.expected_provider:
        return f"provider {res.get('provider')!r} differs from the pin {cfg.expected_provider!r}"
    r = cost_ratio(cfg, res.get("usage"))
    if r is not None and not (COST_RATIO_BOUNDS[0] <= r <= COST_RATIO_BOUNDS[1]):
        return f"reported cost is {r:.2f}x the pinned endpoint's list price (another tier?)"
    return None


def run_llm_episode(ep: Episode, client, cfg: LLMConfig, run_dir: Path, run_meta: dict | None = None,
                    max_steps: int | None = None, ledger: BudgetLedger | None = None, key_check=None) -> dict:
    """Run (or resume) one episode.  Files in run_dir:
       manifest.json  identity, status and session history;  calls.jsonl  every API call;
       decisions.jsonl  one line per executed step;  .lock  held exclusively while running.
       Resume replays the logged executed targets through the engine (no API call), checks
       the observation hash of every replayed step, and continues from the first missing
       step; a valid response obtained before a crash is reused, never re-requested, and an
       interrupted retry sequence continues from its last logged attempt.
       ledger: spending ledger (paid runs); every HTTP attempt reserves its maximum cost first and the run stops
       ("stopped_budget") before an attempt that could exceed the cap.  key_check: callable returning the key's
       usage snapshot, recorded at the start, every 50 calls and at the end."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_f = open(run_dir / ".lock", "w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_f.close()
        raise RuntimeError(f"{run_dir} is in use by another process")
    try:
        return _run_locked(ep, client, cfg, run_dir, run_meta or {}, max_steps, ledger, key_check)
    except Exception as e:
        man_p = run_dir / "manifest.json"
        if man_p.exists():                 # never leave a dead run looking like a running one
            man = json.loads(man_p.read_text())
            if man.get("status") == "running":
                man["status"] = "aborted"
                man["abort_reason"] = f"{type(e).__name__}: {str(e)[:300]}"
                man_p.write_text(json.dumps(man, indent=2, default=str))
        raise
    finally:
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()


def _run_locked(ep, client, cfg, run_dir, run_meta, max_steps, ledger=None, key_check=None):
    man_p, calls_p, dec_p = run_dir / "manifest.json", run_dir / "calls.jsonl", run_dir / "decisions.jsonl"
    labels = labels_for(ep.tickers, cfg.condition, cfg.pseudonym_seed)
    order = row_order(ep.n, cfg.row_order_seed)
    shown = [labels[i] for i in order]
    identity = {"config": cfg.to_dict(), "client": getattr(client, "label", "?"), "labels": labels, "row_order": order,
                "tickers": list(ep.tickers), "segment": [str(ep.dates[0].date()), str(ep.dates[-1].date())],
                "engine": asdict(ep.cfg), "data_sha256": ep.fs.market.source_sha256,
                "protocol": run_meta.get("protocol"), "mock": bool(run_meta.get("mock", False))}
    identity = json.loads(json.dumps(identity, default=str))
    env = run_meta.get("env") or {}
    session = {"utc": _now(), "code_rev": env.get("code_rev"), "code_tree": env.get("code_tree"), "env": env}
    if man_p.exists():
        manifest = json.loads(man_p.read_text())
        if manifest.get("identity") != identity:
            raise RuntimeError("run_dir holds a different configuration; refusing to mix")
        manifest["sessions"] = manifest.get("sessions", []) + [session]
    else:
        manifest = {"identity": identity, "run_meta": {k: v for k, v in run_meta.items() if k != "env"}, "sessions": [session]}
    manifest["status"] = "running"
    manifest.pop("abort_reason", None)
    if "stop_reason" in manifest:                 # keep the history, not a stale reason
        manifest.setdefault("budget_events", []).append({"utc": _now(), "previous_stop_reason": manifest.pop("stop_reason")})

    def save():
        tmp = man_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2, default=str))
        tmp.replace(man_p)

    save()
    for p in (calls_p, dec_p):
        _drop_partial_tail(p)
    n_api = [0]

    def snapshot():
        if ledger is not None and key_check is not None:
            st = ledger.record_key(key_check())
            manifest["budget_last"] = {k: st[k] for k in ("cap_usd", "spent_usd", "pending_usd", "adjust_usd", "attempts")}

    if ledger is not None:
        stale = ledger.charge_stale(str(run_dir.resolve()))
        if stale:
            manifest.setdefault("budget_events", []).append({"utc": _now(), "stale_reservations_charged": stale})
        snapshot()
        save()

    def call(kind, step, msgs):
        """One API request; transport or provenance failures abort the run (logged, not counted as an attempt).
        With a ledger, each HTTP attempt first reserves its maximum cost; an attempt that could exceed the cap is
        not sent and the run stops with status "stopped_budget" (resumable)."""
        budget = CallBudget(ledger, max_attempt_cost(cfg, msgs), str(run_dir.resolve()), cfg.model_id) if ledger is not None else None
        try:
            res = (client.complete(cfg.model_id, msgs, cfg.temperature, cfg.max_tokens, cfg.extra_params, budget=budget)
                   if budget is not None else client.complete(cfg.model_id, msgs, cfg.temperature, cfg.max_tokens, cfg.extra_params))
        except BudgetExhausted as e:
            manifest["status"] = "stopped_budget"
            manifest["stop_reason"] = f"{kind} step {step}: {e}"
            snapshot()
            save()
            raise
        if budget is not None:
            res["budget"] = {"reserved_per_attempt": budget.amount, "attempts": budget.charged}
            n_api[0] += 1
            if n_api[0] % 50 == 0:
                snapshot()
                save()
        why, bad_kind = (res.get("error"), "transport_error") if res.get("transport_error") else (check_served(cfg, res), "provider_mismatch")
        if not why and budget is not None and any(c["reported"] is not None and c["reported"] > c["reserved"] for c in budget.charged):
            why, bad_kind = "reported cost exceeded the reserved maximum for the attempt", "provider_mismatch"
        if why:
            _append(calls_p, {"kind": bad_kind, "for": kind, "step": step, "messages_sha": _sha(msgs),
                              "requested_model": cfg.model_id, **res, "reason": why, "utc": _now()})
            manifest["status"] = "aborted"
            manifest["abort_reason"] = f"{bad_kind} at step {step}: {why}"
            save()
            raise TransportError(manifest["abort_reason"])
        return res

    ep.reset()
    decisions = _read_jsonl(dec_p)
    calls = _read_jsonl(calls_p)
    for d in decisions:                         # replay with the exact input given live (not the executed vector,
        if d["obs_hash"] != ep.obs_hash():      # whose re-normalization can move the last bits)
            raise RuntimeError(f"replay mismatch at step {d['step']}")
        tgt = None if d["proposed_engine_order"] is None else np.asarray(d["proposed_engine_order"])
        rec = ep.step(tgt, proposed=d.get("proposed_engine_order"), meta={"replayed": True})
        if rec["executed"] != d["executed_target"]:
            raise RuntimeError(f"replay mismatch at step {d['step']}: executed vector differs from the log")
    n = ep.n

    strategy = None
    if cfg.strategy_stage:
        s_calls = [c for c in calls if c.get("kind") == "strategy"]
        ok = [c for c in s_calls if c.get("parsed")]
        if ok:
            strategy = ok[-1]["parsed"]
        elif len(s_calls) >= cfg.max_attempts:   # strategy fallback already taken: continue without a committed style
            manifest["strategy_fallback"] = True
            if not any(c.get("kind") == "strategy_fallback" for c in calls):
                _append(calls_p, {"kind": "strategy_fallback", "step": 0, "attempts": len(s_calls), "utc": _now()})
        elif ep.k != 0:
            raise RuntimeError("strategy missing but decisions exist")
        else:
            base = strategy_messages(cfg, state_table_text(ep, labels, order), n)
            if s_calls and s_calls[0]["messages_sha"] != _sha(base):
                raise RuntimeError("logged strategy prompt differs from the rebuilt prompt")
            msgs = base if not s_calls else correction_messages(base, s_calls[-1].get("text"), s_calls[-1]["parse_error"], RETRY_STRATEGY)
            a = len(s_calls)
            while strategy is None and a < cfg.max_attempts:
                res = call("strategy", 0, msgs)
                s, err = _safe_parse(parse_strategy, res.get("text"))
                _append(calls_p, {"kind": "strategy", "step": 0, "attempt": a, "messages": msgs, "messages_sha": _sha(msgs),
                                  "requested_model": cfg.model_id, **res, "cost_ratio": cost_ratio(cfg, res.get("usage")),
                                  "parsed": s, "parse_error": err, "utc": _now()})
                if s:
                    strategy = s
                else:
                    msgs = correction_messages(base, res.get("text"), err, RETRY_STRATEGY)
                a += 1
            if strategy is None:                 # pre-declared fallback: logged, the run continues with no committed style
                manifest["strategy_fallback"] = True
                _append(calls_p, {"kind": "strategy_fallback", "step": 0, "attempts": a, "utc": _now()})
                save()

    by_step: dict[int, list] = {}
    for c in calls:
        if c.get("kind") == "decision":
            by_step.setdefault(c["step"], []).append(c)
    steps_done = 0
    while not ep.done and (max_steps is None or steps_done < max_steps):
        k = ep.k
        base = decision_messages(cfg, state_table_text(ep, labels, order), n, shown, strategy)
        prior = by_step.get(k, [])
        if prior and prior[0]["messages_sha"] != _sha(base):
            raise RuntimeError(f"logged prompt for step {k} differs from the rebuilt prompt")
        w, used, attempt_ids = None, None, [c["call_id"] for c in prior]
        for c in prior:                        # reuse a valid response obtained before a crash
            if c.get("parsed") is not None:
                w, used = np.asarray(c["parsed"]), c["call_id"]
        msgs = base if (w is not None or not prior) else correction_messages(base, prior[-1].get("text"), prior[-1]["parse_error"], RETRY_WEIGHTS)
        a = len(prior)
        while w is None and a < cfg.max_attempts:
            res = call("decision", k, msgs)
            parsed, err = _safe_parse(parse_weights, res.get("text"), n + 1)
            if parsed is None and res.get("finish_reason") == "length":
                err = f"truncated at max_tokens ({err})"
            cid = f"{k}-{a}"
            _append(calls_p, {"kind": "decision", "step": k, "attempt": a, "call_id": cid, "messages": msgs,
                              "messages_sha": _sha(msgs), "requested_model": cfg.model_id, **res,
                              "cost_ratio": cost_ratio(cfg, res.get("usage")),
                              "parsed": None if parsed is None else parsed.tolist(), "parse_error": err, "utc": _now()})
            attempt_ids.append(cid)
            if parsed is not None:
                w, used = parsed, cid
            else:
                msgs = correction_messages(base, res.get("text"), err, RETRY_WEIGHTS)
            a += 1
        obs_hash = ep.obs_hash()
        if w is None:
            target, w_engine = None, None
        else:
            w_disp = w / w.sum()
            w_engine = np.empty(n + 1)
            w_engine[np.asarray(order)] = w_disp[:n]       # table row r is engine asset order[r]
            w_engine[n] = w_disp[n]
            target = w_engine
        fallback = w is None
        rec = ep.step(target, proposed=None if w_engine is None else w_engine.tolist(), meta={"fallback": fallback})
        _append(dec_p, {"step": k, "decision_date": rec["decision_date"], "execution_date": rec["execution_date"],
                        "obs_hash": obs_hash, "proposed_table_order": None if w is None else w.tolist(),
                        "proposed_engine_order": None if w_engine is None else w_engine.tolist(),
                        "executed_target": rec["executed"], "override": rec["override"], "fallback_no_trade": fallback,
                        "call_ids": attempt_ids, "call_used": used, "value_open_pre_trade": rec["value_open_pre_trade"],
                        "gross_traded_notional": rec["gross_traded_notional"], "cost": rec["cost"],
                        "value_close": rec["value_close"]})
        steps_done += 1
    ep.value_series().rename_axis("date").to_frame().to_csv(run_dir / "values.csv")   # written before "complete"
    manifest["status"] = "complete" if ep.done else "partial"
    snapshot()
    save()
    return manifest
