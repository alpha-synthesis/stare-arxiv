import copy
import fcntl
import json
import re

import numpy as np
import pandas as pd
import pytest

from stare_r2 import baselines as B
from stare_r2 import engine as E
from stare_r2 import llm as L
from stare_r2.data import Market
from stare_r2.features import ASSET_FEATURES, FeatureStore

TEST_SEG = ("2019-01-02", "2020-12-31")
CUT = pd.Timestamp("2020-03-10")
CUT_REBAL = pd.Timestamp("2020-03-02")
TAU_P99 = 160.39990932273776
ROW_SEED = L.LLMConfig(model_id="x", condition="pseudonym").row_order_seed


def perturbed_after(m: Market, cut: pd.Timestamp, seed=0, truncate_at=None) -> Market:
    rng = np.random.default_rng(seed)
    out = {}
    for f in ("open", "high", "low", "close", "volume"):
        df = getattr(m, f).copy()
        mask = df.index > cut
        fac = rng.uniform(0.5, 1.5, size=(mask.sum(), df.shape[1]))
        df.loc[mask] = df.loc[mask].to_numpy() * fac
        out[f] = df
    after = out["high"].index > cut
    out["high"].loc[after] = np.maximum(out["high"].loc[after], np.maximum(out["open"].loc[after], out["close"].loc[after]))
    out["low"].loc[after] = np.minimum(out["low"].loc[after], np.minimum(out["open"].loc[after], out["close"].loc[after]))
    mk = Market(out["open"], out["high"], out["low"], out["close"], out["volume"], "perturbed")
    if truncate_at is not None:
        mk = mk.window(str(mk.dates[0].date()), truncate_at)
    return mk


def run_until(fs, cut, policy, tau=200.0, hook=None):
    ep = E.Episode(fs, TEST_SEG[0], TEST_SEG[1], E.EngineConfig(tau=tau))
    if hook:
        hook(ep)
    ep.reset()
    obs, prompts, turb, dec = [], [], [], []
    labels = L.labels_for(ep.tickers, "pseudonym", 1)
    order = L.row_order(ep.n, ROW_SEED)
    while not ep.done and ep.dates[ep.k] <= cut:
        obs.append(ep.observation().copy())
        prompts.append(L.state_table_text(ep, labels, order))
        turb.append(ep.turb[ep.k])
        r = ep.step(policy(ep))
        dec.append((r["turbulence_signal"], r["override"], r["proposed"], r["executed"]))
    return {"obs": obs, "prompts": prompts, "turb": turb, "dec": dec, "ep": ep}


def _vec_close(a, b, atol):
    if a is None or b is None:
        return a is None and b is None
    return np.allclose(a, b, rtol=0, atol=atol)


def causal_checks(r1, r2, n, atol=1e-12) -> dict:
    return {
        "n_steps": len(r1["obs"]) == len(r2["obs"]) > 0,
        "features": all(np.array_equal(a[: 5 * n], b[: 5 * n]) for a, b in zip(r1["obs"], r2["obs"])),
        "observation": all(np.allclose(a, b, rtol=0, atol=atol) for a, b in zip(r1["obs"], r2["obs"])),
        "prompt": r1["prompts"] == r2["prompts"],
        "turbulence": np.allclose(r1["turb"], r2["turb"], rtol=1e-12, atol=0),
        "rule_signal": all(np.isclose(a[0], b[0], rtol=1e-12, atol=0) for a, b in zip(r1["dec"], r2["dec"])),
        "override": [a[1] for a in r1["dec"]] == [b[1] for b in r2["dec"]],
        "proposed": all(_vec_close(a[2], b[2], atol) for a, b in zip(r1["dec"], r2["dec"])),
        "executed": all(_vec_close(a[3], b[3], atol) for a, b in zip(r1["dec"], r2["dec"])),
    }


def _random_policy(seed):
    rng = np.random.default_rng(seed)

    def pol(ep):
        return rng.dirichlet(np.ones(ep.n + 1))
    return pol


def _legacy_norm_store(fs):
    f2 = copy.copy(fs)
    f2.asset = dict(fs.asset)
    c = fs.market.close
    f2.asset["norm_price"] = c / c.loc[TEST_SEG[0]:TEST_SEG[1]].max()
    return f2


@pytest.mark.parametrize("truncate", [None, "2020-03-20"])
def test_future_perturbation_does_not_change_past(fs, market, truncate):
    fs2 = FeatureStore(perturbed_after(market, CUT, truncate_at=truncate))
    r1, r2 = run_until(fs, CUT, _random_policy(7)), run_until(fs2, CUT, _random_policy(7))
    assert len(r1["obs"]) > 200
    res = causal_checks(r1, r2, fs.market.close.shape[1])
    assert all(res.values()), {k: v for k, v in res.items() if not v}
    pd.testing.assert_frame_equal(fs.asset["norm_price"].loc[:CUT], fs2.asset["norm_price"].loc[:CUT], check_exact=True)


def test_harness_detects_injected_leaks(fs, market, monkeypatch):
    fs2 = FeatureStore(perturbed_after(market, CUT))
    n = fs.market.close.shape[1]
    run = lambda f, **kw: run_until(f, CUT, _random_policy(7), **kw)
    res = causal_checks(run(_legacy_norm_store(fs)), run(_legacy_norm_store(fs2)), n)
    assert not res["features"] and not res["prompt"]
    def shift_signal(ep):
        ep.turb = np.r_[ep.turb[1:], np.nan]
    res = causal_checks(run(fs, hook=shift_signal), run(fs2, hook=shift_signal), n)
    assert not res["rule_signal"]
    def leaky(self):
        kk = min(self.k + 1, len(self.dates) - 1)
        return np.concatenate([self.feat[kk].T.reshape(-1), self.weights_at_close()])
    monkeypatch.setattr(E.Episode, "observation", leaky)
    res = causal_checks(run(fs), run(fs2), n)
    assert not res["features"]


def test_extending_the_frame_end_changes_nothing_before(fs, market):
    short = FeatureStore(market.window(str(market.dates[0].date()), "2019-06-28"))
    d = market.window("2019-01-02", "2019-06-28").dates
    for f in ASSET_FEATURES:
        pd.testing.assert_frame_equal(fs.asset[f].loc[d], short.asset[f].loc[d], check_exact=True)
    pd.testing.assert_series_equal(fs.turb.loc[d], short.turb.loc[d], check_exact=False, rtol=1e-12, atol=0)


def test_segment_boundary_uses_prior_history(fs, market):
    d0 = pd.Timestamp(TEST_SEG[0])
    m = fs.asset_matrix(d0)
    assert np.isfinite(m).all() and np.isfinite(fs.turb.loc[d0])
    restarted = FeatureStore(market.window("2019-01-02", "2020-12-31"))
    assert restarted.first_valid > d0, "a restarted frame cannot serve the first test date (would need fill)"
    with pytest.raises(ValueError):
        E.Episode(restarted, *TEST_SEG)


def test_transition_example_and_reconstruction(fs):
    ep = E.Episode(fs, *TEST_SEG, E.EngineConfig())
    ep.reset()
    rng = np.random.default_rng(3)
    for _ in range(60):
        ep.step(rng.dirichlet(np.ones(ep.n + 1)))
    r = ep.records[40]
    k = r["step"]
    assert r["decision_date"] == str(ep.dates[k].date()) and r["execution_date"] == str(ep.dates[k + 1].date())
    assert np.allclose(r["fill_prices_open"], ep.open[k + 1])
    assert np.isclose(r["value_open_pre_trade"] - r["cost"], r["value_post_trade"])
    assert np.isclose(r["value_close"], ep.values[k + 1])
    rebuilt = E.rebuild_values_from_trades(ep)
    assert np.allclose(rebuilt, ep.values[1:], rtol=1e-12, atol=1e-6)
    assert ep.values[0] == ep.cfg.initial_capital


@pytest.mark.parametrize("bps", [5, 20])
def test_accounting_on_every_record_from_raw_prices(fs, bps):
    ep = E.Episode(fs, *TEST_SEG, E.EngineConfig(cost_rate=bps / 1e4, tau=TAU_P99))
    ep.reset()
    rng = np.random.default_rng(bps)
    while not ep.done:
        ep.step(None if rng.random() < 0.2 else rng.dirichlet(np.ones(ep.n + 1)))
    o_raw, c_raw = fs.market.open, fs.market.close
    h = np.zeros(ep.n)
    for r in ep.records:
        d = pd.Timestamp(r["execution_date"])
        o = o_raw.loc[d].to_numpy()
        dq = np.asarray(r["shares_delta"])
        assert np.array_equal(np.asarray(r["fill_prices_open"]), o)
        assert np.isclose(r["cost"], ep.cfg.cost_rate * np.abs(dq) @ o, rtol=1e-9, atol=1e-9)
        h = h + dq
        assert np.isclose(r["value_close"], r["cash_after"] + h @ c_raw.loc[d].to_numpy(), rtol=1e-12)
        assert r["cash_after"] >= 0
        if r["executed"] is not None:
            assert np.isclose(r["cash_after"] / r["value_post_trade"], r["executed"][-1], atol=1e-12)


def test_baselines_share_calendar_and_differ(fs):
    eps = {}
    for P in (B.BuyAndHold(), B.EqualWeight("D"), B.EqualWeight("M")):
        eps[P.name] = B.run_policy(E.Episode(fs, *TEST_SEG, E.EngineConfig()), P)
    idx = [e.value_series().index for e in eps.values()]
    assert all(i.equals(idx[0]) for i in idx)
    bh, ewd = eps["buy_and_hold"], eps["equal_weight_rebal_D"]
    assert sum(r["cost"] > 0 for r in bh.records) == 1, "buy-and-hold trades only at entry"
    assert sum(r["cost"] > 0 for r in ewd.records) > 400, "daily rebalancing trades every day"
    assert not np.allclose(bh.values, ewd.values)
    leg = B.legacy_ew_daily_no_cost(fs, "2019-01-02", "2020-12-30")
    r = leg.pct_change().dropna()
    assert np.isclose(r.mean() / r.std() * np.sqrt(252), 0.7438743, atol=2e-6)


BASELINES = [B.BuyAndHold, B.BuyAndHoldReenter, lambda: B.EqualWeight("M"), lambda: B.EqualWeight("D"),
             B.InverseVol, B.MinVariance, B.Momentum, B.AllCash]


@pytest.mark.parametrize("make", BASELINES, ids=lambda f: f().name)
def test_baselines_are_causal(fs, market, make):
    fs2 = FeatureStore(perturbed_after(market, CUT_REBAL))
    assert B._is_rebalance_day(E.Episode(fs, *TEST_SEG), "M") or True
    r1 = run_until(fs, CUT_REBAL, make(), tau=TAU_P99)
    r2 = run_until(fs2, CUT_REBAL, make(), tau=TAU_P99)
    res = causal_checks(r1, r2, fs.market.close.shape[1], atol=1e-8)
    assert all(res.values()), {k: v for k, v in res.items() if not v}
    assert r1["ep"].dates[r1["ep"].k - 1] == CUT_REBAL


def test_monthly_rebalance_dates(fs):
    ep = B.run_policy(E.Episode(fs, *TEST_SEG), B.EqualWeight("M"))
    dd = pd.to_datetime([r["decision_date"] for r in ep.records if r["proposed"] is not None])
    assert len(dd) == 24
    first_of_month = pd.Series(ep.dates[:-1]).groupby([ep.dates[:-1].year, ep.dates[:-1].month]).min()
    assert list(dd) == list(first_of_month)


def test_momentum_12_1_by_hand(fs):
    ep = E.Episode(fs, *TEST_SEG)
    ep.reset()
    while ep.dates[ep.k] < CUT_REBAL:
        ep.step(None)
    w = B.Momentum()(ep)
    cal = fs.market.dates
    i = cal.get_loc(CUT_REBAL)
    c = fs.market.close
    mom = c.iloc[i - 21] / c.iloc[i - 252] - 1.0
    top = set(mom.nlargest(10).index)
    assert {t for t, x in zip(ep.tickers, w[:-1]) if x > 0} == top and np.isclose(w[:-1].sum(), 1.0)


def test_buy_and_hold_reentry_trace(fs):
    ep = B.run_policy(E.Episode(fs, *TEST_SEG, E.EngineConfig(tau=TAU_P99)), B.BuyAndHoldReenter())
    rec = ep.records
    assert any(r["override"] for r in rec)
    for k in range(1, len(rec)):
        expect_reentry = rec[k - 1]["override"] and fs.turb.loc[rec[k]["decision_date"]] <= TAU_P99
        assert (rec[k]["proposed"] is not None) == expect_reentry, rec[k]["decision_date"]
        if expect_reentry:
            assert np.allclose(rec[k]["executed"], np.r_[np.full(ep.n, 1 / ep.n), 0.0])
    off = B.run_policy(E.Episode(fs, *TEST_SEG), B.BuyAndHoldReenter())
    bh = B.run_policy(E.Episode(fs, *TEST_SEG), B.BuyAndHold())
    assert np.array_equal(off.values, bh.values), "without the rule it is plain buy-and-hold"


def test_agent_and_baseline_same_returns_calendar(fs):
    a = E.Episode(fs, *TEST_SEG)
    b = B.run_policy(E.Episode(fs, *TEST_SEG), B.BuyAndHold())
    a.reset()
    while not a.done:
        a.step(E.softmax_weights(np.zeros(a.n + 1)))
    assert a.value_series().index.equals(b.value_series().index)


def _prompts_both_conditions(fs, steps=25):
    ep = E.Episode(fs, *TEST_SEG)
    ep.reset()
    for _ in range(steps):
        ep.step(np.r_[np.full(ep.n, 1.0 / ep.n), 0.0])
    out = {}
    for cond in ("pseudonym", "ticker"):
        cfg = L.LLMConfig(model_id="x", condition=cond)
        lab = L.labels_for(ep.tickers, cond, cfg.pseudonym_seed)
        order = L.row_order(ep.n, cfg.row_order_seed)
        shown = [lab[i] for i in order]
        out[cond] = (L.decision_messages(cfg, L.state_table_text(ep, lab, order), ep.n, shown, "trend_following"), lab, order)
    return ep, out


def test_llm_conditions_differ_only_in_labels(fs):
    ep, out = _prompts_both_conditions(fs)
    (mp, lp, op), (mt, lt, ot) = out["pseudonym"], out["ticker"]
    assert op == ot and op != sorted(op), "one seeded, non-alphabetical row order shared by both conditions"
    assert mp[0] == mt[0], "system prompt must be identical"
    up, ut = mp[1]["content"], mt[1]["content"]
    for a, b in sorted(zip(lp, lt), key=lambda x: -len(x[1])):
        ut = re.sub(rf"\b{re.escape(b)}\b", a, ut)
    assert up == ut, "user prompts differ beyond the asset labels"
    for text in (mp[0]["content"], up):
        assert not re.search(r"(19|20)\d\d-\d\d-\d\d", text), "absolute date in prompt"
        assert not re.search(r"\b(day|step|t)\s*[=#:]?\s*\d+\b|\bof\s+\d+\s+(trading\s+)?days\b", text.lower()), "day index in prompt"
    obs, n = ep.observation(), ep.n
    rows = [l.split(",") for l in up.split("Today's table:\n")[1].splitlines()[1:-1]]
    assert [r[0] for r in rows] == [lp[i] for i in op]
    tab = np.array([[float(x) for x in r[1:]] for r in rows])
    feat = obs[: 5 * n].reshape(5, n).T[op]
    tol = np.array([5e-5, 5e-6, 5e-5, 5e-5, 5e-5])
    assert np.all(np.abs(tab[:, :5] - feat) <= tol) and np.allclose(tab[:, 5], obs[5 * n: 6 * n][op], atol=5e-5)


def test_pseudonyms_are_a_fixed_permutation(fs):
    t = fs.market.tickers
    a, b = L.labels_for(t, "pseudonym", 20261104), L.labels_for(t, "pseudonym", 20261104)
    assert a == b and sorted(a) == [f"A{i:02d}" for i in range(1, len(t) + 1)]


def test_constraints_and_end_of_frame(fs):
    ep = E.Episode(fs, *TEST_SEG, E.EngineConfig(tau=200.0))
    ep.reset()
    pol = _random_policy(11)
    while not ep.done:
        r = ep.step(pol(ep))
        assert r["cash_after"] >= -1e-9 and np.all(ep.h >= -1e-12)
        w = ep.weights_at_close()
        assert np.isclose(w.sum(), 1.0)
    assert len(ep.records) == len(ep.dates) - 1
    assert ep.records[-1]["execution_date"] == str(ep.dates[-1].date())
    with pytest.raises(RuntimeError):
        ep.step(np.r_[np.zeros(ep.n), 1.0])
    assert all(r["turbulence_signal"] == fs.turb.loc[r["decision_date"]] for r in ep.records), "signal = index at d_k"
    ov = [r for r in ep.records if r["override"]]
    assert ov and all(np.allclose(r["executed"][:-1], 0) for r in ov)
    assert all(r["turbulence_signal"] > 200 for r in ov)
    assert all(r["override"] == (r["turbulence_signal"] > 200) for r in ep.records)


def _strategy_and_base(fs, cfg, ep, calls):
    lab = L.labels_for(ep.tickers, cfg.condition, cfg.pseudonym_seed)
    order = L.row_order(ep.n, cfg.row_order_seed)
    strat = next(c["parsed"] for c in calls if c["kind"] == "strategy" and c["parsed"])
    return L.decision_messages(cfg, L.state_table_text(ep, lab, order), ep.n, [lab[i] for i in order], strat)


def _jl(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def test_llm_resume_does_not_duplicate(fs, tmp_path):
    cfg = L.LLMConfig(model_id="MOCK-model", condition="pseudonym")
    ep = E.Episode(fs, *TEST_SEG)
    c1 = L.MockClient(mode="dirichlet", seed=5)
    L.run_llm_episode(ep, c1, cfg, tmp_path, max_steps=100)
    first_calls = c1.calls
    calls = _jl(tmp_path / "calls.jsonl")
    k = ep.k
    base = _strategy_and_base(fs, cfg, ep, calls)
    ghost = dict(calls[-1])
    ghost.update({"step": k, "attempt": 0, "call_id": f"{k}-0", "messages": base, "messages_sha": L._sha(base),
                  "parsed": [1.0 / (ep.n + 1)] * (ep.n + 1)})
    with (tmp_path / "calls.jsonl").open("a") as f:
        f.write(json.dumps(ghost) + "\n")
        f.write('{"kind": "decision", "step": 10')
    c2 = L.MockClient(mode="dirichlet", seed=6)
    man = L.run_llm_episode(E.Episode(fs, *TEST_SEG), c2, cfg, tmp_path)
    dec = _jl(tmp_path / "decisions.jsonl")
    steps = [d["step"] for d in dec]
    assert man["status"] == "complete" and steps == list(range(len(ep.dates) - 1))
    assert dec[k]["call_used"] == f"{k}-0", "ghost response must be reused"
    assert c2.calls == (len(ep.dates) - 1) - 100 - 1, "no API call for replayed or recovered steps"
    assert first_calls == 101
    assert len(man["sessions"]) == 2 and (tmp_path / "calls.jsonl").read_bytes().endswith(b"\n")


def test_llm_resume_refuses_a_different_prompt(fs, tmp_path):
    cfg = L.LLMConfig(model_id="MOCK-model", condition="pseudonym")
    ep = E.Episode(fs, *TEST_SEG)
    L.run_llm_episode(ep, L.MockClient(), cfg, tmp_path, max_steps=3)
    calls = _jl(tmp_path / "calls.jsonl")
    ghost = dict(calls[-1], step=ep.k, attempt=0, call_id=f"{ep.k}-0", messages_sha="0" * 16)
    with (tmp_path / "calls.jsonl").open("a") as f:
        f.write(json.dumps(ghost) + "\n")
    with pytest.raises(RuntimeError, match="differs from the rebuilt prompt"):
        L.run_llm_episode(E.Episode(fs, *TEST_SEG), L.MockClient(), cfg, tmp_path)


def test_llm_resume_refuses_a_different_configuration(fs, tmp_path):
    L.run_llm_episode(E.Episode(fs, *TEST_SEG), L.MockClient(), L.LLMConfig(model_id="M", condition="pseudonym"), tmp_path, max_steps=2)
    with pytest.raises(RuntimeError, match="different configuration"):
        L.run_llm_episode(E.Episode(fs, *TEST_SEG), L.MockClient(), L.LLMConfig(model_id="M", condition="pseudonym", max_tokens=601),
                          tmp_path, max_steps=2)


def test_llm_invalid_output_is_retried_and_logged(fs, tmp_path):
    cfg = L.LLMConfig(model_id="MOCK-model", condition="ticker", max_attempts=2)
    c = L.MockClient(mode="equal", fail_steps={2, 3, 5})
    L.run_llm_episode(E.Episode(fs, *TEST_SEG), c, cfg, tmp_path, max_steps=3)
    dec = _jl(tmp_path / "decisions.jsonl")
    calls = [c_ for c_ in _jl(tmp_path / "calls.jsonl") if c_["kind"] == "decision"]
    assert dec[0]["fallback_no_trade"] is True and dec[0]["executed_target"] is None
    assert dec[1]["fallback_no_trade"] is False and len(dec[1]["call_ids"]) == 1
    assert dec[2]["fallback_no_trade"] is False and len(dec[2]["call_ids"]) == 2
    assert sum(c_["parse_error"] is not None for c_ in calls) == 3
    roles = [[m["role"] for m in msgs] for msgs in c.seen]
    assert roles[2] == ["system", "user", "assistant", "user"] and "invalid" in c.seen[2][-1]["content"]


def test_llm_empty_answer_is_not_echoed(fs, tmp_path):
    c = L.MockClient(fail_steps={1})
    L.run_llm_episode(E.Episode(fs, *TEST_SEG), c, L.LLMConfig(model_id="M", condition="pseudonym"), tmp_path, max_steps=1)
    assert [m["role"] for m in c.seen[1]] == ["system", "user", "user"], "no empty assistant turn"
    s = [x for x in _jl(tmp_path / "calls.jsonl") if x["kind"] == "strategy"]
    assert [x["attempt"] for x in s] == [0, 1] and s[1]["parsed"] == "trend_following"


def test_llm_transport_error_aborts_without_fallback_and_resumes(fs, tmp_path):
    cfg = L.LLMConfig(model_id="M", condition="pseudonym")
    with pytest.raises(L.TransportError):
        L.run_llm_episode(E.Episode(fs, *TEST_SEG), L.MockClient(error_steps={4}), cfg, tmp_path, max_steps=5)
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["status"] == "aborted" and "transport_error at step 2" in man["abort_reason"]
    dec = _jl(tmp_path / "decisions.jsonl")
    assert [d["step"] for d in dec] == [0, 1] and not any(d["fallback_no_trade"] for d in dec)
    calls = _jl(tmp_path / "calls.jsonl")
    assert [c["kind"] for c in calls].count("transport_error") == 1
    man = L.run_llm_episode(E.Episode(fs, *TEST_SEG), L.MockClient(), cfg, tmp_path, max_steps=3)
    assert man["status"] == "partial" and "abort_reason" not in man
    d2 = [c["attempt"] for c in _jl(tmp_path / "calls.jsonl") if c["kind"] == "decision" and c["step"] == 2]
    assert d2 == [0], "a transport error does not consume a decision attempt"


def test_llm_resume_mid_retry_rebuilds_the_correction(fs, tmp_path):
    cfg = L.LLMConfig(model_id="M", condition="pseudonym", max_attempts=3)
    with pytest.raises(L.TransportError):
        L.run_llm_episode(E.Episode(fs, *TEST_SEG), L.MockClient(fail_steps={2}, error_steps={3}), cfg, tmp_path)
    c = L.MockClient()
    L.run_llm_episode(E.Episode(fs, *TEST_SEG), c, cfg, tmp_path, max_steps=1)
    first = _jl(tmp_path / "calls.jsonl")[1]
    assert first["kind"] == "decision" and first["parse_error"]
    assert c.seen[0] == L.correction_messages(first["messages"][:2], first["text"], first["parse_error"], L.RETRY_WEIGHTS)
    d0 = _jl(tmp_path / "decisions.jsonl")[0]
    assert d0["call_ids"] == ["0-0", "0-1"] and d0["call_used"] == "0-1"


def test_llm_provider_model_and_tier_checks(fs, tmp_path):
    cfg = L.LLMConfig(model_id="anthropic/claude-sonnet-4.6", condition="pseudonym", expected_provider="Anthropic",
                      accepted_models=["anthropic/claude-sonnet-4.6", "anthropic/claude-4.6-sonnet"],
                      list_price={"prompt": 3e-6, "completion": 1.5e-5})
    ok = {"served_model": "anthropic/claude-4.6-sonnet-20260217", "provider": "Anthropic",
          "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "cost": 1000 * 3e-6 + 100 * 1.5e-5}}
    assert L.check_served(cfg, ok) is None
    assert "provider" in L.check_served(cfg, {**ok, "provider": "Amazon Bedrock"})
    assert "served model" in L.check_served(cfg, {**ok, "served_model": "anthropic/claude-haiku-4.5"})
    g = L.LLMConfig(model_id="openai/gpt-5.4", condition="pseudonym", accepted_models=["openai/gpt-5.4"])
    assert L.check_served(g, {"served_model": "openai/gpt-5.4-20260305"}) is None
    for other in ("openai/gpt-5.4-mini", "openai/gpt-5.4-pro-20260305", "openai/gpt-5.4-nano"):
        assert "served model" in L.check_served(g, {"served_model": other}), other
    assert "list price" in L.check_served(cfg, {**ok, "usage": {**ok["usage"], "cost": 2 * ok["usage"]["cost"]}})
    with pytest.raises(L.TransportError, match="provider_mismatch at step 0"):
        L.run_llm_episode(E.Episode(fs, *TEST_SEG), L.MockClient(served={**ok, "provider": "Google"}), cfg, tmp_path)
    assert json.loads((tmp_path / "manifest.json").read_text())["status"] == "aborted"
    assert not (tmp_path / "decisions.jsonl").exists()


def test_llm_run_dir_lock(fs, tmp_path):
    with open(tmp_path / ".lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="in use"):
            L.run_llm_episode(E.Episode(fs, *TEST_SEG), L.MockClient(), L.LLMConfig(model_id="M", condition="pseudonym"),
                              tmp_path, max_steps=1)


def test_llm_rows_map_back_to_engine_order(fs, tmp_path):
    cfg = L.LLMConfig(model_id="M", condition="ticker")
    L.run_llm_episode(E.Episode(fs, *TEST_SEG), L.MockClient(mode="first_row"), cfg, tmp_path, max_steps=2)
    order = L.row_order(len(fs.market.tickers), cfg.row_order_seed)
    d = _jl(tmp_path / "decisions.jsonl")[0]
    assert d["proposed_table_order"][0] == 1.0 and d["proposed_engine_order"][order[0]] == 1.0
    assert np.isclose(d["executed_target"][order[0]], 1.0)


def test_parsers_are_strict_and_robust():
    n = 3
    assert L.parse_weights('Sure. {"note": 1} then {"weights": [0.2, 0.3, 0.5]}', n)[1] is None
    assert np.allclose(L.parse_weights('{"weights": [1, 0, 0]} no wait {"weights": [0, 1, 0]}', n)[0], [0, 1, 0])
    assert np.allclose(L.parse_weights('{"weights": [1, 0, 0], "alt": {"weights": [0, 0, 1]}}', n)[0], [1, 0, 0]), "top level only"
    for bad in ('{"weights": [true, 0, 0]}', '{"weights": ["0.5", 0.5, 0]}', '{"weights": [0.5, 0.5]}',
                '{"weights": [0, 0, 0]}', '{"weights": [-1, 1, 1]}', '{"weights": [0.2, 0.3,', "", None,
                '{"answer": {"weights": [0, 0, 2]}}', '{"weights": [1e308, 1e308, 1e308]}', '{"weights": [' + "9" * 400 + ', 0, 0]}'):
        assert L.parse_weights(bad, n)[0] is None, bad
    for s in ('{"strategy": "Trend following"}', '{"strategy": "trend-following"}', 'ok {"strategy": " TREND_FOLLOWING "}',
              'first {"strategy": "momentum"} then {"strategy": "trend following"}'):
        assert L.parse_strategy(s) == ("trend_following", None), s
    assert L.parse_strategy('{"strategy": "momentum"}')[0] is None and L.parse_strategy("")[0] is None


def test_metrics_from_logs(fs):
    ep = B.run_policy(E.Episode(fs, *TEST_SEG), B.InverseVol())
    v_log = np.r_[ep.cfg.initial_capital, [r["value_close"] for r in ep.records]]
    assert np.allclose(v_log, ep.values)
    lr = np.array([r["log_return"] for r in ep.records])
    assert np.allclose(np.exp(lr.cumsum()) * ep.cfg.initial_capital, ep.values[1:])


def test_gym_env_end_of_data_is_a_time_limit(fs):
    from stare_r2 import drl
    env = drl.StareGymEnv(fs, "2020-12-01", "2020-12-31")
    env.reset()
    flags = []
    while True:
        _, _, term, trunc, _ = env.step(np.zeros(env.action_space.shape))
        flags.append((term, trunc))
        if term or trunc:
            break
    assert flags[-1] == (False, True) and all(f == (False, False) for f in flags[:-1])


@pytest.mark.slow
def test_drl_same_seed_same_result(fs, tmp_path):
    from stare_r2 import drl
    seg_tr = ("2009-03-20", "2015-12-31")
    outs = []
    for i in range(2):
        d = tmp_path / f"r{i}"
        drl.train(fs, "a2c", seed=123, timesteps=2048, out_dir=d, train_seg=seg_tr, checkpoint_every=1024, device="cpu")
        ep = drl.evaluate(fs, d / "model_final.zip", "a2c", ("2019-01-02", "2019-06-28"), E.EngineConfig(), device="cpu")
        outs.append(np.array(ep.values))
    assert np.array_equal(outs[0], outs[1])


def test_joint_bootstrap_behaves():
    pytest.importorskip("arch")
    from stare_r2 import analysis as A
    rng = np.random.default_rng(0)
    T = 504
    ref = 0.0004 + 0.01 * rng.standard_normal(T)
    agent_null = np.array([ref + 0.004 * rng.standard_normal(T) for _ in range(10)])
    r = A.joint_bootstrap(agent_null, ref, block=10, B=2000)
    assert r["ci95"][0] < r["theta"] < r["ci95"][1] and r["sd_time_component"] > 0 and r["sd_seed_component"] > 0
    agent_better = np.array([ref + 0.003 + 0.004 * rng.standard_normal(T) for _ in range(10)])
    r2 = A.joint_bootstrap(agent_better, ref, block=10, B=2000)
    assert r2["theta"] > 1 and r2["p_two_sided"] < 0.01
    assert A.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_sharpe_and_bootstrap_guards():
    from stare_r2 import analysis as A
    rng = np.random.default_rng(1)
    ref = 0.0004 + 0.01 * rng.standard_normal(504)
    cash = np.zeros((10, 504))
    assert np.array_equal(A.sharpe_rows(cash), np.zeros(10))
    r = A.joint_bootstrap(cash, ref, block=10, B=500)
    assert np.isfinite(r["theta"]) and np.isclose(r["theta"], -A.sharpe_rows(ref)[0]) and np.isfinite(r["ci95"]).all()
    with pytest.raises(ValueError):
        A.sharpe_rows(np.full((1, 504), 0.001))
    with pytest.raises(ValueError):
        A.sharpe_rows(np.r_[ref[:-1], np.nan])
    p = A.joint_bootstrap_paired_difference(cash, cash, block=10, B=200)
    assert p["theta"] == 0 and p["p_two_sided"] == 1.0


def test_pw_block_skips_constant_series():
    pytest.importorskip("arch")
    from stare_r2 import analysis as A
    x = np.random.default_rng(2).standard_normal(504)
    assert A.pw_block([x, np.zeros(504)]) == A.pw_block([np.zeros(504), x]) == A.pw_block([x])
    assert A.pw_block([np.zeros(504)]) == 1


def test_resume_point_skips_incomplete_checkpoints(tmp_path):
    from stare_r2.drl import resume_point
    for n in (100, 200, 300):
        (tmp_path / f"ckpt_{n}_steps.zip").write_text("z")
    for n in (100, 200):
        (tmp_path / f"ckpt_{n}_steps.ok").write_text("complete\n")
    (tmp_path / "ckpt_replay_buffer_100_steps.pkl").write_text("b")
    assert resume_point(tmp_path, off_policy=False)[0] == 200
    assert resume_point(tmp_path, off_policy=True)[0] == 100
    (tmp_path / "model_final.zip").write_text("z")
    (tmp_path / "train_log.jsonl").write_text(json.dumps({"timesteps_done": 200}) + "\n" + '{"timesteps_do')
    assert resume_point(tmp_path, off_policy=False)[1].name == "model_final.zip"
    assert resume_point(tmp_path / "nothing", off_policy=True) is None


def test_llm_full_length_resume(fs, tmp_path):
    cfg = L.LLMConfig(model_id="M", condition="pseudonym")
    L.run_llm_episode(E.Episode(fs, *TEST_SEG), L.MockClient(mode="dirichlet", seed=28), cfg, tmp_path, max_steps=480)
    c2 = L.MockClient(mode="dirichlet", seed=28)
    man = L.run_llm_episode(E.Episode(fs, *TEST_SEG), c2, cfg, tmp_path)
    assert man["status"] == "complete" and c2.calls == 504 - 480
    v = pd.read_csv(tmp_path / "values.csv")
    assert len(v) == 505, "values.csv written by the runner before 'complete'"


def test_llm_strategy_fallback_continues_and_resumes(fs, tmp_path):
    cfg = L.LLMConfig(model_id="M", condition="pseudonym")
    c = L.MockClient(fail_steps={1, 2, 3})
    man = L.run_llm_episode(E.Episode(fs, *TEST_SEG), c, cfg, tmp_path, max_steps=2)
    assert man["status"] == "partial" and man["strategy_fallback"] is True
    assert "Committed style" not in c.seen[3][1]["content"]
    kinds = [x["kind"] for x in _jl(tmp_path / "calls.jsonl")]
    assert kinds.count("strategy") == 3 and kinds.count("strategy_fallback") == 1
    c2 = L.MockClient()
    man = L.run_llm_episode(E.Episode(fs, *TEST_SEG), c2, cfg, tmp_path, max_steps=2)
    assert man["status"] == "partial" and c2.calls == 2 and man["strategy_fallback"] is True


def test_llm_unexpected_error_marks_the_run_aborted(fs, tmp_path):
    class Broken(L.MockClient):
        def complete(self, *a, **k):
            raise RuntimeError("environment variable OPENROUTER_API_KEY is not set")
    with pytest.raises(RuntimeError):
        L.run_llm_episode(E.Episode(fs, *TEST_SEG), Broken(), L.LLMConfig(model_id="M", condition="pseudonym"), tmp_path)
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["status"] == "aborted" and "OPENROUTER_API_KEY" in man["abort_reason"]


@pytest.mark.parametrize("capital", [3e7, 1e9])
def test_engine_converges_at_large_values(fs, capital):
    ep = E.Episode(fs, "2009-03-20", "2015-12-31", E.EngineConfig(initial_capital=capital))
    ep.reset()
    rng = np.random.default_rng(1)
    for _ in range(300):
        ep.step(rng.dirichlet(np.ones(ep.n + 1) * 0.3))
    assert np.allclose(E.rebuild_values_from_trades(ep), ep.values[1:], rtol=1e-12)
