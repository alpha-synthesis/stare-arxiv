import json

import numpy as np
import pandas as pd
import pytest

from stare_r2 import engine as E
from stare_r2 import llm as L
from stare_r2.features import FeatureStore

from test_r2_checks import TEST_SEG, perturbed_after

D0 = pd.Timestamp(TEST_SEG[0])
LIST_PRICE = {"prompt": 2.5e-6, "completion": 1.5e-5, "cache_read": 2.5e-7}


def _first_messages(fs, tmp_path, tag, monkeypatch=None):
    c = L.MockClient(mode="equal")
    L.run_llm_episode(E.Episode(fs, *TEST_SEG), c, L.LLMConfig(model_id="M", condition="pseudonym"), tmp_path / tag, max_steps=1)
    return c.seen[0], c.seen[1]


def test_first_prompts_do_not_depend_on_any_later_day(fs, market, tmp_path):
    fs2 = FeatureStore(perturbed_after(market, D0, seed=4))
    s1, d1 = _first_messages(fs, tmp_path, "a")
    s2, d2 = _first_messages(fs2, tmp_path, "b")
    assert s1 == s2 and d1 == d2
    assert "Before trading starts" in s1[1]["content"] and "Choose target weights" in d1[1]["content"]


def test_first_prompt_harness_detects_the_old_next_day_summary(fs, market, tmp_path, monkeypatch):
    orig = L.state_table_text

    def leaky(ep, labels, order=None):
        idx = ep.close.mean(axis=1)
        r = idx[max(1, ep.k)] / idx[0] - 1.0
        return orig(ep, labels, order) + f"\nwin_rate: {float(r > 0):.1f}, max_drawdown: {min(r, 0.0):.6f}"
    monkeypatch.setattr(L, "state_table_text", leaky)
    fs2 = FeatureStore(perturbed_after(market, D0, seed=4))
    s1, d1 = _first_messages(fs, tmp_path, "a")
    s2, d2 = _first_messages(fs2, tmp_path, "b")
    assert s1 != s2 and d1 != d2


@pytest.mark.parametrize("cond", ["pseudonym", "ticker"])
def test_prompt_table_shows_all_169_numbers(fs, cond):
    cfg = L.LLMConfig(model_id="x", condition=cond)
    ep = E.Episode(fs, *TEST_SEG)
    ep.reset()
    lab = L.labels_for(ep.tickers, cond, cfg.pseudonym_seed)
    order = L.row_order(ep.n, cfg.row_order_seed)
    rng = np.random.default_rng(9)
    checked = 0
    while not ep.done:
        if ep.k in (0, 1, 2, 100, 250, 503):
            msgs = L.decision_messages(cfg, L.state_table_text(ep, lab, order), ep.n, [lab[i] for i in order], "risk_off")
            lines = msgs[1]["content"].split("Today's table:\n")[1].splitlines()
            assert lines[0] == "asset,norm_price,macd_rel,rsi,stoch_k,fr20,weight" and len(lines) == ep.n + 2
            rows = [l.split(",") for l in lines[1:-1]]
            assert sorted(r[0] for r in rows) == sorted(lab) and len(set(r[0] for r in rows)) == ep.n == 28
            obs = ep.observation()
            tab = np.array([[float(x) for x in r[1:]] for r in rows])[np.argsort(order)]
            feat = obs[: 5 * ep.n].reshape(5, ep.n).T
            tol = np.array([5e-5, 5e-6, 5e-5, 5e-5, 5e-5])
            assert np.all(np.abs(tab[:, :5] - feat) <= tol + 1e-12)
            assert np.all(np.abs(tab[:, 5] - obs[5 * ep.n: 6 * ep.n]) <= 5e-5 + 1e-12)
            cash = lines[-1].split(",")
            assert cash[0] == "CASH" and abs(float(cash[-1]) - obs[-1]) <= 5e-5 + 1e-12
            assert obs.size == 169
            checked += 1
        ep.step(rng.dirichlet(np.ones(ep.n + 1)))
    assert checked == 6
    if cond == "ticker":
        assert sorted(lab) == sorted(fs.market.tickers)


def test_drl_softmax_cannot_reach_zero_or_full_cash():
    from stare_r2.drl import KAPPA, softmax_weight_bounds
    hi, lo = softmax_weight_bounds(29)
    assert hi == pytest.approx(np.exp(6) / (np.exp(6) + 28)) and hi == pytest.approx(0.93510, abs=1e-5)
    a = -np.ones(29)
    a[-1] = 1.0
    assert E.softmax_weights(a, KAPPA)[-1] == pytest.approx(hi)
    a = np.ones(29)
    a[0] = -1.0
    assert E.softmax_weights(a, KAPPA)[0] == pytest.approx(lo)
    W = np.array([E.softmax_weights(x, KAPPA) for x in np.random.default_rng(0).uniform(-1, 1, (20000, 29))])
    assert W.min() > 0 and W.max() < hi + 1e-12


@pytest.mark.slow
def test_td3_training_noise_logged_kept_on_resume_and_eval_deterministic(fs, tmp_path, monkeypatch):
    from stable_baselines3.common.noise import NormalActionNoise
    from stare_r2 import drl
    hp = dict(drl.INHERITED_HP["td3"], buffer_size=5000)
    monkeypatch.setitem(drl.INHERITED_HP, "td3", hp)
    seg = ("2009-03-20", "2015-12-31")
    d = tmp_path / "td3"
    drl.train(fs, "td3", seed=1, timesteps=300, out_dir=d, train_seg=seg, checkpoint_every=150, device="cpu")
    from stable_baselines3 import TD3
    m = TD3.load(d / "model_final.zip", device="cpu")
    assert isinstance(m.action_noise, NormalActionNoise) and np.allclose(m.action_noise._sigma, 0.1)
    assert m.target_policy_noise == 0.2 and m.target_noise_clip == 0.5
    drl.train(fs, "td3", seed=1, timesteps=450, out_dir=d, train_seg=seg, checkpoint_every=150, device="cpu")
    log = [json.loads(x) for x in (d / "train_log.jsonl").read_text().splitlines()]
    assert [x["resumed_from"] for x in log] == [0, 300] and log[-1]["timesteps_done"] >= 450
    assert all(x["training_action_noise"]["sd"] == pytest.approx(0.1) for x in log)
    v = [np.array(drl.evaluate(fs, d / "model_final.zip", "td3", ("2019-01-02", "2019-03-29"), E.EngineConfig()).values) for _ in range(2)]
    assert np.array_equal(v[0], v[1])


def test_ddpg_noise_unchanged_and_a2c_ppo_have_none(fs):
    from stare_r2 import drl
    assert drl.TRAINING_ACTION_NOISE_SD == {"ddpg": 0.1, "td3": 0.1}
    env = drl.StareGymEnv(fs, "2015-06-01", "2015-12-31")
    for algo, sd in (("ddpg", 0.1), ("a2c", None)):
        m = drl.make_model(algo, env, seed=0, device="cpu")
        info = drl.action_noise_info(m)
        assert (info is None) if sd is None else info["sd"] == pytest.approx(sd)


def _paid_cfg(**kw):
    return L.LLMConfig(model_id="M", condition="pseudonym", max_tokens=4000, list_price=LIST_PRICE, **kw)


def test_reservation_bounds_the_attempt():
    cfg = _paid_cfg()
    msgs = [{"role": "system", "content": "x" * 1000}, {"role": "user", "content": "y" * 2000}]
    expect = 1.10 * ((3000 + 2 * 16 + 64) * 2.5e-6 + 4000 * 1.5e-5)
    assert L.max_attempt_cost(cfg, msgs) == pytest.approx(expect)


def test_budget_stops_before_an_attempt_that_could_exceed_the_cap_and_resumes(fs, tmp_path):
    cfg = _paid_cfg()
    ep = E.Episode(fs, *TEST_SEG)
    led_p = tmp_path / "ledger.jsonl"
    c = L.MockClient(mode="equal", cost=0.01)
    with pytest.raises(L.BudgetExhausted):
        L.run_llm_episode(ep, c, cfg, tmp_path / "run", ledger=L.BudgetLedger(led_p, 0.30), max_steps=100)
    st = L.BudgetLedger(led_p, 0.30).state()
    man = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert man["status"] == "stopped_budget" and "would exceed the cap" in man["stop_reason"]
    assert st["attempts"] == c.calls and st["pending_usd"] == 0 and st["spent_usd"] == pytest.approx(0.01 * c.calls)
    amount = L.max_attempt_cost(cfg, c.seen[-1])
    assert st["spent_usd"] + amount > 0.30 >= st["spent_usd"] - 0.01 + amount - 1e-9
    with pytest.raises(ValueError, match="created with cap"):
        L.BudgetLedger(led_p, 5.0)
    c2 = L.MockClient(mode="equal", cost=0.01)
    man = L.run_llm_episode(E.Episode(fs, *TEST_SEG), c2, cfg, tmp_path / "run", ledger=L.BudgetLedger(tmp_path / "l2.jsonl", 5.0), max_steps=5)
    assert man["status"] == "partial"
    dec = [json.loads(x) for x in (tmp_path / "run" / "decisions.jsonl").read_text().splitlines()]
    assert [d["step"] for d in dec] == list(range(len(dec))) and len(dec) == c.calls - 1 + 5


def test_unknown_cost_and_stale_reservations_are_charged_in_full(fs, tmp_path):
    cfg = _paid_cfg()
    led = L.BudgetLedger(tmp_path / "l.jsonl", 10.0)
    c = L.MockClient(mode="equal", cost=None)
    L.run_llm_episode(E.Episode(fs, *TEST_SEG), c, cfg, tmp_path / "run", ledger=led, max_steps=2)
    st = led.state()
    assert st["spent_usd"] == pytest.approx(sum(L.max_attempt_cost(cfg, m) for m in c.seen))
    rid = led.reserve(0.5, str((tmp_path / "run").resolve()), "M")
    assert led.state()["pending_usd"] == 0.5
    L.run_llm_episode(E.Episode(fs, *TEST_SEG), L.MockClient(cost=0.0), cfg, tmp_path / "run", ledger=led, max_steps=0)
    st2 = led.state()
    assert st2["pending_usd"] == 0 and st2["spent_usd"] == pytest.approx(st["spent_usd"] + 0.5) and rid not in st2["pending"]


def test_ledger_reconciles_with_the_key_usage(tmp_path):
    led = L.BudgetLedger(tmp_path / "l.jsonl", 10.0)
    led.record_key({"usage": 3.0, "limit": 47.0, "limit_remaining": 44.0})
    r = led.reserve(0.2, "r", "M")
    led.settle(r, 0.1, "reported", 0.2)
    st = led.record_key({"usage": 3.4, "limit": 47.0, "limit_remaining": 43.6})
    assert st["spent_usd"] == pytest.approx(0.4) and st["adjust_usd"] == pytest.approx(0.3)
    st = led.record_key({"usage": 3.2})
    assert st["spent_usd"] == pytest.approx(0.4)


def test_reported_cost_above_the_reservation_aborts(fs, tmp_path):
    cfg = _paid_cfg()
    c = L.MockClient(mode="equal", cost=1.0)
    with pytest.raises(L.TransportError, match="exceeded the reserved maximum"):
        L.run_llm_episode(E.Episode(fs, *TEST_SEG), c, cfg, tmp_path / "run", ledger=L.BudgetLedger(tmp_path / "l.jsonl", 10.0), max_steps=2)
    st = L.BudgetLedger(tmp_path / "l.jsonl", 10.0).state()
    assert st["exceeded_reservations"] == 1 and st["spent_usd"] == pytest.approx(1.0)


def test_paid_runs_are_limited_to_the_protocol_condition_and_need_a_ledger():
    from stare_r2 import protocol
    assert protocol.LLM_CONDITIONS == ["pseudonym"]
    assert protocol.LLM_MODELS["google/gemini-3-flash-preview"]["temperature"] == 1.0
    assert protocol.LLM_MODELS["openai/gpt-5.4"]["temperature"] is None
    src = open(protocol.__file__.replace("protocol.py", "cli.py")).read()
    assert "refusing a paid run in condition" in src and "refusing a paid run without --budget-ledger" in src
    assert "a spending ledger needs a protocol model with a pinned list price" in src


def test_pilot_amendments_double_only_the_truncating_models():
    from stare_r2 import protocol
    assert protocol.PROTOCOL_VERSION == "stare-r2-v6"
    mt = {k: v["max_tokens"] for k, v in protocol.LLM_MODELS.items()}
    assert mt == {"anthropic/claude-sonnet-4.6": 2400, "google/gemini-3-flash-preview": 8000,
                  "openai/gpt-5.4": 4000, "google/gemma-3-27b-it": 600}
    endpoint_limit = {"anthropic/claude-sonnet-4.6": 128000, "google/gemini-3-flash-preview": 65536}
    assert all(mt[k] <= v for k, v in endpoint_limit.items())
    other = {k: {kk: vv for kk, vv in v.items() if kk != "max_tokens"} for k, v in protocol.LLM_MODELS.items()}
    assert other["anthropic/claude-sonnet-4.6"]["temperature"] == 0.1 and other["google/gemini-3-flash-preview"]["temperature"] == 1.0
    assert other["google/gemini-3-flash-preview"]["reasoning"] == {"effort": "low"}


def test_contrast_engine_matches_v3_percentile_and_influence():
    from stare_r2 import analysis as A
    rng = np.random.default_rng(0)
    T = 504
    ref = 0.0004 + 0.01 * rng.standard_t(5, T)
    ag = np.array([0.8 * ref + 0.004 * rng.standard_normal(T) + 1e-4 for _ in range(10)])
    new, old = A.vs_reference(ag, ref, block=10, B=1000, seed=3), A.joint_bootstrap(ag, ref, block=10, B=1000, seed=3)
    assert new["theta"] == pytest.approx(old["theta"]) and new["ci95_percentile"] == pytest.approx(old["ci95"])
    assert new["p_percentile"] == pytest.approx(old["p_two_sided"]) and new["se_boot"] == pytest.approx(old["se"])
    big = 0.0005 + 0.01 * rng.standard_normal(400_000)
    srd = big.mean() / big.std()
    assert np.mean((A.sharpe_influence(big)[1] / np.sqrt(252)) ** 2) == pytest.approx(1 + srd ** 2 / 2, rel=0.01)
    xs = 0.0005 + 0.01 * rng.standard_normal((3000, T))
    sr_mc, psi_mc = A.sharpe_influence(xs)
    assert sr_mc.var() == pytest.approx(np.mean(psi_mc ** 2) / T, rel=0.08)


def test_seed_variance_correction_removes_the_double_count():
    from stare_r2 import analysis as A
    rng = np.random.default_rng(1)
    T = 504
    adj, raw, se_adj, sd_time, se_unc = [], [], [], [], []
    for k in range(20):
        ref = 0.0004 + 0.01 * rng.standard_t(5, T)
        ag = np.array([0.8 * ref + 0.004 * rng.standard_normal(T) for _ in range(10)])
        r = A.vs_reference(ag, ref, block=10, B=300, seed=k)
        adj.append(r["sd_seed_part_adj"] ** 2)
        raw.append(r["sd_seed_part_uncorrected"] ** 2)
        se_adj.append(r["se_adj"])
        sd_time.append(r["sd_time_component"])
        se_unc.append(r["se_uncorrected"])
    assert np.mean(adj) < 0.3 * np.mean(raw)
    assert np.mean(se_adj) == pytest.approx(np.mean(sd_time), rel=0.15) and np.mean(se_unc) > 1.15 * np.mean(se_adj)


def test_conventions_coherent_and_degenerate_cases():
    from stare_r2 import analysis as A
    rng = np.random.default_rng(2)
    T = 504
    for k in range(6):
        ref = 0.0004 + 0.01 * rng.standard_normal(T)
        ag = np.array([ref + 0.0008 * (k - 2) + 0.003 * rng.standard_normal(T) for _ in range(10)])
        r = A.vs_reference(ag, ref, block=8, B=1000, seed=k)
        for c in ("normal_boot", "stud_joint", "hac_normal", "stud_time"):
            lo, hi = r[f"ci95_{c}"]
            assert (r[f"p_{c}"] < 0.05) == (lo > 0 or hi < 0) or abs(r[f"p_{c}"] - 0.05) < 2e-3, (k, c)
    same = A.paired_difference(ag, ag, block=8, B=200)
    assert same["degenerate"] and all(same[f"p_{c}"] == 1.0 for c in A.CONVENTIONS)
    cash = A.vs_reference(np.zeros((10, T)), ref, block=8, B=300)
    assert np.isfinite([cash[f"p_{c}"] for c in A.CONVENTIONS]).all() and cash["theta"] == pytest.approx(-A.sharpe_rows(ref)[0])
    with pytest.raises(ValueError):
        A.vs_reference(np.full((2, T), 1e-3), ref, block=8, B=10)
    fam = A.family_difference([ag, 0.5 * ag], [ref[None], np.zeros((1, T))], block=8, B=200)
    assert fam["theta"] == pytest.approx(A.sharpe_rows(ag).mean() - 0.5 * A.sharpe_rows(ref)[0])


def test_cap_must_be_finite_positive_and_fixed(tmp_path):
    for bad in (float("nan"), float("inf"), 0.0, -1.0, None):
        with pytest.raises(ValueError):
            L.BudgetLedger(tmp_path / f"x{bad}.jsonl", bad)
    L.BudgetLedger(tmp_path / "l.jsonl", 1.0)
    with pytest.raises(ValueError, match="created with cap"):
        L.BudgetLedger(tmp_path / "l.jsonl", 100.0)
    assert L.BudgetLedger(tmp_path / "l.jsonl", None, read_only=True).state()["cap_usd"] == 1.0


def test_statuses_that_may_have_been_billed_are_charged(tmp_path, monkeypatch):
    import requests

    class R:
        def __init__(self, code):
            self.status_code, self.headers, self.text = code, {}, "err"
    codes = iter([429, 503, 502, 524])
    monkeypatch.setattr(requests, "post", lambda *a, **k: R(next(codes)))
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    led = L.BudgetLedger(tmp_path / "l.jsonl", 10.0)
    cb = L.CallBudget(led, 0.07, "r", "M")
    out = L.OpenRouterClient(max_http_retries=4).complete("M", [{"role": "user", "content": "x"}], None, 10, {}, budget=cb)
    assert out["transport_error"] and [c["charged"] for c in cb.charged] == [0.0, 0.0, 0.07, 0.07]


def test_reconciliation_counts_pending_and_settlement_is_idempotent(tmp_path):
    led = L.BudgetLedger(tmp_path / "l.jsonl", 10.0)
    led.record_key({"usage": 1.0})
    r = led.reserve(0.2, "r", "M")
    st = led.record_key({"usage": 1.1})
    assert st["adjust_usd"] == 0 and st["pending_usd"] == pytest.approx(0.2)
    assert led.charge_stale("r") == 1
    assert led.settle(r, 0.25, "reported", 0.2) == pytest.approx(0.05)
    st = led.state()
    assert st["spent_usd"] == pytest.approx(0.25) and st["pending_usd"] == 0


def test_studentized_interval_unbounded_not_nan_and_satterthwaite():
    from stare_r2 import analysis as A
    rng = np.random.default_rng(3)
    T = 504
    ref = 0.0004 + 0.01 * rng.standard_normal(T)
    off = np.array([0.8 * ref + 0.004 * rng.standard_normal(T) for _ in range(10)])
    on = off.copy()
    on[:, 100:115] = 0.0
    r = A.paired_difference(on, off, block=10, B=500)
    for c in ("stud_joint", "stud_time"):
        assert not np.isnan(r[f"ci95_{c}"]).any() and np.isfinite(r[f"p_{c}"])
    het = np.array([0.8 * ref + 0.004 * rng.standard_normal(T) + rng.normal(0, 4e-4) for _ in range(10)])
    h = A.vs_reference(het, ref, block=10, B=300)
    assert 9 <= h["df_satterthwaite"] < 1e6 and h["ci95_hac_satt"][1] - h["ci95_hac_satt"][0] > h["ci95_hac_normal"][1] - h["ci95_hac_normal"][0]
    near = A.vs_reference(off * (1 + 1e-12), off[:1] * (1 + 1e-12), block=10, B=50)
    assert set(A.CONVENTIONS) >= {"hac_satt"} and near["theta"] == pytest.approx(A.sharpe_rows(off).mean() - A.sharpe_rows(off[:1])[0])


@pytest.mark.slow
def test_resume_refuses_a_checkpoint_with_the_wrong_training_noise(fs, tmp_path, monkeypatch):
    from stare_r2 import drl
    hp = dict(drl.INHERITED_HP["td3"], buffer_size=5000)
    monkeypatch.setitem(drl.INHERITED_HP, "td3", hp)
    seg = ("2009-03-20", "2015-12-31")
    d = tmp_path / "td3"
    monkeypatch.setitem(drl.TRAINING_ACTION_NOISE_SD, "td3", 0.3)
    drl.train(fs, "td3", seed=1, timesteps=200, out_dir=d, train_seg=seg, checkpoint_every=100, device="cpu")
    monkeypatch.setitem(drl.TRAINING_ACTION_NOISE_SD, "td3", 0.1)
    with pytest.raises(RuntimeError, match="training action noise"):
        drl.train(fs, "td3", seed=1, timesteps=400, out_dir=d, train_seg=seg, checkpoint_every=100, device="cpu")


def test_invalid_reported_costs_are_charged_as_unknown(tmp_path):
    led = L.BudgetLedger(tmp_path / "l.jsonl", 1.0)
    for bad in (float("nan"), float("inf"), -10.0, "NaN", "abc"):
        r = led.reserve(0.1, "r", "M")
        assert led.settle(r, bad, "reported", 0.1) == pytest.approx(0.1)
    st = led.state()
    assert st["spent_usd"] == pytest.approx(0.5) and np.isfinite(st["spent_usd"])
    for _ in range(5):
        led.settle(led.reserve(0.1, "r", "M"), 0.1, "reported", 0.1)
    with pytest.raises(L.BudgetExhausted):
        led.reserve(0.1, "r", "M")
    assert L.BudgetLedger(tmp_path / "missing.jsonl", None, read_only=True).state()["spent_usd"] == 0
