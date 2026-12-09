"""Frozen, machine-readable protocol for STARE round 2 (written by `python -m stare_r2.protocol`).

Every value here is what the code uses; the manifest's sha256 is recorded with
every run.  Change the protocol only by bumping PROTOCOL_VERSION.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from .data import UNIVERSE_28, load_market
from .drl import INHERITED_HP, KAPPA, TRAINING_ACTION_NOISE_SD, TRAINING_ACTION_NOISE_SOURCE, softmax_weight_bounds
from .features import ASSET_FEATURES, NORM_WINDOW, TURB_WINDOW, FeatureStore

PROTOCOL_VERSION = "stare-r2-v6"   # v1-v5 superseded before any definitive agent run (v4, v5 only by their pilots); changes in REVISIONS
REVISIONS = {
    "stare-r2-v2": [
        "DRL: end of data returned as truncated (time limit), not terminated, so SB3 bootstraps the last value",
        "LLM: one seeded row order shared by both conditions (v1 listed rows in engine order); macd_rel printed with 5 decimals",
        "LLM: transport/provider failures abort and resume instead of becoming fallbacks; served model, provider and price tier checked per call",
        "inference: SR = 0 for a zero-variance (cash) series; non-finite statistics raise; exploratory analyses and run-health definitions fixed in advance",
        "pilot rule: settings may change only after the pilot, by a new protocol version, with run 0 re-requested",
    ],
    "stare-r2-v3": [
        "LLM resume replays the exact live input (v2 replayed the re-normalized executed vector, whose last bits could move "
        "and make a run unresumable) and asserts the executed vector",
        "engine fixed point: relative tolerance (4 ulps); v2's absolute 1e-9 could fail to converge above V = 2^23",
        "LLM: strategy stage falls back to no committed style after 3 invalid answers (logged, resumable); served model must "
        "equal the pinned id or the id plus a dated -YYYYMMDD suffix; top-level JSON objects only, same rule for weights and "
        "strategy; overflow-safe parsing; values.csv written before 'complete'; unexpected errors mark the run aborted; "
        "paid runs refused for models outside the protocol",
        "DRL: every training log line carries code tree, data hash and library versions; logged before buffers are deleted; "
        "off-policy agents refuse a silent CPU fallback; evaluations record the evaluated model's sha256",
    ],
    "stare-r2-v4": [
        "TD3: Gaussian action noise N(0, 0.1^2) per action dimension during training only (v3: none); evaluation "
        "deterministic; fixed before any v4 run, not tuned; distinct from target-policy smoothing",
        "Gemini 3 Flash: temperature 1.0, the vendor's recommended default for Gemini 3 (v3: 0.1)",
        "matrix of this stage: LLMs in the pseudonym condition only, 4 models x 10 runs = 40 (v3: 80 with the ticker "
        "condition); family H4 (ticker - pseudonym) removed from this stage; paid runs refused in any other condition",
        "paid LLM runs need a spending ledger: every HTTP attempt reserves its maximum cost before it is sent and the run "
        "stops before an attempt that could exceed the cap; the ledger is reconciled with the key's reported usage",
        "inference: one contrast engine (runs x time) with six conventions; the primary convention is fixed by the "
        "technical calibration (round3_frank/CALIBRATION.md); MDE reported as a single-test normal approximation, "
        "separate from the empirical power of the full Holm procedure",
        "descriptions corrected: the 28-asset universe is inherited from the submission and filtered by availability "
        "(it includes BAC, removed from the DJIA in 2013, and omits VZ, DWDP and WBA), not a point-in-time DJIA; "
        "the inherited hyperparameters were selected on the 2016-2018 validation segment; the DRL softmax mapping "
        "cannot reach zero weights or 100% cash",
    ],
    "stare-r2-v5": [
        "pre-declared pilot amendment (manifest llm.pilot), from the v4 pilot of 2026-11-11: Claude Sonnet 4.6 max_tokens "
        "600 -> 1200 (truncation 46% of decision calls: 425 of 923 ended with finish_reason length); Gemini 3 Flash "
        "max_tokens 4000 -> 8000 (truncation 10% of decision calls, 3 of 30, before a provider error aborted the run at "
        "step 27); GPT-5.4 (0 of 504) and Gemma 3 27B (0 of 3; aborted at step 3 by provider rate limiting) unchanged",
        "the four v4 pilot runs are kept as pilots (moved to pilots/stare-r2-v4/); run 0 of every model is re-requested "
        "under v5; the baselines are re-executed under the v5 tree; the pilot budget is cumulative (same ledger, same "
        "US$47.00 API cap); nothing else changes",
    ],
    "stare-r2-v6": [
        "pre-declared pilot amendment applied a second time (manifest llm.pilot; decided with Diego on 2026-11-11), from the "
        "v5 pilot, paused after 21 Claude decisions: Claude Sonnet 4.6 still truncated at max_tokens 1200 (2 of 19 decision "
        "calls in the first minutes) -> max_tokens 2400. The truncations are first attempts that write an analysis before "
        "the JSON; retries return the JSON alone (v4: all 425 truncations at attempt 0, final fallback 0%)",
        "the four v5 pilot runs (partial, paused) are kept as pilots (moved to pilots/stare-r2-v5/); run 0 of every model "
        "is re-requested under v6; baselines re-executed; the pilot budget stays cumulative (same ledger, US$47.00 API cap)",
    ],
}
# Inference convention used for the primary intervals and p-values (stare_r2.analysis.CONVENTIONS); fixed by the
# calibration of round3_frank before any v4 agent run.  The other conventions are reported as sensitivity analyses.
INFERENCE_PRIMARY = "stud_joint"      # pre-declared selection rule applied to the selection set (2026-11-11)
LLM_CONDITIONS = ["pseudonym"]          # paid conditions of this stage (the ticker condition stays implemented, unused)
SEGMENTS = {"train": ["2009-03-20", "2015-12-31"], "validation": ["2016-01-04", "2018-12-31"], "test": ["2019-01-02", "2020-12-31"]}
LLM_MODELS = {   # requested id -> pinned OpenRouter endpoint, request parameters and the provenance checks of every response
    # provider routing: a base slug never selects a service-tier endpoint (flex/priority/fast; OpenRouter provider-selection
    # docs, read 2026-11-05); list_price (USD/token, endpoints snapshot 2026-11-05) feeds the per-call tier check.
    # Gemini 3: temperature 1.0 = Google's recommended default ("setting it to less than 1.0 may lead to ... looping or
    # degraded performance", Vertex AI "Get started with Gemini 3", read 2026-11-11; round3_frank/sources/)
    "google/gemini-3-flash-preview": {"provider": {"order": ["google-ai-studio"], "allow_fallbacks": False},
                                      "temperature": 1.0, "max_tokens": 8000, "reasoning": {"effort": "low"},   # v5: 4000 -> 8000 (pilot rule)
                                      "expected_provider": "Google AI Studio", "accepted_models": ["google/gemini-3-flash-preview"],   # canonical: google/gemini-3-flash-preview-20251217
                                      "list_price": {"prompt": 5e-7, "completion": 3e-6, "cache_read": 5e-8}},
    "openai/gpt-5.4": {"provider": {"order": ["openai"], "allow_fallbacks": False},
                       "temperature": None, "max_tokens": 4000, "reasoning": {"effort": "low"},
                       "expected_provider": "OpenAI", "accepted_models": ["openai/gpt-5.4"],   # canonical: openai/gpt-5.4-20260305 (gpt-5.4-mini/-nano/-pro are rejected)
                       "list_price": {"prompt": 2.5e-6, "completion": 1.5e-5, "cache_read": 2.5e-7}},
    "anthropic/claude-sonnet-4.6": {"provider": {"order": ["anthropic"], "allow_fallbacks": False},
                                    "temperature": 0.1, "max_tokens": 2400, "reasoning": None,   # v5: 600 -> 1200, v6: 1200 -> 2400 (pilot rule)
                                    "expected_provider": "Anthropic",
                                    "accepted_models": ["anthropic/claude-sonnet-4.6", "anthropic/claude-4.6-sonnet"],
                                    "list_price": {"prompt": 3e-6, "completion": 1.5e-5, "cache_read": 3e-7}},
    "google/gemma-3-27b-it": {"provider": {"order": ["deepinfra/fp8"], "allow_fallbacks": False},
                              "temperature": 0.1, "max_tokens": 600, "reasoning": None,
                              "expected_provider": "DeepInfra", "accepted_models": ["google/gemma-3-27b-it"],
                              "list_price": {"prompt": 8e-8, "completion": 1.6e-7}},
}


def build(data_csv: str) -> dict:
    from .analysis import CONVENTIONS
    if INFERENCE_PRIMARY not in CONVENTIONS:
        raise SystemExit("INFERENCE_PRIMARY is not set: run the calibration before writing the manifest")
    m = load_market(Path(data_csv))
    fs = FeatureStore(m)
    tr = fs.turb.loc[SEGMENTS["train"][0]:SEGMENTS["train"][1]].dropna()
    taus = {f"train_p{q:g}": float(np.percentile(tr, q)) for q in (95, 99, 99.6, 99.9)}
    taus["legacy_200"] = 200.0
    return {
        "protocol_version": PROTOCOL_VERSION, "revisions": REVISIONS,
        "data": {"file": str(Path(data_csv).name), "sha256": m.source_sha256, "universe": UNIVERSE_28,
                 "universe_note": "fixed 28-asset universe inherited from the submission and filtered by data availability; NOT a "
                                  "point-in-time reconstruction of the DJIA. Against the DJIA on 2019-01-01 (30 members): it "
                                  "includes BAC (removed from the index on 2013-09-23) and omits VZ (a member), DWDP (replaced by "
                                  "DOW on 2019-04-02) and WBA (no longer served by Yahoo). RTX is the Yahoo history of UTX "
                                  "(Raytheon Technologies from 2020-04-03). Index changes inside the test window are not "
                                  "applied (DOW for DWDP 2019-04-02; AMGN, HON, CRM for XOM, PFE, RTX 2020-08-31). For training "
                                  "the membership is ex-post (UNH joined 2012, GS/V/NKE 2013, AAPL 2015).",
                 "djia_2019_01_01_not_in_universe": ["VZ", "DWDP", "WBA"], "in_universe_not_djia_2019_01_01": ["BAC"],
                 "corporate_actions": "spin-offs adjusted by Yahoo as split factors (RTX 2020-04-03, PFE 2020-11-17): total-return convention",
                 "calendar": "dates with complete positive OHLC for all 28 tickers", "first_date": str(m.dates[0].date()),
                 "last_date": str(m.dates[-1].date()), "adjustment": "Yahoo auto_adjust=True (OHLC split+dividend adjusted)"},
        "segments": SEGMENTS,
        "segment_use": {"validation": "no selection in this round (fixed inherited configurations, final models); but the "
                                      "inherited hyperparameters were selected in April 2026 by Optuna on the 2016-2018 "
                                      "validation Sharpe (old pipeline, tau 200, one seed per trial, 20,000 training steps "
                                      "per trial against 1,000,000 here), so the segment is not historically unused for selection",
                        "test": "2019-2020 was inspected by the authors before this design: not an unseen holdout; nothing is "
                                "pre-registered; the design is frozen before the new results"},
        "features": {"asset": ASSET_FEATURES, "norm_window": NORM_WINDOW, "turbulence_window": TURB_WINDOW,
                     "first_fully_valid_date": str(fs.first_valid.date()), "computed_on": "full continuous history"},
        "engine": {"initial_capital": 1_000_000.0, "cost_rate_main": 0.0005, "cost_rate_sensitivity": [0.001, 0.002],
                   "execution": "decide at close d_k, execute at open d_{k+1}, mark at close d_{k+1}",
                   "action": "target weights over 28 assets + CASH, long-only, fractional shares",
                   "liquidation_rule_main": "off"},
        "liquidation_rule_diagnostic": {"signal": "turbulence(d_k) = squared Mahalanobis distance of the d_k returns from the mean of the previous 252, pseudo-inverse covariance",
                                        "baselines_under_rule": "monthly baselines stay in cash after a liquidation until their next rebalance; "
                                                                "their rule-on results mix the rule with the rebalance calendar", "override": "executed target = 100% cash at open d_{k+1}",
                                        "taus": taus, "tau_source": f"percentiles of the index over the training segment ({len(tr)} days)"},
        "drl": {"algos": ["a2c", "ppo", "ddpg", "td3"], "seeds": list(range(10)), "timesteps": 1_000_000,
                "action_map": f"softmax({KAPPA} * a), a in [-1,1]^29", "reward": "log(V(d_{k+1})/V(d_k)) net of costs",
                "training_regime": "liquidation rule off", "hyperparameters": INHERITED_HP,
                "hyperparameter_status": "inherited fixed configurations (Optuna 2026-04-29, old observation); not re-tuned",
                "model_used_for_evaluation": "final model after training stops at >= 1M steps (A2C 1,000,192 and PPO 1,000,448 "
                                             "because of rollout length); no checkpoint selection; deterministic actions",
                "episode_end": "end of the training segment returned as truncated (time limit); the agent restarts at the segment start",
                "exploration": "Gaussian action noise during training only: DDPG sd 0.1 (inherited); TD3 sd 0.1 per action dimension "
                               "(v4 amendment, fixed before any v4 run, not tuned; the inherited vector had none). TD3 target-policy "
                               "smoothing unchanged (SB3 defaults 0.2 / clip 0.5). Evaluation deterministic. learning_starts = 100 "
                               "(SB3 default)",
                "training_action_noise_sd": TRAINING_ACTION_NOISE_SD, "training_action_noise_source": TRAINING_ACTION_NOISE_SOURCE,
                "action_space_note": "softmax(3a), a in [-1,1]^29: every weight is strictly positive; the largest reachable "
                                     f"weight is {softmax_weight_bounds(29)[0]:.4f} and the smallest {softmax_weight_bounds(29)[1]:.2e}, "
                                     "so DRL can hold neither 100% cash nor exactly 0% of an asset, while the LLMs and the "
                                     "baselines can. The families face different action sets; H2 compares these concrete systems",
                "resume": "a crashed seed resumes from its newest complete checkpoint; SB3 re-seeds on load, so a resumed run is "
                          "deterministic given its resume points but not bit-identical to an uninterrupted run; every resume is logged",
                "device": "CPU for a2c/ppo, CUDA for ddpg/td3 (train_meta.json must say cuda)", "checkpoint_every": 100_000},
        "llm": {"models": LLM_MODELS, "conditions": LLM_CONDITIONS, "main_condition": "pseudonym",
                "runs_per_model_condition": 10, "total_runs": 10 * len(LLM_MODELS) * len(LLM_CONDITIONS),
                "pseudonym_seed": 20261104, "row_order_seed": 20261105, "strategy_stage": True,
                "conditions_note": "this stage runs the pseudonym condition only (no absolute dates); the ticker condition is "
                                   "implemented but outside the stage. Pseudonyms and the absence of dates do not remove "
                                   "what the models may have memorized about 2019-2020",
                "max_attempts_per_decision": 3,
                "fallback": "no trade, logged; a run with fallback rate > 2% is flagged and KEPT in the main analysis; "
                            "sensitivity E2 excludes flagged runs",
                "strategy_fallback": "after 3 invalid strategy answers the run continues with no committed style (logged, "
                                     "flagged in the health table, kept; E2 also excludes these runs)",
                "served_model_rule": "exact pinned id, or the id followed by a dated -YYYYMMDD suffix",
                "price_tier_rule": "reported cost within 0.6-1.5x the pinned list price; a call with no reported cost is not "
                                   "aborted at run time but is a pilot stop flag",
                "pilot": "run 0 of each model, pseudonym condition, full test episode. Pre-declared amendments, allowed ONLY after the "
                         "pilot and only via a new protocol version: if a model's truncation rate (finish_reason length) > 1% of "
                         "decision calls, its max_tokens is doubled (up to the endpoint limit); if served model/provider/tier cannot "
                         "be pinned, the model is reported as unavailable (no substitute). An amendment is a new protocol version, hence "
                         "a new code tree: every pilot run is moved to pilots/ and kept as a pilot, run 0 of every model is "
                         "re-requested, and the baselines are re-executed under the new tree. The DRL batch starts only after the "
                         "pilot has been accepted, so it always runs under the final tree. Without amendments the pilot runs are "
                         "pseudonym run 0, unchanged",
                "batch": "after the batch starts no setting changes and no run is discarded or replaced; aborted runs resume",
                "cash_runs": "a run that stays in cash has SR 0 and counts like any other run",
                "temperature_note": "Gemini 3 Flash 1.0 (vendor default and recommendation); Claude Sonnet 4.6 and Gemma 3 0.1; "
                                    "GPT-5.4 does not accept temperature. Equal nominal temperatures do not imply equal "
                                    "sampling distributions across models",
                "spending_control": "every paid HTTP attempt reserves its maximum cost (prompt characters + overhead at the "
                                    "pinned prompt price + max_tokens at the completion price, x1.10) in a locked ledger; an "
                                    "attempt that could exceed the phase cap is not sent (run status stopped_budget, resumable); "
                                    "settled with the reported cost, the full reservation when unknown, 0 for HTTP error "
                                    "statuses that are refused before generation (400-403, 429, 503) and the full "
                                    "reservation for statuses after which an answer may have been billed (408, 500, 502, "
                                    "504, 520-524); the cap is written in the ledger and a different cap is refused; "
                                    "reconciled upward with the key's reported usage (against spend + pending)",
                "pilot_cap": "US$50 in total for the pilot phase including the 5.5% credit-purchase fee: API spend cap "
                             "US$47.00 (50 / 1.055 = 47.39, rounded down)",
                "information_note": "the LLM sees the 169 observation numbers rounded (macd_rel 5 decimals, others 4); DRL sees "
                                    "them at float32. The LLMs are told the objective is the Sharpe ratio and choose a style "
                                    "from a menu; DRL maximizes discounted log return. Same components, not the same "
                                    "precision, objective or optimization budget",
                "first_prompt": "the strategy prompt and the first decision prompt are built from the table at the close of "
                                "d_0 only; no summary statistic of later days exists in v4 (checked by a perturbation test "
                                "with a negative control that injects the old next-day summary)",
                "transport_failures": "HTTP/provider errors after client retries, or a served model/provider/price tier "
                                      "different from the pin: logged, run aborted and resumed later (never a fallback)",
                "dates_in_prompt": "none (no calendar date, no day index)",
                "row_order": "one seeded random order of the 28 assets, the same at every call (and in the ticker condition, "
                             "which is implemented but not run in this stage)",
                "state": "the 169 numbers of the DRL observation; macd_rel with 5 decimals, the others with 4"},
        "baselines": ["buy_and_hold (entry at first open, costs)", "buy_and_hold_reenter (rule diagnostic only: re-buys EW when the signal is back <= tau)", "equal_weight monthly (costs)", "equal_weight daily (costs)",
                      "inverse_vol 63d monthly", "min_variance Ledoit-Wolf 252d monthly", "momentum 12-1 top10 monthly", "all_cash",
                      "legacy EW daily no cost (audit reference only)"],
        "inference": {"primary_reference": "buy_and_hold", "statistic": "annualized Sharpe of daily simple returns, rf = 0",
                      "resampling": "every convention uses the same replicates: runs/seeds resampled with replacement within each "
                                    "agent (paired arms share the index) x ONE set of circular time blocks for all series "
                                    "(joint replicates), and time blocks alone with the runs fixed (time-only replicates); the "
                                    "analytic SE se_adj = corrected between-run part + Bartlett long-run variance of the averaged "
                                    "Sharpe influence series (stare_r2.analysis.contrast_bootstrap)",
                      "block": "one block length for all contrasts: the largest Politis-White (circular) estimate over buy-and-hold "
                               "and each agent's mean series, rounded up (constant series skipped); sensitivity E1 at {5,10,21,42,63}",
                      "sharpe_zero_variance": "SR = 0 for a series with zero variance and zero mean; any non-finite statistic stops the analysis",
                      "B": 10000, "multiplicity": "Holm within each declared family; no control across families; H1 is primary",
                      "families": {"H1": "each of the 8 agents (4 DRL, 4 LLM pseudonym) vs buy-and-hold (8 contrasts)",
                                   "H2": "mean of the 4 DRL theta minus mean of the 4 LLM theta (1 contrast; these 8 concrete systems)",
                                   "H3": "rule tau = train p99 minus rule off, same DRL models, paired (4 contrasts)"},
                      "primary_convention": INFERENCE_PRIMARY,
                      "conventions": "percentile (v3), normal_boot, stud_joint, hac_normal, stud_time, hac_satt "
                                     "(stare_r2.analysis.CONVENTIONS); the non-primary conventions are sensitivity analyses",
                      "calibration": "round3_frank/CALIBRATION.md: technical simulations only (GARCH-t factor and historical "
                                     "2009-2018 resampling), scenarios and selection rule fixed before running",
                      "calibration_result": "selection set (26 scenarios, R = 1000, B = 2000): eligible percentile, normal_boot, "
                                            "stud_joint (max rejection of theta = 0 <= 0.054); primary stud_joint (highest "
                                            "minimum coverage, 0.405). Limitation: every convention undercovers when theta != 0 "
                                            "and the contrast loads on the variance term of the Sharpe ratio (coverage 0.37-0.41 "
                                            "in G07, 0.57-0.79 in G04, G05, G09, G11; SE / Monte Carlo SD 0.29-0.70): the "
                                            "Politis-White block on return levels (median 2-3 days) misses the persistence of squared "
                                            "returns. Tests of theta = 0 keep their size; intervals away from zero are "
                                            "anti-conservative; E1 (fixed blocks) is the declared sensitivity. Confirmation set "
                                            "reported in CALIBRATION.md",
                      "mde": "mde80_normal = (z_0.975 + z_0.8) x se: a single-test normal approximation, not adjusted for Holm "
                             "and not a guaranteed bound; the empirical power of the full Holm procedure is reported "
                             "separately from the calibration",
                      "exploratory": {"E1": "H1 at fixed blocks 5, 10, 21, 42, 63",
                                      "E2": "H1 (LLM rows) and H2 without runs flagged for fallback rate > 2% or a strategy fallback",
                                      "E3": "each agent vs each other baseline (EW monthly/daily, inverse vol, min variance, momentum)",
                                      "E4": "DRL and buy-and-hold at 10 and 20 bps (theta vs buy-and-hold at the same cost)",
                                      "E5": "DRL vs buy-and-hold on the validation segment (5 bps, rule off)",
                                      "E6": "rule effect at tau p95, p99.6, p99.9 and legacy 200 (same models, paired)",
                                      "E7": "descriptive per agent and baseline: CAGR, max drawdown, annualized two-sided turnover "
                                            "(252 x mean traded notional / open value), annualized cost drag (252 x mean cost / open value)",
                                      "health": "per LLM run: status, decisions, fallback rate, parse-error and truncation rates per "
                                                "attempt, retries, transport errors, sessions, served models, providers, tokens, cost, latency"},
                      "not_reported": ["DSR_50", "PSR as probability of skill", "mean MinTRL"]},
    }


def main():
    data, out = sys.argv[1], Path(sys.argv[2])
    manifest = build(data)
    blob = json.dumps(manifest, indent=2, sort_keys=True)
    out.write_text(blob)
    print(out, hashlib.sha256(blob.encode()).hexdigest())


if __name__ == "__main__":
    main()
