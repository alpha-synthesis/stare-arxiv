"""Per-run health of STARE LLM runs (protocol stare-r2-v6): the pilot report and the batch status.

Reads only the run logs (<root>/<condition>/<model_slug>/run_<k>/{manifest.json, calls.jsonl, decisions.jsonl}) and
the spending ledger(s).
  python llm_report.py --root computation/resubmission/llm [--out FILE.md] [--pilot --ledger L.jsonl --phase-total-usd 50]
--pilot adds the spend/balance of the phase (ledger, fee included), the projection of the REMAINING runs of the
40-run matrix (central, conservative, cap-bound) and the stop-rule checks.  The projection is a cost estimate only:
it does not authorize any run.  No API call, no secret.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

N_DECISIONS = 504
N_CALLS = 505                   # 1 strategy call + 504 decisions
RETRY_MARGIN = 1.10
OPENROUTER_FEE = 0.055          # charged when credits are bought (OpenRouter pricing page, read 2026-11-11), not per request
RUNS_PER_MODEL = 10             # protocols stare-r2-v4/v5: pseudonym only, 10 runs per model (40 in total)
MAX_TOKENS = {"google_gemini-3-flash-preview": 8000, "openai_gpt-5.4": 4000, "anthropic_claude-sonnet-4.6": 2400,   # v6
              "google_gemma-3-27b-it": 600}


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text().split("\n"):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass                       # a line cut by a crash (the runner truncates it on resume)
    return out


def run_health(rd: Path) -> dict:
    man = json.loads((rd / "manifest.json").read_text())
    ident = man.get("identity", {})
    calls, dec = read_jsonl(rd / "calls.jsonl"), read_jsonl(rd / "decisions.jsonl")
    att = [c for c in calls if c.get("kind") in ("decision", "strategy")]
    dc = [c for c in calls if c.get("kind") == "decision"]
    bad = [c for c in calls if c.get("kind") in ("transport_error", "provider_mismatch")]
    use = [c.get("usage") or {} for c in att + bad]
    lat = np.array([c["latency_s"] for c in att if c.get("latency_s") is not None], float)
    ratios = [c["cost_ratio"] for c in dc if c.get("cost_ratio") is not None]
    utc = sorted(c["utc"] for c in calls if c.get("utc"))
    wall_h = (pd.Timestamp(utc[-1]) - pd.Timestamp(utc[0])).total_seconds() / 3600 if len(utc) > 1 else np.nan
    fb = float(np.mean([d["fallback_no_trade"] for d in dec])) if dec else np.nan
    trunc = float(np.mean([c.get("finish_reason") == "length" for c in dc])) if dc else np.nan
    return {
        "condition": rd.parent.parent.name, "model": rd.parent.name, "run": rd.name, "status": man.get("status"),
        "abort_reason": man.get("abort_reason"), "mock": bool(ident.get("mock")), "protocol": ident.get("protocol"),
        "code_trees": ";".join(sorted({str(s.get("code_tree")) for s in man.get("sessions", [])})),
        "sessions": len(man.get("sessions", [])), "decisions": len(dec), "fallback_rate": fb,
        "decision_attempts": len(dc), "retries": len(dc) - len({c["step"] for c in dc}),
        "parse_error_rate": float(np.mean([c.get("parse_error") is not None for c in dc])) if dc else np.nan,
        "truncation_rate": trunc, "transport_errors": sum(c["kind"] == "transport_error" for c in bad),
        "provider_mismatches": sum(c["kind"] == "provider_mismatch" for c in bad),
        "served_models": ";".join(sorted({str(c.get("served_model")) for c in att})),
        "providers": ";".join(sorted({str(c.get("provider")) for c in att})),
        "prompt_tokens": int(sum(u.get("prompt_tokens") or 0 for u in use)),
        "completion_tokens": int(sum(u.get("completion_tokens") or 0 for u in use)),
        "reasoning_tokens": int(sum((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for u in use)),
        "cost_usd": float(sum(u.get("cost") or 0 for u in use)),
        "cost_ratio_min": min(ratios) if ratios else np.nan, "cost_ratio_max": max(ratios) if ratios else np.nan,
        "latency_p50_s": float(np.median(lat)) if lat.size else np.nan,
        "latency_p95_s": float(np.quantile(lat, 0.95)) if lat.size else np.nan,
        "latency_max_s": float(lat.max()) if lat.size else np.nan, "wall_h": wall_h,
        "strategy_fallback": bool(man.get("strategy_fallback", False)),
        "calls_without_cost": sum(c.get("cost_ratio") is None for c in att),
        "calls_over_max_tokens": sum(((c.get("usage") or {}).get("completion_tokens") or 0) > MAX_TOKENS.get(rd.parent.name, 10 ** 9) for c in att),
        "reserved_per_attempt_max": max([((c.get("budget") or {}).get("reserved_per_attempt") or 0) for c in att] or [0]),
        "charged_usd": float(sum(x.get("charged") or 0 for c in att + bad for x in ((c.get("budget") or {}).get("attempts") or []))),
        "cost_per_decision_p50": float(np.median([(c.get("usage") or {}).get("cost") or 0 for c in dc])) if dc else np.nan,
        "cost_per_decision_p90": float(np.quantile([(c.get("usage") or {}).get("cost") or 0 for c in dc], 0.9)) if dc else np.nan,
        "reasoning_per_decision_p50": float(np.median([((c.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for c in dc])) if dc else np.nan,
        "stop_reason": man.get("stop_reason"),
        "flag_fallback_gt_2pct": bool(fb > 0.02) if dec else False,
        "flag_truncation_gt_1pct": bool(trunc > 0.01) if dc else False,
    }


def collect(root: Path) -> pd.DataFrame:
    rows = [run_health(rd) for rd in sorted(root.glob("*/*/run_*")) if (rd / "manifest.json").exists()]
    return pd.DataFrame(rows)


def ledger_state(paths: list[Path]) -> dict:
    import sys
    sys.path.insert(0, CODE)
    from stare_r2.llm import BudgetLedger
    out = {}
    for p in paths:
        st = BudgetLedger(p, None, read_only=True).state()
        out[str(p)] = {k: st[k] for k in ("spent_usd", "pending_usd", "adjust_usd", "attempts", "by_model", "key_baseline",
                                          "key_last", "exceeded_reservations", "settle_bases")}
        with open(p) as f:   # the first line of every ledger fixes its API cap
            out[str(p)]["cap_usd"] = float(json.loads(f.readline())["cap_usd"])
    return out


def pilot_checks(h: pd.DataFrame, valid_pilots: bool) -> pd.DataFrame:
    p = h[(h.condition == "pseudonym") & (h.run == "run_0")].copy()
    p["stop_incomplete"] = p.status != "complete"
    p["stop_fallback"] = p.flag_fallback_gt_2pct
    p["stop_truncation"] = p.flag_truncation_gt_1pct
    p["stop_provenance"] = ((p.provider_mismatches > 0) | p.served_models.str.contains("None") | p.providers.str.contains("None")
                            | (p.calls_without_cost > 0))
    p["stop_strategy_fallback"] = p.strategy_fallback
    p["stop_budget_bound"] = p.calls_over_max_tokens > 0
    remaining = RUNS_PER_MODEL - (1 if valid_pilots else 0)
    p["remaining_runs"] = remaining
    p["central_usd"] = p.cost_usd * remaining
    p["conservative_usd"] = p.cost_per_decision_p90 * N_CALLS * remaining * RETRY_MARGIN
    p["conservative_usd"] = np.maximum(p.conservative_usd, p.central_usd * RETRY_MARGIN)
    p["cap_bound_usd"] = p.reserved_per_attempt_max * N_CALLS * remaining
    p["wall_h_per_run"] = p.wall_h
    return p


CODE = "/home/diegoprado/Desktop/alpha-e/as-bench-stare-r2"


def main():
    global CODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--ledger", action="append", default=[], help="spending ledger(s) of the phase(s) to report")
    ap.add_argument("--phase-total-usd", type=float, default=50.0, help="authorized total of the phase, fees included")
    ap.add_argument("--pilots-invalid", action="store_true", help="project 40 runs (the pilots do not count as run 0)")
    ap.add_argument("--code", default=CODE)
    a = ap.parse_args()
    CODE = a.code
    h = collect(Path(a.root))
    if h.empty:
        print("no runs found")
        return
    cols = ["condition", "model", "run", "status", "decisions", "fallback_rate", "retries", "truncation_rate",
            "transport_errors", "provider_mismatches", "served_models", "providers", "prompt_tokens", "completion_tokens",
            "reasoning_tokens", "cost_usd", "charged_usd", "latency_p50_s", "latency_p95_s", "wall_h"]
    spend = h.groupby("model").cost_usd.sum()
    text = ["# LLM run health", "", h[cols].to_markdown(index=False, floatfmt=".4f"), "",
            f"- reported cost (usage.cost of the logged calls): US${h.cost_usd.sum():.4f}; per model: "
            + ", ".join(f"{m} US${c:.4f}" for m, c in spend.items()),
            f"- runs: {len(h)}; complete {int((h.status == 'complete').sum())}, aborted {int((h.status == 'aborted').sum())}, "
            f"stopped_budget {int((h.status == 'stopped_budget').sum())}, running or killed {int((h.status == 'running').sum())}, "
            f"partial {int((h.status == 'partial').sum())}; flagged for fallbacks > 2%: {int(h.flag_fallback_gt_2pct.sum())}", ""]
    led = ledger_state([Path(x) for x in a.ledger]) if a.ledger else {}
    for k, st in led.items():
        outlay = st["spent_usd"] * (1 + OPENROUTER_FEE)
        text += [f"## Ledger {Path(k).name}", "",
                 f"- charged API spend: US${st['spent_usd']:.4f} (pending reservations US${st['pending_usd']:.4f}; adjustments "
                 f"from the key usage US${st['adjust_usd']:.4f}); attempts reserved: {st['attempts']}; reported costs above the "
                 f"reservation: {st['exceeded_reservations']}",
                 f"- with the {OPENROUTER_FEE:.1%} credit-purchase fee: US${outlay:.4f}; ledger API cap US${st['cap_usd']:.2f} "
                 f"(US${st['cap_usd'] * (1 + OPENROUTER_FEE):.2f} with the fee), API headroom under the cap: "
                 f"US${st['cap_usd'] - st['spent_usd'] - st['pending_usd']:.4f}"
                 + (f"; balance of the US${a.phase_total_usd:.2f} authorized for the pilot phase: "
                    f"US${a.phase_total_usd - outlay:.4f}" if a.pilot else ""),
                 f"- per model: " + ", ".join(f"{m} US${c:.4f}" for m, c in st["by_model"].items()),
                 f"- settlement bases: {st['settle_bases']}",
                 f"- key snapshots: first {st['key_baseline']}, last {st['key_last']}", ""]
    if a.pilot:
        p = pilot_checks(h, not a.pilots_invalid)
        fee = 1 + OPENROUTER_FEE
        text += ["# Pilot checks and projection of the remaining runs (cost estimate only; no run is authorized by it)", "",
                 p[["model", "status", "cost_usd", "cost_per_decision_p50", "cost_per_decision_p90", "reasoning_per_decision_p50",
                    "wall_h_per_run", "remaining_runs", "central_usd", "conservative_usd", "cap_bound_usd", "stop_incomplete",
                    "stop_fallback", "stop_truncation", "stop_provenance", "stop_strategy_fallback", "stop_budget_bound"]]
                 .to_markdown(index=False, floatfmt=".4f"), "",
                 f"- remaining runs: {int(p.remaining_runs.sum())} ({'pilots count as run 0' if not a.pilots_invalid else 'pilots do not count'})",
                 f"- central: US${p.central_usd.sum():.2f} API, US${p.central_usd.sum() * fee:.2f} with the fee",
                 f"- conservative (p90 cost per decision x 505 calls x {RETRY_MARGIN}, at least central x {RETRY_MARGIN}): "
                 f"US${p.conservative_usd.sum():.2f} API, US${p.conservative_usd.sum() * fee:.2f} with the fee",
                 f"- cap-bound (every attempt at its reserved maximum, no retries): US${p.cap_bound_usd.sum():.2f} API, "
                 f"US${p.cap_bound_usd.sum() * fee:.2f} with the fee",
                 "- any stop flag: report to Diego and wait (protocol llm.pilot); the pilot's financial results are not used."]
        p.to_csv(Path(a.out).with_name(Path(a.out).stem + "_pilot.csv") if a.out else "pilot_checks.csv", index=False)
    out = "\n".join(text) + "\n"
    if a.out:
        Path(a.out).write_text(out)
        h.to_csv(Path(a.out).with_suffix(".csv"), index=False)
        if led:
            Path(a.out).with_name(Path(a.out).stem + "_ledger.json").write_text(json.dumps(led, indent=2, default=str))
    print(out)


if __name__ == "__main__":
    main()
