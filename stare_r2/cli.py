"""Command line for STARE round 2.  Every command writes into an explicit output
directory, appends to a manifest, and refuses to overwrite a different config.

  python -m stare_r2.cli baselines   --data CSV --out DIR [--seg START END] [--cost-bps 5]
  python -m stare_r2.cli drl-train   --data CSV --out DIR --algo a2c --seed 0 --timesteps 1000000
  python -m stare_r2.cli drl-eval    --data CSV --model ZIP --algo a2c --out DIR --seg START END [--tau X|off]
  python -m stare_r2.cli llm-run     --data CSV --out DIR --model MODEL_ID --condition pseudonym --run-index 0
                                     --budget-ledger LEDGER.jsonl --budget-cap-usd X   (paid runs)
                                     [--max-tokens 600] [--extra-json '{...}'] [--mock] [--max-steps K]
  python -m stare_r2.cli prompt-preview --data CSV --condition pseudonym --steps 0 100
Segments (protocol): train 2009-03-20..2015-12-31, validation 2016-01-04..2018-12-31,
test 2019-01-02..2020-12-31.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import baselines as B
from .data import load_market
from .engine import EngineConfig, Episode
from .features import FeatureStore

SEGMENTS = {"train": ("2009-03-20", "2015-12-31"), "validation": ("2016-01-04", "2018-12-31"), "test": ("2019-01-02", "2020-12-31")}


def _code_rev() -> str:
    try:
        root = Path(__file__).resolve().parents[1]
        rev = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "stare_r2"], capture_output=True, text=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def _code_tree() -> str:
    """Git tree hash of stare_r2/ at HEAD (+dirty): identifies the code content independently of unrelated commits."""
    try:
        root = Path(__file__).resolve().parents[1]
        tree = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD:stare_r2"], capture_output=True, text=True).stdout.strip()
        return tree + ("+dirty" if _code_rev().endswith("+dirty") else "")
    except Exception:
        return "unknown"


def _env_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "code_rev": _code_rev(), "code_tree": _code_tree()}
    try:
        import torch, stable_baselines3
        info.update({"torch": torch.__version__, "sb3": stable_baselines3.__version__, "cuda": torch.cuda.is_available()})
    except Exception:
        pass
    return info


def write_episode(ep: Episode, out: Path, meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ep.value_series().rename_axis("date").to_frame().to_csv(out / "values.csv")
    with (out / "records.jsonl").open("w") as f:
        for r in ep.records:
            f.write(json.dumps(r, default=float) + "\n")
    (out / "meta.json").write_text(json.dumps({**meta, "env": _env_info(), "data_sha256": ep.fs.market.source_sha256,
                                               "engine": vars(ep.cfg), "segment": [str(ep.dates[0].date()), str(ep.dates[-1].date())]},
                                              indent=2, default=str))


def _tau(x: str | None):
    return None if x in (None, "off", "none") else float(x)


def main(argv=None):
    p = argparse.ArgumentParser(prog="stare_r2")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("baselines", "drl-train", "drl-eval", "llm-run", "prompt-preview"):
        s = sub.add_parser(name)
        s.add_argument("--data", required=True)
        s.add_argument("--cost-bps", type=float, default=5.0)
        s.add_argument("--tau", default="off")
        if name != "prompt-preview":
            s.add_argument("--out", required=True)
            s.add_argument("--allow-dirty", action="store_true",
                           help="TECHNICAL RUNS ONLY: accept uncommitted changes in stare_r2/ (never for definitive or paid runs)")
        if name in ("baselines", "drl-eval", "llm-run"):
            s.add_argument("--seg", nargs=2, default=list(SEGMENTS["test"]))
        if name in ("drl-train", "drl-eval"):
            s.add_argument("--algo", required=True, choices=["a2c", "ppo", "ddpg", "td3"])
            s.add_argument("--device", default=None)
        if name == "drl-train":
            s.add_argument("--seed", type=int, required=True)
            s.add_argument("--timesteps", type=int, required=True)
            s.add_argument("--checkpoint-every", type=int, default=100_000)
        if name == "drl-eval":
            s.add_argument("--model", required=True)
        if name in ("llm-run", "prompt-preview"):
            s.add_argument("--condition", required=True, choices=["pseudonym", "ticker"])
        if name == "llm-run":
            s.add_argument("--model", required=True)
            s.add_argument("--run-index", type=int, required=True)
            s.add_argument("--max-tokens", type=int, default=600)
            s.add_argument("--temperature", type=float, default=0.1)
            s.add_argument("--extra-json", default="{}")
            s.add_argument("--mock", action="store_true", help="TECHNICAL TEST ONLY: synthetic responses")
            s.add_argument("--max-steps", type=int, default=None)
            s.add_argument("--budget-ledger", default=None, help="spending ledger shared by the runs of one paid phase (required for paid runs)")
            s.add_argument("--budget-cap-usd", type=float, default=None, help="API spend cap of the phase, fees excluded (required for paid runs)")
        if name == "prompt-preview":
            s.add_argument("--steps", nargs="+", type=int, default=[0])
    a = p.parse_args(argv)
    if a.cmd != "prompt-preview":
        rev = _code_rev()
        clean = len(rev) == 40
        if a.cmd == "llm-run" and not a.mock and not clean:
            sys.exit(f"refusing a paid run from code revision {rev!r}: commit stare_r2/ first")
        if not clean and not (a.allow_dirty or (a.cmd == "llm-run" and a.mock)):
            sys.exit(f"refusing to write outputs from code revision {rev!r}; commit stare_r2/ or pass --allow-dirty for a technical run")
    fs = FeatureStore(load_market(Path(a.data)))
    cfg = EngineConfig(cost_rate=a.cost_bps / 1e4, tau=_tau(a.tau))

    if a.cmd == "baselines":
        out = Path(a.out)
        for P in (B.BuyAndHold(), B.BuyAndHoldReenter(), B.EqualWeight("M"), B.EqualWeight("D"), B.InverseVol(), B.MinVariance(), B.Momentum(), B.AllCash()):
            t0 = time.time()
            ep = B.run_policy(Episode(fs, *a.seg, cfg), P)
            write_episode(ep, out / P.name, {"policy": P.name, "wall_s": time.time() - t0})
            print(P.name, f"final={ep.values[-1] / 1e6:.4f}")
    elif a.cmd == "drl-train":
        from .drl import train
        info = train(fs, a.algo, a.seed, a.timesteps, Path(a.out), SEGMENTS["train"], a.checkpoint_every, a.device,
                     EngineConfig(cost_rate=a.cost_bps / 1e4, tau=None), provenance={"env": _env_info()})
        info["env"] = _env_info()
        (Path(a.out) / "train_meta.json").write_text(json.dumps(info, indent=2, default=str))
        print(json.dumps(info, default=str))
    elif a.cmd == "drl-eval":
        from .drl import evaluate
        t0 = time.time()
        ep = evaluate(fs, Path(a.model), a.algo, tuple(a.seg), cfg, device=a.device or "cpu")
        from .drl import _last_log_line
        import hashlib
        last = _last_log_line(Path(a.model).parent / "train_log.jsonl") or {}
        write_episode(ep, Path(a.out), {"algo": a.algo, "model": str(a.model), "wall_s": time.time() - t0,
                                        "model_sha256": hashlib.sha256(Path(a.model).read_bytes()).hexdigest(),
                                        "model_timesteps": last.get("timesteps_done"),
                                        "model_code_tree": (last.get("env") or {}).get("code_tree")})
        print(f"final={ep.values[-1] / 1e6:.4f}")
    elif a.cmd == "llm-run":
        from . import llm as L
        from .protocol import LLM_CONDITIONS, LLM_MODELS, PROTOCOL_VERSION
        env = _env_info()
        spec = LLM_MODELS.get(a.model)
        if spec is None and not a.mock:
            sys.exit(f"refusing a paid run for {a.model!r}: not a protocol model (no pinned provider, model or price checks)")
        if not a.mock and a.condition not in LLM_CONDITIONS:
            sys.exit(f"refusing a paid run in condition {a.condition!r}: protocol {PROTOCOL_VERSION} runs only {LLM_CONDITIONS}")
        if not a.mock and (a.budget_ledger is None or a.budget_cap_usd is None):
            sys.exit("refusing a paid run without --budget-ledger and --budget-cap-usd (every attempt reserves its maximum cost)")
        if (a.budget_ledger is None) != (a.budget_cap_usd is None):
            sys.exit("--budget-ledger and --budget-cap-usd go together")
        if a.budget_ledger is not None and spec is None:
            sys.exit(f"a spending ledger needs a protocol model with a pinned list price; {a.model!r} has none")
        if spec is not None and not a.mock:      # protocol settings; flags cannot override them for protocol models
            extra = {"provider": spec["provider"]}
            if spec["reasoning"] is not None:
                extra["reasoning"] = spec["reasoning"]
            lc = L.LLMConfig(model_id=a.model, condition=a.condition, temperature=spec["temperature"],
                             max_tokens=spec["max_tokens"], cost_bps=a.cost_bps, extra_params=extra,
                             expected_provider=spec["expected_provider"], accepted_models=list(spec["accepted_models"]),
                             list_price=dict(spec["list_price"]))
        else:
            lc = L.LLMConfig(model_id=a.model, condition=a.condition, temperature=a.temperature, max_tokens=a.max_tokens,
                             cost_bps=a.cost_bps, extra_params=json.loads(a.extra_json),
                             list_price=dict(spec["list_price"]) if (spec is not None and a.budget_ledger) else None)
        client = L.MockClient(mode="dirichlet", seed=a.run_index) if a.mock else L.OpenRouterClient()
        ep = Episode(fs, *a.seg, cfg)
        run_dir = Path(a.out)
        ledger = L.BudgetLedger(a.budget_ledger, a.budget_cap_usd) if a.budget_ledger else None
        key_check = (lambda: L.key_info()) if (ledger is not None and not a.mock) else None
        try:
            man = L.run_llm_episode(ep, client, lc, run_dir, run_meta={"run_index": a.run_index, "env": env,
                                    "protocol": PROTOCOL_VERSION, "mock": bool(a.mock)}, max_steps=a.max_steps,
                                    ledger=ledger, key_check=key_check)
        except L.TransportError as e:
            sys.exit(f"aborted: {e} (logged in {run_dir}/calls.jsonl; relaunch resumes)")
        except L.BudgetExhausted as e:
            print(f"stopped_budget: {e} (no request was sent for that attempt; relaunch resumes)", file=sys.stderr)
            sys.exit(5)
        print(man["status"])
    elif a.cmd == "prompt-preview":
        from . import llm as L
        ep = Episode(fs, *SEGMENTS["test"], cfg)
        ep.reset()
        lc = L.LLMConfig(model_id="preview", condition=a.condition)
        labels = L.labels_for(ep.tickers, a.condition, lc.pseudonym_seed)
        order = L.row_order(ep.n, lc.row_order_seed)
        shown = [labels[i] for i in order]
        out = []
        while not ep.done and ep.k <= max(a.steps):
            if ep.k in a.steps:
                out.append({"step": ep.k, "messages": L.decision_messages(lc, L.state_table_text(ep, labels, order), ep.n, shown, "trend_following")})
            ep.step(np.r_[np.full(ep.n, 1.0 / ep.n), 0.0])
        print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
