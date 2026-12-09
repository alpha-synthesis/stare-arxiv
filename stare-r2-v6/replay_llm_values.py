from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
REC = HERE / "records"
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

from stare_r2 import baselines as Bl
from stare_r2.data import load_market
from stare_r2.engine import EngineConfig, Episode
from stare_r2.features import FeatureStore

LLMS = ["google_gemini-3-flash-preview", "openai_gpt-5.4", "anthropic_claude-sonnet-4.6", "google_gemma-3-27b-it"]
TOL_SAME_FILE, TOL_OTHER_FILE = 1e-9, 1e-6


def logged_values(p: Path) -> np.ndarray:
    return pd.read_csv(p, parse_dates=["date"]).set_index("date").iloc[:, 0].to_numpy()


def main() -> int:
    ap = argparse.ArgumentParser(description="Re-execute the recorded LLM allocations and the buy-and-hold reference and compare the portfolio values with the recorded values.csv files.")
    ap.add_argument("--prices", required=True, help="ohlcv_adjusted.csv written by stare_r2.data.download")
    a = ap.parse_args()
    man = json.loads((REPO / "configs/stare_r2/protocol_stare-r2-v6.json").read_text())
    h = hashlib.sha256(Path(a.prices).read_bytes()).hexdigest()
    same = h == man["data"]["sha256"]
    print(f"price file sha256 {h[:12]}... " + ("= the file used by every run" if same else
          f"differs from the file used by the runs ({man['data']['sha256'][:12]}...): a later download; values are compared anyway"))
    fs = FeatureStore(load_market(Path(a.prices)))
    test = tuple(man["segments"]["test"])
    cfg = EngineConfig(cost_rate=5e-4, tau=None)
    worst = {}

    ep = Bl.run_policy(Episode(fs, *test, cfg), Bl.BuyAndHold())
    ref = logged_values(REC / "baselines/test/cost5bps_tau-off/buy_and_hold/values.csv")
    worst["buy_and_hold"] = float(np.max(np.abs(np.array(ep.values) / ref - 1)))

    for slug in LLMS:
        w = 0.0
        for k in range(10):
            d = REC / "llm/pseudonym" / slug / f"run_{k}"
            dec = [json.loads(x) for x in (d / "decisions.jsonl").read_text().splitlines() if x.strip()]
            ep = Episode(fs, *test, cfg)
            notional = []
            for x in dec:
                t = x["proposed_engine_order"]
                rec = ep.step(None if t is None else np.asarray(t, float))
                notional.append(rec["gross_traded_notional"])
            v = np.array(ep.values)
            logged = logged_values(d / "values.csv")
            tn_log = np.array([x["gross_traded_notional"] for x in dec], float)
            w = max(w, float(np.max(np.abs(v / logged - 1))),
                    float(np.max(np.abs(np.array(notional) - tn_log) / np.maximum(1.0, np.abs(tn_log)))))
        worst[slug] = w
    print("largest relative difference, replayed vs recorded (values at 505 closes; traded notional per decision):")
    for k, v in worst.items():
        print(f"  {k:32s} {v:.2e}")
    tol = TOL_SAME_FILE if same else TOL_OTHER_FILE
    ok = max(worst.values()) <= tol
    print(("ALL REPLAYS MATCH" if ok else "REPLAY DIFFERS") + f" (tolerance {tol:.0e})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
