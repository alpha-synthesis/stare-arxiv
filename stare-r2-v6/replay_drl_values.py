from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
REC = HERE / "records"
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

from stare_r2.analysis import sharpe_rows
from stare_r2.data import load_market
from stare_r2.drl import evaluate
from stare_r2.engine import EngineConfig
from stare_r2.features import FeatureStore

ALGOS, SEEDS = ["a2c", "ppo", "ddpg", "td3"], range(10)
TRAIN = Path("drl/train_rule-off")
TABLE1_EVAL = "eval_test_tau-off_cost5"
TOL = 1e-5


def logged_values(p: Path) -> np.ndarray:
    return pd.read_csv(p, parse_dates=["date"]).set_index("date").iloc[:, 0].to_numpy()


def main() -> int:
    ap = argparse.ArgumentParser(description="Re-run the recorded evaluations of the 40 trained DRL models and compare the portfolio values with the recorded values.csv files.")
    ap.add_argument("--models", required=True, help="folder where stare-r2-v6-drl-models.tar was extracted")
    ap.add_argument("--prices", required=True, help="ohlcv_adjusted.csv written by stare_r2.data.download")
    ap.add_argument("--all", action="store_true", help="replay all nine recorded evaluations of each model")
    a = ap.parse_args()
    man = json.loads((REPO / "configs/stare_r2/protocol_stare-r2-v6.json").read_text())
    h = hashlib.sha256(Path(a.prices).read_bytes()).hexdigest()
    same = h == man["data"]["sha256"]
    print(f"price file sha256 {h[:12]}... " + ("= the file used by every run" if same else
          f"differs from the file used by the runs ({man['data']['sha256'][:12]}...): a later download; values are compared anyway"))
    fs = FeatureStore(load_market(Path(a.prices)))
    worst: dict[str, float] = {}
    worst_sr: dict[str, float] = {}
    problems: list[str] = []
    n_eval, t0 = 0, time.time()
    for algo in ALGOS:
        w = wsr = 0.0
        for seed in SEEDS:
            run = REC / TRAIN / algo / f"seed_{seed}"
            model = Path(a.models) / TRAIN / algo / f"seed_{seed}" / "model_final.zip"
            if not model.is_file():
                problems.append(f"missing model {model}")
                continue
            blob = model.read_bytes()
            sha = hashlib.sha256(blob).hexdigest()
            evals = sorted(run.glob("eval_*")) if a.all else [run / TABLE1_EVAL]
            for ev in evals:
                meta = json.loads((ev / "meta.json").read_text())
                if meta["algo"] != algo or meta["model_sha256"] != sha:
                    problems.append(f"{algo} seed {seed}: model file is not the one recorded in {ev.name}/meta.json")
                    continue
                ep = evaluate(fs, io.BytesIO(blob), algo, tuple(meta["segment"]), EngineConfig(**meta["engine"]), device="cpu")
                logged = logged_values(ev / "values.csv")
                v = np.array(ep.values)
                if v.shape != logged.shape or not np.isfinite(v).all():
                    problems.append(f"{algo} seed {seed} {ev.name}: {v.size} values ({np.isfinite(v).sum()} finite), {logged.size} recorded")
                    continue
                w = max(w, float(np.max(np.abs(v / logged - 1))))
                wsr = max(wsr, abs(float(sharpe_rows(np.diff(v) / v[:-1])[0] - sharpe_rows(np.diff(logged) / logged[:-1])[0])))
                n_eval += 1
        worst[algo], worst_sr[algo] = w, wsr
    print(f"{n_eval} evaluations replayed in {time.time() - t0:.0f} s; "
          "largest differences, replayed vs recorded (relative, portfolio values; absolute, annualized Sharpe):")
    for k in worst:
        print(f"  {k:5s} values {worst[k]:.2e}   Sharpe {worst_sr[k]:.2e}")
    for p in problems:
        print("  PROBLEM:", p)
    ok = (not problems and n_eval == 40 * (9 if a.all else 1)
          and max(worst.values()) <= TOL and max(worst_sr.values()) <= TOL)
    print(("ALL REPLAYS MATCH" if ok else "REPLAY DIFFERS") + f" (tolerance {TOL:.0e})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
