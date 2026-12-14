from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
REC = HERE / "records"
os.environ["STARE_CODE"] = str(REPO)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE / "analysis_scripts"))

import numpy as np
import pandas as pd

import analyze_batch as AB
from stare_r2 import analysis as A

MANIFEST = REPO / "configs/stare_r2/protocol_stare-r2-v6.json"
MANIFEST_SHA256 = "2ce5857264c90a8af7e0fa3cfab0715c330089ef0c603da4f7448e474dd8cd87"
CODE_TREE = "64f064b6c4dbd73f22d33b4c3a6e13553071ca7f"
N_SUMS = 1071
STARE_R2_FILES = {"__init__.py", "analysis.py", "baselines.py", "cli.py", "data.py", "drl.py", "engine.py",
                  "features.py", "llm.py", "protocol.py"}
DISPLAY = {"DRL A2C": "A2C", "DRL PPO": "PPO", "DRL DDPG": "DDPG", "DRL TD3": "TD3",
           "LLM Gemini-3-Flash": "Gemini 3 Flash", "LLM GPT-5.4": "GPT-5.4",
           "LLM Claude-Sonnet-4.6": "Claude Sonnet 4.6", "LLM Gemma-3-27B": "Gemma 3 27B"}
FULL_PRECISION_TOL = 1e-9


class Checks:
    def __init__(self):
        self.failed = []

    def __call__(self, ok: bool, what: str) -> None:
        print(("  ok    " if ok else "  FAIL  ") + what)
        if not ok:
            self.failed.append(what)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_tree_sha1(d: Path) -> str:
    entries = b""
    for p in sorted((x for x in d.iterdir() if x.is_file()), key=lambda x: x.name):
        data = p.read_bytes()
        blob = hashlib.sha1(b"blob %d\0" % len(data) + data).digest()
        entries += b"100644 " + p.name.encode() + b"\0" + blob
    return hashlib.sha1(b"tree %d\0" % len(entries) + entries).hexdigest()


def check_files(ck: Checks) -> dict:
    print("1. Files")
    sums = [ln.split("  ", 1) for ln in (HERE / "SHA256SUMS").read_text().splitlines() if ln.strip()]
    bad = [p for h, p in sums if not (HERE / p).exists() or sha256(HERE / p) != h]
    ck(len(sums) == N_SUMS and not bad, f"{len(sums)} of {N_SUMS} run records and copied scripts match SHA256SUMS"
       + (f" ({len(bad)} differ or are missing, e.g. {bad[:3]})" if bad else ""))
    ck(sha256(MANIFEST) == MANIFEST_SHA256, f"protocol manifest sha256 = {MANIFEST_SHA256[:12]}...")
    prov = pd.read_csv(REC / "analysis/R2_provenance.csv").iloc[0]
    ck(prov.manifest_sha256 == MANIFEST_SHA256 and prov.code_tree == CODE_TREE and prov.protocol == "stare-r2-v6"
       and prov.stamp == "definitive" and int(prov.problems) == 0,
       "R2_provenance.csv: definitive tables of stare-r2-v6, this manifest, this code tree, no problems")
    stamped = dict(x.split(":") for x in prov.scripts_sha256.split(";"))
    for name in ("analyze_batch.py", "llm_report.py"):
        h = sha256(HERE / "analysis_scripts" / name)
        ck(stamped.get(name) is not None and h.startswith(stamped[name]),
           f"analysis_scripts/{name} sha256 {h[:12]} = the hash stamped in R2_provenance.csv")
    print("2. Code")
    d = REPO / "stare_r2"
    extra = sorted(x.name for x in d.iterdir() if x.name not in STARE_R2_FILES and x.name != "__pycache__")
    ck(not extra and all((d / f).is_file() for f in STARE_R2_FILES), f"stare_r2/ holds exactly the {len(STARE_R2_FILES)} protocol modules"
       + (f" (extra: {extra})" if extra else ""))
    ck(git_tree_sha1(d) == CODE_TREE, f"stare_r2/ git tree = {CODE_TREE[:8]} (the tree recorded in every run)")
    return json.loads(MANIFEST.read_text())


def _engine_ok(m: dict, cost: float, tau) -> bool:
    e = m["engine"]
    return abs(e["cost_rate"] - cost) < 1e-15 and ((tau is None and e["tau"] is None) or
                                                    (tau is not None and e["tau"] is not None and abs(e["tau"] - tau) < 1e-9))


def check_provenance(ck: Checks, man: dict, drl_dirs: dict, llm_dirs: dict, ref_dir: Path, with_h3: bool) -> None:
    print("3. Provenance of the runs used")
    data_sha = man["data"]["sha256"]
    test_seg = man["segments"]["test"]
    steps = man["drl"]["timesteps"]
    m = json.loads((ref_dir / "meta.json").read_text())
    ck(m["policy"] == "buy_and_hold" and m["env"]["code_tree"] == CODE_TREE and m["data_sha256"] == data_sha
       and m["segment"] == test_seg and _engine_ok(m, 5e-4, None) and len(pd.read_csv(ref_dir / "values.csv")) == 505,
       "buy-and-hold reference: code tree, data hash, test segment, 5 bps, rule off, 505 closes")
    settings = [("off", None)] + ([(AB.TAU_H3, man["liquidation_rule_diagnostic"]["taus"][AB.TAU_H3])] if with_h3 else [])
    n, ok = 0, True
    for al, dirs in drl_dirs.items():
        for d in dirs:
            seed_dir = d.parent
            log = [json.loads(x) for x in (seed_dir / "train_log.jsonl").read_text().splitlines() if x.strip()]
            ok &= (bool(log) and log[-1]["timesteps_done"] >= steps and all(x["algo"] == al for x in log)
                   and all(x["env"]["code_tree"] == CODE_TREE and x["data_sha256"] == data_sha for x in log))
            for tau_name, tau in settings:
                ed = AB.eval_dir(seed_dir, "test", tau_name, 5)
                e = json.loads((ed / "meta.json").read_text())
                ok &= (e["algo"] == al and e["model_timesteps"] >= steps and e["model_code_tree"] == CODE_TREE
                       and e["env"]["code_tree"] == CODE_TREE and e["data_sha256"] == data_sha and e["segment"] == test_seg
                       and _engine_ok(e, 5e-4, tau) and len(pd.read_csv(ed / "values.csv")) == 505)
                n += 1
    ck(ok and n == 40 * len(settings), f"{n} DRL evaluations ({', '.join(t for t, _ in settings)}): training of >= {steps:,} steps "
       "under this code tree and data hash, final model, test segment, 5 bps, 505 closes")
    n, ok = 0, True
    for slug, dirs in llm_dirs.items():
        for d in dirs:
            m = json.loads((d / "manifest.json").read_text())
            idn = m["identity"]
            ok &= (m["status"] == "complete" and not idn.get("mock") and idn["protocol"] == man["protocol_version"]
                   and idn["config"]["model_id"].replace("/", "_") == slug and idn["config"]["condition"] == "pseudonym"
                   and idn["data_sha256"] == data_sha and idn["segment"] == test_seg and _engine_ok(idn, 5e-4, None)
                   and all(s["code_tree"] == CODE_TREE for s in m["sessions"])
                   and len(pd.read_csv(d / "values.csv")) == 505)
            n += 1
    ck(ok and n == 40, f"{n} LLM runs: complete, not mock, protocol {man['protocol_version']}, model and condition as in the "
       "directory, code tree, data hash, test segment, 5 bps, 505 closes")


def run_dirs() -> tuple[dict, dict, Path]:
    drl_dirs = {al: [AB.eval_dir(REC / "drl/train_rule-off" / al / f"seed_{k}", "test", "off", 5) for k in range(AB.N_SEEDS)]
                for al in AB.ALGOS}
    llm_dirs = {slug: [REC / "llm/pseudonym" / slug / f"run_{k}" for k in range(AB.N_RUNS)] for slug in AB.LLMS}
    return drl_dirs, llm_dirs, AB.baseline_dir(REC, "test", 5, "off", "buy_and_hold")


def recompute(man: dict, dirs: tuple, with_h3: bool, B: int):
    AB.PRIMARY = man["inference"]["primary_convention"]
    AB.PROTOCOL = man["protocol_version"]
    drl_dirs, llm_dirs, ref_dir = dirs
    ref = AB.stack([ref_dir])[0][0]
    G = {f"DRL {al.upper()}": AB.stack(drl_dirs[al])[0] for al in AB.ALGOS}
    G.update({f"LLM {lab}": AB.stack(llm_dirs[slug])[0] for slug, lab in AB.LLMS.items()})
    block = A.pw_block([ref] + [m.mean(axis=0) for m in G.values()])
    rows = [AB.boot_row(A.vs_reference(m, ref, block=block, B=B, seed=1), family="H1", contrast=f"{k} - buy_and_hold",
                        n_runs=m.shape[0]) for k, m in G.items()]
    drl_m = [m for k, m in G.items() if k.startswith("DRL")]
    llm_m = [m for k, m in G.items() if k.startswith("LLM")]
    rows.append(AB.boot_row(A.family_difference(drl_m, llm_m, block=block, B=B, seed=2), family="H2",
                            contrast="DRL family - LLM family (pseudonym), equal weight per agent",
                            n_runs=sum(x.shape[0] for x in drl_m + llm_m)))
    if with_h3:
        for al in AB.ALGOS:
            sds = [REC / "drl/train_rule-off" / al / f"seed_{k}" for k in range(AB.N_SEEDS)]
            on = AB.stack([AB.eval_dir(sd, "test", AB.TAU_H3, 5) for sd in sds])[0]
            off = AB.stack([AB.eval_dir(sd, "test", "off", 5) for sd in sds])[0]
            rows.append(AB.boot_row(A.paired_difference(on, off, block=block, B=B, seed=3), family="H3",
                                    contrast=f"DRL {al.upper()}: rule tau={AB.TAU_H3} - rule off (same models)", n_runs=len(sds)))
    fam = AB.with_holm(rows)
    sharpe = {k: A.sharpe_rows(m) for k, m in G.items()}
    sr_ref = float(A.sharpe_rows(ref[None, :])[0])
    return fam, sharpe, sr_ref, block


def table1(fam: pd.DataFrame, sharpe: dict, sr_ref: float) -> pd.DataFrame:
    h1 = fam[fam.family == "H1"].set_index("contrast")
    out = [{"row": "Buy-and-hold", "sharpe_mean": sr_ref}]
    for k, s in sharpe.items():
        r = h1.loc[f"{k} - buy_and_hold"]
        out.append({"row": DISPLAY[k], "sharpe_mean": s.mean(), "sharpe_sd": s.std(ddof=1), "delta_sharpe": r.theta,
                    "ci95_lo": r.ci95_lo, "ci95_hi": r.ci95_hi, "p": r.p_two_sided, "p_holm": r.p_holm_within_family})
    r = fam[fam.family == "H2"].iloc[0]
    out.append({"row": "DRL family - LLM family", "delta_sharpe": r.theta, "ci95_lo": r.ci95_lo, "ci95_hi": r.ci95_hi,
                "p": r.p_two_sided})
    return pd.DataFrame(out, columns=["row", "sharpe_mean", "sharpe_sd", "delta_sharpe", "ci95_lo", "ci95_hi", "p", "p_holm"])


def compare(ck: Checks, fam: pd.DataFrame, t1: pd.DataFrame, block: int) -> None:
    print("5. Comparison with the recorded definitive tables (full precision, tolerance %.0e)" % FULL_PRECISION_TOL)
    rec = pd.read_csv(REC / "analysis/R2_families.csv").set_index("contrast")
    ck(int(rec.block.iloc[0]) == block, f"block length {block} = recorded {int(rec.block.iloc[0])}")
    ck(len(fam) in (9, 13) and set(fam.contrast) <= set(rec.index), f"{len(fam)} contrasts recomputed, all present in R2_families.csv")
    cols = ["theta", "ci95_lo", "ci95_hi", "p_two_sided", "p_holm_within_family"]
    worst = 0.0
    for _, r in fam.iterrows():
        worst = max(worst, float(np.max(np.abs(r[cols].to_numpy(float) - rec.loc[r.contrast, cols].to_numpy(float)))))
    ck(worst <= FULL_PRECISION_TOL, f"{len(fam)} contrasts ({', '.join(sorted(fam.family.unique()))}) vs R2_families.csv: "
       f"largest absolute difference {worst:.1e}")
    e7 = pd.read_csv(REC / "analysis/R2_E7_descriptive.csv").set_index("series")
    inv = {v: k for k, v in DISPLAY.items()}
    d_sr = max(max(abs(r.sharpe_mean - e7.loc[inv[r.row], "sharpe"]), abs(r.sharpe_sd - e7.loc[inv[r.row], "sharpe_sd_runs"]))
               for r in t1.itertuples() if r.row in inv)
    d_sr = max(d_sr, abs(t1.iloc[0].sharpe_mean - e7.loc["buy_and_hold", "sharpe"]))
    ck(d_sr <= FULL_PRECISION_TOL, f"Sharpe mean and SD per agent vs R2_E7_descriptive.csv: largest absolute difference {d_sr:.1e}")
    print("6. Comparison with the manuscript (three decimals)")
    exp = pd.read_csv(HERE / "expected_table1.csv").set_index("row")
    ck(len(exp) == 10 and list(exp.index) == list(t1.row), f"{len(t1)} rows, the same as expected_table1.csv")
    mism = []
    for r in t1.itertuples():
        for c in ["sharpe_mean", "sharpe_sd", "delta_sharpe", "ci95_lo", "ci95_hi", "p", "p_holm"]:
            e, v = exp.loc[r.row, c], getattr(r, c)
            if pd.isna(e) and pd.isna(v):
                continue
            if pd.isna(e) or pd.isna(v) or f"{v:.3f}" != f"{e:.3f}" and not (f"{v:.3f}" == "-0.000" and e == 0):
                mism.append(f"{r.row}/{c}: {v:.4f} vs {e}")
    ck(not mism, f"{len(t1)} rows of expected_table1.csv" + (f": {mism}" if mism else " reproduced"))


def write(t1: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    t1.to_csv(out / "table1.csv", index=False)
    (out / "table1.md").write_text(t1.astype(object).where(t1.notna(), None).to_markdown(index=False, floatfmt=".3f", missingval="") + "\n")
    f = lambda x: f"${x:.3f}$"
    lines = []
    for r in t1.itertuples():
        if r.row == "Buy-and-hold":
            lines.append(f"Buy-and-hold & {f(r.sharpe_mean)} & -- & -- & -- & -- \\\\")
        elif r.row.startswith("DRL family"):
            continue
        else:
            lines.append(f"{r.row} & ${r.sharpe_mean:.3f} \\pm {r.sharpe_sd:.3f}$ & {f(r.delta_sharpe)} & "
                         f"$[{r.ci95_lo:.3f},\\,{r.ci95_hi:.3f}]$ & {f(r.p)} & {f(r.p_holm)} \\\\")
    (out / "table1_tabular.tex").write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Rebuild Table 1 (protocol stare-r2-v6) from the recorded runs.")
    ap.add_argument("--out", default=str(REPO / "outputs/stare-r2-v6"))
    ap.add_argument("--with-h3", action="store_true", help="also recompute family H3 (liquidation rule, DRL)")
    a = ap.parse_args()
    ck = Checks()
    man = check_files(ck)
    dirs = run_dirs()
    check_provenance(ck, man, *dirs, a.with_h3)
    print("4. Recomputing (B = %d, primary convention %s)" % (man["inference"]["B"], man["inference"]["primary_convention"]))
    fam, sharpe, sr_ref, block = recompute(man, dirs, a.with_h3, man["inference"]["B"])
    t1 = table1(fam, sharpe, sr_ref)
    compare(ck, fam, t1, block)
    write(t1, Path(a.out))
    print()
    print(t1.to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep=""))
    print(f"\nblock = {block}; outputs in {a.out}")
    print("ALL CHECKS PASSED" if not ck.failed else f"{len(ck.failed)} CHECK(S) FAILED")
    return 0 if not ck.failed else 1


if __name__ == "__main__":
    sys.exit(main())
