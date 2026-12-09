"""Analysis of the STARE definitive batch (protocol stare-r2-v6, manifest `inference`).

Reads ONLY the new logs under --root (= computation/resubmission):
  baselines/{test,validation}/cost<c>bps_tau-<t>/<policy>/{values.csv,records.jsonl,meta.json}
  drl/train_rule-off/<algo>/seed_<k>/{train_log.jsonl,train_meta.json,eval_<seg>_tau-<t>_cost<c>/{values.csv,records.jsonl,meta.json}}
  llm/pseudonym/<model_slug>/run_<k>/{manifest.json,calls.jsonl,decisions.jsonl,values.csv}   (40 runs, v6)
Definitive mode refuses an incomplete or inconsistent batch: every expected training, evaluation and run present
and complete; one clean code tree and one data hash across baselines, trainings, evaluations and LLM sessions;
evaluations of the current final models (sha256) with settings matching their directory names; LLM runs non-mock,
under the manifest's protocol, with their values; and the analysis code itself on the same clean tree.
--manifest is required in definitive mode; the protocol version is read from it.  --technical-check accepts any tree (pilots, mock runs) and stamps
every table "TECHNICAL CHECK - NOT A RESULT".
Writes to --out: R2_families (H1-H3, Holm within family on the PRIMARY convention named by the manifest, the other
conventions as sensitivity columns), R2_E1..E7 (exploratory, fixed in advance), R2_llm_run_health, R2_drl_training,
R2_provenance; CSV + MD each.
Interpreter: one with numpy, pandas, arch, tabulate (frank1 stare_r3 venv, or conda env newco).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import os
CODE = Path(os.environ.get("STARE_CODE", "/home/diegoprado/Desktop/alpha-e/as-bench-stare-r2"))
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stare_r2 import analysis as A            # noqa: E402
import llm_report                             # noqa: E402

PROTOCOL = None                               # set from --manifest
PRIMARY = None                                # primary inference convention, set from --manifest
SCRIPTS = [Path(__file__).resolve(), Path(llm_report.__file__).resolve()]
ALGOS = ["a2c", "ppo", "ddpg", "td3"]
LLMS = {"google_gemini-3-flash-preview": "Gemini-3-Flash", "openai_gpt-5.4": "GPT-5.4",
        "anthropic_claude-sonnet-4.6": "Claude-Sonnet-4.6", "google_gemma-3-27b-it": "Gemma-3-27B"}
CONDITIONS = ["pseudonym"]
N_SEEDS = N_RUNS = 10
TAU_H3 = "train_p99"
TAUS_E6 = ["train_p95", "train_p99.6", "train_p99.9", "legacy_200"]
EVALS = [("test", t, 5) for t in ["off", "train_p95", "train_p99", "train_p99.6", "train_p99.9", "legacy_200"]] + \
        [("test", "off", 10), ("test", "off", 20), ("validation", "off", 5)]
OTHER_BASELINES = ["equal_weight_rebal_M", "equal_weight_rebal_D", "inverse_vol_63d_M", "min_variance_lw_252d_M", "momentum_12_1_top10_M"]
DESCRIPTIVE_BASELINES = ["buy_and_hold"] + OTHER_BASELINES + ["all_cash"]
BLOCKS_E1 = [5, 10, 21, 42, 63]
STEPS_MIN = 1_000_000


# ------------------------------------------------------------------ reading
def values(p: Path) -> pd.Series:
    return pd.read_csv(p, parse_dates=["date"]).set_index("date").iloc[:, 0]


def stack(dirs: list[Path], fname="values.csv") -> np.ndarray:
    series = [values(d / fname).pct_change().dropna() for d in dirs]
    idx = series[0].index
    for s in series:
        if not s.index.equals(idx):
            raise SystemExit(f"calendar mismatch between {dirs[0]} and another series")
    return np.vstack([s.to_numpy() for s in series]), idx


def records(d: Path) -> list[dict]:
    for name in ("records.jsonl", "decisions.jsonl"):
        if (d / name).exists():
            return llm_report.read_jsonl(d / name)
    return []


def eval_dir(seed_dir: Path, seg: str, tau: str, c: int) -> Path:
    return seed_dir / f"eval_{seg}_tau-{tau}_cost{c}"


def baseline_dir(root: Path, seg: str, c: int, tau: str, pol: str) -> Path:
    return root / "baselines" / seg / f"cost{c}bps_tau-{tau}" / pol


# ------------------------------------------------------------------ inventory and gates
def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _tree_now() -> str:
    import subprocess
    t = subprocess.run(["git", "-C", str(CODE), "rev-parse", "HEAD:stare_r2"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(CODE), "status", "--porcelain", "stare_r2"], capture_output=True, text=True).stdout.strip()
    return t + ("+dirty" if dirty else "")


SEG = {"test": ["2019-01-02", "2020-12-31"], "validation": ["2016-01-04", "2018-12-31"]}


def inventory(root: Path, technical: bool, taus: dict):
    problems, revs, shas = [], set(), set()
    drl = {}
    for al in ALGOS:
        seeds = []
        for k in range(N_SEEDS):
            sd = root / "drl/train_rule-off" / al / f"seed_{k}"
            if not sd.exists():
                problems.append(f"missing {sd}")
                continue
            log = llm_report.read_jsonl(sd / "train_log.jsonl")
            if not log or log[-1].get("timesteps_done", 0) < STEPS_MIN:
                problems.append(f"{sd}: training incomplete")
            if al in ("ddpg", "td3") and log and log[-1].get("device") != "cuda":
                problems.append(f"{sd}: trained on {log[-1].get('device')}, protocol says cuda")
            want_noise = {"ddpg": 0.1, "td3": 0.1}.get(al)
            if any(line.get("algo") != al or line.get("seed") != k for line in log):
                problems.append(f"{sd}: algo/seed in train_log.jsonl do not match the directory")
            for line in log:                                   # every training call: code tree, data, libraries, noise
                nz = line.get("training_action_noise")
                if (nz is None) != (want_noise is None) or (want_noise is not None and not (
                        nz.get("type") == "NormalActionNoise" and nz.get("mean") == 0 and nz.get("sd_min") == nz.get("sd_max") == want_noise)):
                    problems.append(f"{sd}: training action noise {nz} differs from the protocol ({want_noise})")
                env = line.get("env") or {}
                revs.add(env.get("code_tree") or "missing-code-tree")
                shas.add(line.get("data_sha256") or "missing-data-sha")
                if (env.get("sb3"), str(env.get("torch", "")).split("+")[0]) != ("2.8.0", "2.11.0"):
                    problems.append(f"{sd}: trained with sb3 {env.get('sb3')} / torch {env.get('torch')}")
            model_sha = _sha_file(sd / "model_final.zip") if (sd / "model_final.zip").exists() else None
            for seg, tau, c in EVALS:
                ed = eval_dir(sd, seg, tau, c)
                if not (ed / "meta.json").exists():
                    problems.append(f"missing evaluation {ed}")
                    continue
                m = json.loads((ed / "meta.json").read_text())
                revs.add(m.get("env", {}).get("code_tree"))
                shas.add(m.get("data_sha256"))
                eng = m.get("engine", {})
                want_tau = None if tau == "off" else taus[tau]
                if (m.get("segment") != SEG[seg] or abs(eng.get("cost_rate", -1) - c / 1e4) > 1e-12
                        or (eng.get("tau") is None) != (want_tau is None) or (want_tau is not None and abs(eng["tau"] - want_tau) > 1e-9)):
                    problems.append(f"{ed}: settings in meta.json do not match the directory name")
                if m.get("model_sha256") != model_sha:
                    problems.append(f"{ed}: evaluated a different model file than the current model_final.zip")
            seeds.append(sd)
        drl[al] = seeds
    llm = {}
    for cond in CONDITIONS:
        for slug in LLMS:
            runs = []
            for k in range(N_RUNS):
                rd = root / "llm" / cond / slug / f"run_{k}"
                if not (rd / "manifest.json").exists():
                    problems.append(f"missing {rd}")
                    continue
                man = json.loads((rd / "manifest.json").read_text())
                ident = man.get("identity", {})
                if (ident.get("config") or {}).get("model_id", "").replace("/", "_") != slug or ident.get("config", {}).get("condition") != cond:
                    problems.append(f"{rd}: identity (model, condition) does not match the directory")
                if man.get("status") != "complete":
                    problems.append(f"{rd}: status {man.get('status')}")
                if ident.get("mock"):
                    problems.append(f"{rd}: MOCK run")
                if ident.get("protocol") != PROTOCOL:
                    problems.append(f"{rd}: protocol {ident.get('protocol')}")
                eng = ident.get("engine", {})
                if ident.get("segment") != SEG["test"] or abs(eng.get("cost_rate", -1) - 5e-4) > 1e-12 or eng.get("tau") is not None:
                    problems.append(f"{rd}: segment or engine settings differ from the protocol")
                revs.update(str(s.get("code_tree")) for s in man.get("sessions", []))
                shas.add(ident.get("data_sha256"))
                vp = rd / "values.csv"
                if man.get("status") == "complete" and (not vp.exists() or len(pd.read_csv(vp)) != 505):
                    problems.append(f"{rd}: complete but values.csv missing or not 505 closes")
                elif (man.get("status") == "complete" or technical) and vp.exists():
                    runs.append(rd)
            if not technical and len(runs) != N_RUNS:
                problems.append(f"llm/{cond}/{slug}: {len(runs)} usable runs, expected {N_RUNS}")
            llm[(cond, slug)] = runs
    for seg, c, tau in [("test", 5, "off"), ("test", 10, "off"), ("test", 20, "off"), ("test", 5, "train_p99"), ("validation", 5, "off")]:
        for pol in DESCRIPTIVE_BASELINES:
            bd = baseline_dir(root, seg, c, tau, pol)
            if (bd / "meta.json").exists():
                m = json.loads((bd / "meta.json").read_text())
                revs.add(m.get("env", {}).get("code_tree"))
                shas.add(m.get("data_sha256"))
            elif not (seg != "test" or c != 5) or pol == "buy_and_hold":
                problems.append(f"missing baseline {bd}")
    bdr = baseline_dir(root, "test", 5, "train_p99", "buy_and_hold_reenter")
    if not (bdr / "meta.json").exists():
        problems.append(f"missing baseline {bdr}")
    revs.discard(None)
    shas.discard(None)
    if len(revs) != 1 or any(len(r) != 40 for r in revs):
        problems.append(f"stare_r2/ code trees not unique/clean: {sorted(revs)}")
    if len(shas) != 1:
        problems.append(f"data hashes not unique: {sorted(shas)}")
    return drl, llm, problems, revs, shas


# ------------------------------------------------------------------ tables
def boot_row(r: dict, **kw) -> dict:
    """Primary convention in theta/ci95/p; every convention kept as a sensitivity column."""
    out = dict(kw)
    lo, hi = r[f"ci95_{PRIMARY}"]
    out.update(theta=r["theta"], convention=PRIMARY, ci95_lo=lo, ci95_hi=hi, p_two_sided=r[f"p_{PRIMARY}"], se_adj=r["se_adj"],
               sd_seed_part_adj=r["sd_seed_part_adj"], sd_time_part=r["sd_time_part"], se_boot=r["se_boot"],
               mde80_normal=r["mde80_normal"], block=r["block"], B=r["B"], degenerate=r["degenerate"],
               df_satterthwaite=r["df_satterthwaite"], unbounded=bool(r.get(f"unbounded_{PRIMARY}", False)))
    for c in A.CONVENTIONS:
        if c != PRIMARY:
            out[f"p_{c}"] = r[f"p_{c}"]
            out[f"ci95_{c}"] = "[{:.4f}, {:.4f}]".format(*r[f"ci95_{c}"])
    for k in ("sd_seed_component", "sd_time_component"):
        out[k] = r[k]
    return out


def with_holm(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if not df.empty:
        df["p_holm_within_family"] = np.nan
        for _, g in df.groupby("family"):
            df.loc[g.index, "p_holm_within_family"] = A.holm(g.p_two_sided.tolist())
    return df


def cagr(v: pd.Series) -> float:
    return float((v.iloc[-1] / v.iloc[0]) ** (252.0 / (len(v) - 1)) - 1)


def mdd(v: pd.Series) -> float:
    return float((v / v.cummax() - 1).min())


def flows(d: Path) -> tuple[float, float]:
    rec = records(d)
    vo = np.array([r["value_open_pre_trade"] for r in rec], float)
    tn = np.array([r["gross_traded_notional"] for r in rec], float)
    cs = np.array([r["cost"] for r in rec], float)
    return float(252 * np.mean(tn / vo)), float(252 * np.mean(cs / vo))


def describe(d: Path) -> dict:
    v = values(d / "values.csv")
    r = v.pct_change().dropna().to_numpy()
    turn, drag = flows(d)
    return {"sharpe": float(A.sharpe_rows(r)[0]), "cagr": cagr(v), "max_drawdown": mdd(v), "turnover_ann": turn, "cost_drag_ann": drag}


def write(df: pd.DataFrame, out: Path, name: str, title: str, notes: list[str], stamp: str, prov: dict):
    df = df.copy()
    df.insert(0, "stamp", stamp or "definitive")
    for k, v in prov.items():
        df[k] = v
    df.to_csv(out / f"{name}.csv", index=False)
    show = df.drop(columns=["stamp"] + list(prov), errors="ignore")
    head = f"# {title}\n\n" + (f"**{stamp}**\n\n" if stamp else "")
    (out / f"{name}.md").write_text(head + (show.to_markdown(index=False, floatfmt=".4f") if not show.empty else "(empty)") +
                                    "\n\n" + "\n".join(f"- {n}" for n in notes) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=None, help="protocol manifest JSON (its sha256 is stamped on every table)")
    ap.add_argument("--B", type=int, default=10_000)
    ap.add_argument("--technical-check", action="store_true")
    ap.add_argument("--data", default=None, help="market CSV (definitive mode rebuilds the manifest from it)")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tech = a.technical_check
    stamp = "TECHNICAL CHECK - NOT A RESULT" if tech else ""
    global PROTOCOL
    if not a.manifest and not tech:
        raise SystemExit("--manifest is required in definitive mode")
    man = json.loads(Path(a.manifest).read_text()) if a.manifest else {}
    global PRIMARY
    PROTOCOL = man.get("protocol_version")
    PRIMARY = (man.get("inference") or {}).get("primary_convention") or ("percentile" if tech else None)
    if PRIMARY not in A.CONVENTIONS:
        raise SystemExit(f"manifest names no valid primary convention: {PRIMARY!r}")
    if not tech:                                 # the manifest must be the one the frozen code writes, byte for byte
        from stare_r2 import protocol as PR
        if not a.data:
            raise SystemExit("definitive mode needs --data to rebuild the manifest from the frozen code")
        rebuilt = json.dumps(PR.build(a.data), indent=2, sort_keys=True)
        if rebuilt != Path(a.manifest).read_text():
            raise SystemExit("--manifest differs from the manifest the frozen code builds (protocol.build)")
        if PRIMARY != PR.INFERENCE_PRIMARY or PROTOCOL != PR.PROTOCOL_VERSION:
            raise SystemExit("primary convention or protocol version differ from the frozen code")
    taus = (man.get("liquidation_rule_diagnostic") or {}).get("taus") or {}
    drl, llm, problems, revs, shas = inventory(root, tech, taus)
    tree_now = _tree_now()
    if revs and tree_now not in revs:
        problems.append(f"analysis code tree {tree_now} differs from the batch tree(s) {sorted(revs)}")
    if problems and not tech:
        raise SystemExit("batch not analysable:\n  " + "\n  ".join(problems[:50]) + (f"\n  ... {len(problems)} problems" if len(problems) > 50 else ""))
    msha = hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest() if a.manifest else None
    prov = {"protocol": PROTOCOL, "code_tree": ";".join(sorted(revs)), "data_sha256": ";".join(sorted(shas)), "manifest_sha256": msha,
            "scripts_sha256": ";".join(f"{p.name}:{_sha_file(p)[:12]}" for p in SCRIPTS)}
    B = a.B

    ref_dir = baseline_dir(root, "test", 5, "off", "buy_and_hold")
    ref = stack([ref_dir])[0][0]
    G = {}                                                   # H1 groups: label -> (S, T) returns
    for al in ALGOS:
        dirs = [eval_dir(sd, "test", "off", 5) for sd in drl[al] if (eval_dir(sd, "test", "off", 5) / "values.csv").exists()]
        if dirs:
            G[f"DRL {al.upper()}"] = (stack(dirs)[0], dirs)
    for slug, lab in LLMS.items():
        dirs = llm[("pseudonym", slug)]
        if dirs:
            G[f"LLM {lab}"] = (stack(dirs)[0], dirs)
    for k, (m, _) in G.items():
        if m.shape[1] != len(ref):
            raise SystemExit(f"{k}: calendar differs from the reference")
    block = A.pw_block([ref] + [m.mean(axis=0) for m, _ in G.values()])

    # ---------------- confirmatory families
    rows = []
    for k, (m, _) in G.items():
        rows.append(boot_row(A.vs_reference(m, ref, block=block, B=B, seed=1), family="H1", contrast=f"{k} - buy_and_hold", n_runs=m.shape[0]))
    drl_m = [m for k, (m, _) in G.items() if k.startswith("DRL")]
    llm_m = [m for k, (m, _) in G.items() if k.startswith("LLM")]
    if drl_m and llm_m:
        rows.append(boot_row(A.family_difference(drl_m, llm_m, block=block, B=B, seed=2), family="H2",
                             contrast="DRL family - LLM family (pseudonym), equal weight per agent", n_runs=sum(x.shape[0] for x in drl_m + llm_m)))
    for al in ALGOS:
        pairs = [(eval_dir(sd, "test", TAU_H3, 5), eval_dir(sd, "test", "off", 5)) for sd in drl[al]]
        pairs = [p for p in pairs if (p[0] / "values.csv").exists() and (p[1] / "values.csv").exists()]
        if pairs:
            rows.append(boot_row(A.paired_difference(stack([p[0] for p in pairs])[0], stack([p[1] for p in pairs])[0], block=block, B=B, seed=3),
                                 family="H3", contrast=f"DRL {al.upper()}: rule tau={TAU_H3} - rule off (same models)", n_runs=len(pairs)))
    fam = with_holm(rows)
    write(fam, out, "R2_families", "Families H1-H3 (confirmatory)", [
        "Annualized Sharpe of daily simple returns, rf 0, test window 2019-01-02..2020-12-31 (504 returns).",
        "theta = mean over seeds/runs of SR(agent) - SR(reference). Primary convention (manifest): " + str(PRIMARY) + "; the "
        "other conventions are sensitivity columns. se_adj = corrected analytic SE (between-run part minus the run path noise, "
        "plus the long-run variance of the averaged Sharpe influence series); sd_seed_component / sd_time_component are the "
        "v3 runs-only and time-only bootstrap SDs.",
        f"Block {block} (largest Politis-White estimate over buy-and-hold and the agents' mean series). Holm within each family; "
        "no control across families; H1 is primary.",
        "Calibration (round3_frank/CALIBRATION.md) gives size, coverage and Monte Carlo error of each convention. mde80_normal = "
        "(z_0.975 + z_0.8) x se_adj is a single-test normal approximation, not adjusted for Holm and not a guaranteed bound. "
        "Non-significance is not equivalence."], stamp, prov)

    # ---------------- E1 block sensitivity
    e1 = [boot_row(A.vs_reference(m, ref, block=b, B=B, seed=1), family="E1", contrast=f"{k} - buy_and_hold", n_runs=m.shape[0])
          for b in BLOCKS_E1 for k, (m, _) in G.items()]
    write(pd.DataFrame(e1), out, "R2_E1_block_sensitivity", "E1: H1 at fixed block lengths (exploratory)", ["Unadjusted p-values."], stamp, prov)

    # ---------------- LLM run health (needed by E2)
    health = llm_report.collect(root / "llm") if (root / "llm").exists() else pd.DataFrame()
    write(health, out, "R2_llm_run_health", "LLM run health", [
        "Rates per decision attempt (parse error, truncation = finish_reason 'length') or per decision (fallback). "
        "Cost and tokens as returned by OpenRouter. A run with fallback rate > 2% is flagged and kept (E2 excludes it)."], stamp, prov)

    # ---------------- E2 exclusion of flagged runs
    flagged = set()
    if not health.empty:
        for _, r in health[health.flag_fallback_gt_2pct | health.strategy_fallback].iterrows():
            flagged.add(str(root / "llm" / r.condition / r.model / r.run))
    e2 = []
    if flagged:
        keep = lambda ds: [d for d in ds if str(d) not in flagged]
        llm_k = {}
        for slug, lab in LLMS.items():
            ds = keep(llm[("pseudonym", slug)])
            if ds:
                llm_k[lab] = stack(ds)[0]
                e2.append(boot_row(A.vs_reference(llm_k[lab], ref, block=block, B=B, seed=1), family="E2",
                                   contrast=f"LLM {lab} - buy_and_hold (flagged runs excluded)", n_runs=len(ds)))
        if drl_m and llm_k:
            e2.append(boot_row(A.family_difference(drl_m, list(llm_k.values()), block=block, B=B, seed=2), family="E2",
                               contrast="DRL family - LLM family (flagged runs excluded)", n_runs=sum(x.shape[0] for x in drl_m + list(llm_k.values()))))
    write(pd.DataFrame(e2), out, "R2_E2_fallback_exclusion", "E2: H1 (LLM rows) and H2 without runs flagged for fallback rate > 2% or a strategy fallback (exploratory)",
          [f"Flagged runs: {len(flagged)}. Empty table = no run flagged."], stamp, prov)

    # ---------------- E3 other baselines as reference
    e3 = []
    for pol in OTHER_BASELINES:
        bd = baseline_dir(root, "test", 5, "off", pol)
        if (bd / "values.csv").exists():
            rb = stack([bd])[0][0]
            for k, (m, _) in G.items():
                e3.append(boot_row(A.vs_reference(m, rb, block=block, B=B, seed=5), family="E3", contrast=f"{k} - {pol}", n_runs=m.shape[0]))
    write(pd.DataFrame(e3), out, "R2_E3_other_baselines", "E3: each agent vs each other baseline (exploratory)", ["Unadjusted p-values."], stamp, prov)

    # ---------------- E4 costs
    e4 = []
    for c in (10, 20):
        bd = baseline_dir(root, "test", c, "off", "buy_and_hold")
        if not (bd / "values.csv").exists():
            continue
        rb = stack([bd])[0][0]
        for al in ALGOS:
            ds = [eval_dir(sd, "test", "off", c) for sd in drl[al] if (eval_dir(sd, "test", "off", c) / "values.csv").exists()]
            if ds:
                e4.append(boot_row(A.vs_reference(stack(ds)[0], rb, block=block, B=B, seed=6), family="E4",
                                   contrast=f"DRL {al.upper()} - buy_and_hold at {c} bps", n_runs=len(ds)))
    write(pd.DataFrame(e4), out, "R2_E4_costs", "E4: cost sensitivity, DRL and buy-and-hold re-executed at 10 and 20 bps (exploratory)",
          ["Unadjusted p-values. LLM runs are not re-executed (their decisions depend on the cost stated in the prompt)."], stamp, prov)

    # ---------------- E5 validation
    e5 = []
    vb = baseline_dir(root, "validation", 5, "off", "buy_and_hold")
    if (vb / "values.csv").exists():
        rv = stack([vb])[0][0]
        vg = {}
        for al in ALGOS:
            ds = [eval_dir(sd, "validation", "off", 5) for sd in drl[al] if (eval_dir(sd, "validation", "off", 5) / "values.csv").exists()]
            if ds:
                vg[al] = stack(ds)[0]
        if vg:
            vblock = A.pw_block([rv] + [m.mean(axis=0) for m in vg.values()])
            e5 = [boot_row(A.vs_reference(m, rv, block=vblock, B=B, seed=7), family="E5", contrast=f"DRL {al.upper()} - buy_and_hold (validation)",
                           n_runs=m.shape[0]) for al, m in vg.items()]
    write(pd.DataFrame(e5), out, "R2_E5_validation", "E5: validation segment 2016-01-04..2018-12-31 (exploratory; the inherited hyperparameters were selected on it)",
          ["Block from the validation series. No selection in this round; the inherited hyperparameters were selected on "
           "this segment by the April 2026 Optuna search (old pipeline)."], stamp, prov)

    # ---------------- E6 rule at other thresholds
    e6 = []
    for al in ALGOS:
        for tau in TAUS_E6:
            pairs = [(eval_dir(sd, "test", tau, 5), eval_dir(sd, "test", "off", 5)) for sd in drl[al]]
            pairs = [p for p in pairs if (p[0] / "values.csv").exists() and (p[1] / "values.csv").exists()]
            if pairs:
                e6.append(boot_row(A.paired_difference(stack([p[0] for p in pairs])[0], stack([p[1] for p in pairs])[0], block=block, B=B, seed=8),
                                   family="E6", contrast=f"DRL {al.upper()}: rule tau={tau} - rule off (same models)", n_runs=len(pairs)))
    on_b = baseline_dir(root, "test", 5, "train_p99", "buy_and_hold_reenter")
    if (on_b / "values.csv").exists():
        e6.append(boot_row(A.paired_difference(stack([on_b])[0], stack([ref_dir])[0], block=block, B=B, seed=8),
                           family="E6", contrast="buy_and_hold_reenter tau=train_p99 - buy_and_hold rule off", n_runs=1))
    write(pd.DataFrame(e6), out, "R2_E6_rule_thresholds", "E6: rule effect at other thresholds (exploratory)", ["Unadjusted p-values."], stamp, prov)

    # ---------------- E7 descriptive
    bh = describe(ref_dir)
    e7 = []
    for pol in DESCRIPTIVE_BASELINES:
        bd = baseline_dir(root, "test", 5, "off", pol)
        if (bd / "values.csv").exists():
            e7.append({"family": "E7", "series": pol, "n_runs": 1, **describe(bd)})
    for k, (_, dirs) in G.items():
        ds = pd.DataFrame([describe(d) for d in dirs])
        row = {"family": "E7", "series": k, "n_runs": len(dirs)}
        for c in ds.columns:
            row[c] = float(ds[c].mean())
            row[f"{c}_sd_runs"] = float(ds[c].std(ddof=1)) if len(ds) > 1 else np.nan
            row[f"delta_{c}_vs_bh"] = float(ds[c].mean() - bh[c])
        e7.append(row)
    write(pd.DataFrame(e7), out, "R2_E7_descriptive", "E7: descriptive statistics, test window, 5 bps, rule off", [
        "cagr from first to last close; max_drawdown on closes; turnover_ann = 252 x mean(traded notional / open value), two-sided; "
        "cost_drag_ann = 252 x mean(cost / open value). Agents: mean over runs, sd over runs, and mean minus buy-and-hold."], stamp, prov)

    # ---------------- DRL training table
    tr = []
    for al in ALGOS:
        for sd in drl[al]:
            log = llm_report.read_jsonl(sd / "train_log.jsonl")
            if log:
                tr.append({"algo": al, "seed": sd.name, "timesteps_done": log[-1].get("timesteps_done"), "calls": len(log),
                           "resumed_from": ";".join(str(x.get("resumed_from")) for x in log), "device": log[-1].get("device"),
                           "wall_h": sum(x.get("wall_s_this_call", 0) for x in log) / 3600})
    write(pd.DataFrame(tr), out, "R2_drl_training", "DRL trainings", ["Every resume is listed (resumed runs are deterministic given their "
          "resume points but not bit-identical to uninterrupted runs)."], stamp, prov)

    pv = pd.DataFrame([{**prov, "B": B, "block": block, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "problems": len(problems)}])
    write(pv, out, "R2_provenance", "Provenance", (problems[:200] if problems else ["no problems: batch complete and consistent"]), stamp, {})
    print(fam.round(3).to_string())
    if problems:
        print(f"\n{len(problems)} problems (technical check): see R2_provenance.md")


if __name__ == "__main__":
    main()
