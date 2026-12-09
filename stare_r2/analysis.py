"""Inference for STARE (protocol stare-r2-v4).

Input: daily simple returns on the shared test calendar,
  agent:     array (S, T)  one row per seed / LLM run
  reference: array (T,)    buy-and-hold (deterministic)
Estimand: theta = mean_s SR(agent_s) - SR(reference), SR annualized, rf = 0.
Seeds/runs are never concatenated as time observations.

The v3 functions below (joint_bootstrap, joint_bootstrap_difference, ...) are kept unchanged for reference and for
the v3 regression tests; the batch analysis of v4 uses `contrast_bootstrap` (section "protocol v4") and the primary
convention named in the manifest.  The v3 joint bootstrap double-counts the run-specific path noise, which makes it
conservative when runs differ mostly by that noise; its `mde80` key is a single-test normal approximation, not a bound.
Size, coverage and Monte Carlo error of every convention: STARE audit/resubmission/round3_frank/CALIBRATION.md.
"""
from __future__ import annotations

import numpy as np

ANN = np.sqrt(252.0)


def sharpe_rows(x: np.ndarray) -> np.ndarray:
    """Annualized Sharpe of each row.  A row with zero variance has SR = 0 when its mean is 0 (a portfolio held
    in cash, e.g. an LLM run that stays in cash or falls back on every decision); a constant NON-zero return has no
    defined Sharpe and raises.  Non-finite inputs raise."""
    x = np.atleast_2d(np.asarray(x, float))
    if not np.isfinite(x).all():
        raise ValueError("non-finite returns")
    m, sd = x.mean(axis=-1), x.std(axis=-1, ddof=1)
    zero = sd <= 1e-10 * np.abs(m)          # numerically constant (exactly 0 for a cash series)
    if np.any(zero & (m != 0)):
        raise ValueError("constant non-zero return series: Sharpe undefined")
    out = np.zeros_like(m)
    out[~zero] = m[~zero] / sd[~zero] * ANN
    return out


def _finite(th, stars):
    if not np.isfinite(th) or not np.all(np.isfinite(stars)):
        raise ValueError("non-finite statistic in the bootstrap")


def circular_block_indices(rng, T: int, block: int, B: int) -> np.ndarray:
    nb = int(np.ceil(T / block))
    st = rng.integers(0, T, size=(B, nb))
    return ((st[:, :, None] + np.arange(block)[None, None, :]) % T).reshape(B, nb * block)[:, :T]


def pw_block(series: list[np.ndarray]) -> int:
    """One block length for every contrast: the largest Politis-White (circular) estimate over the given series
    (buy-and-hold and each agent's mean series), rounded up.  Constant series carry no dependence and are skipped."""
    from arch.bootstrap import optimal_block_length
    import pandas as pd
    vals = []
    for s in series:
        s = np.asarray(s, float)
        if np.std(s) == 0:
            continue
        b = float(optimal_block_length(pd.Series(s))["circular"].iloc[0])
        if not np.isfinite(b):
            raise ValueError("Politis-White block length is not finite")
        vals.append(b)
    return int(max(1, np.ceil(max(vals)))) if vals else 1


def theta_hat(agent: np.ndarray, ref: np.ndarray) -> float:
    return float(sharpe_rows(agent).mean() - sharpe_rows(ref)[0])


def joint_bootstrap(agent: np.ndarray, ref: np.ndarray, block: int, B: int = 10_000, seed: int = 0) -> dict:
    agent = np.atleast_2d(np.asarray(agent, float))
    ref = np.asarray(ref, float)
    S, T = agent.shape
    rng = np.random.default_rng(seed)
    idx_t = circular_block_indices(rng, T, block, B)
    idx_s = rng.integers(0, S, size=(B, S))
    th = theta_hat(agent, ref)
    stars = np.empty(B)
    sr_ref = sharpe_rows(ref[idx_t])                                  # (B,)
    for b in range(B):
        a = agent[idx_s[b]][:, idx_t[b]]
        stars[b] = sharpe_rows(a).mean() - sr_ref[b]
    _finite(th, stars)
    # components (same B replicates): seeds/runs only, time blocks only
    seed_only = np.array([sharpe_rows(agent[idx_s[b]]).mean() for b in range(B)]) - sharpe_rows(ref)[0]
    time_only = np.array([sharpe_rows(agent[:, idx_t[b]]).mean() - sr_ref[b] for b in range(B)])
    se = float(stars.std(ddof=1))
    return {"theta": th, "ci95": [float(np.quantile(stars, 0.025)), float(np.quantile(stars, 0.975))],
            "p_two_sided": float((np.sum(np.abs(stars - th) >= abs(th)) + 1) / (B + 1)), "se": se,
            "mde80": (1.959964 + 0.841621) * se, "sd_seed_component": float(seed_only.std(ddof=1)),
            "sd_time_component": float(time_only.std(ddof=1)), "S": S, "T": T, "block": block, "B": B}


def joint_bootstrap_difference(a1: np.ndarray, a2: np.ndarray, block: int, B: int = 10_000, seed: int = 0) -> dict:
    """theta = mean_s SR(a1_s) - mean_s SR(a2_s); independent run resampling within each group, shared time blocks."""
    a1, a2 = np.atleast_2d(a1), np.atleast_2d(a2)
    T = a1.shape[1]
    rng = np.random.default_rng(seed)
    idx_t = circular_block_indices(rng, T, block, B)
    th = float(sharpe_rows(a1).mean() - sharpe_rows(a2).mean())
    stars = np.empty(B)
    for b in range(B):
        s1 = rng.integers(0, a1.shape[0], a1.shape[0])
        s2 = rng.integers(0, a2.shape[0], a2.shape[0])
        stars[b] = sharpe_rows(a1[s1][:, idx_t[b]]).mean() - sharpe_rows(a2[s2][:, idx_t[b]]).mean()
    _finite(th, stars)
    se = float(stars.std(ddof=1))
    return {"theta": th, "ci95": [float(np.quantile(stars, 0.025)), float(np.quantile(stars, 0.975))],
            "p_two_sided": float((np.sum(np.abs(stars - th) >= abs(th)) + 1) / (B + 1)), "se": se,
            "mde80": (1.959964 + 0.841621) * se, "block": block, "B": B}


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def joint_bootstrap_family_difference(g1: list[np.ndarray], g2: list[np.ndarray], block: int, B: int = 10_000, seed: int = 0) -> dict:
    """theta = mean_agents(mean_runs SR) of family 1 - same for family 2.
    Runs are resampled WITHIN each agent (stratified); one set of circular time blocks per replicate for all series."""
    g1 = [np.atleast_2d(x) for x in g1]
    g2 = [np.atleast_2d(x) for x in g2]
    T = g1[0].shape[1]
    rng = np.random.default_rng(seed)
    idx_t = circular_block_indices(rng, T, block, B)
    fam = lambda gs: float(np.mean([sharpe_rows(x).mean() for x in gs]))
    th = fam(g1) - fam(g2)
    stars = np.empty(B)
    for b in range(B):
        f = lambda gs: np.mean([sharpe_rows(x[rng.integers(0, x.shape[0], x.shape[0])][:, idx_t[b]]).mean() for x in gs])
        stars[b] = f(g1) - f(g2)
    _finite(th, stars)
    se = float(stars.std(ddof=1))
    return {"theta": th, "ci95": [float(np.quantile(stars, 0.025)), float(np.quantile(stars, 0.975))],
            "p_two_sided": float((np.sum(np.abs(stars - th) >= abs(th)) + 1) / (B + 1)), "se": se,
            "mde80": (1.959964 + 0.841621) * se, "block": block, "B": B}


def joint_bootstrap_paired_difference(a_on: np.ndarray, a_off: np.ndarray, block: int, B: int = 10_000, seed: int = 0) -> dict:
    """theta = mean_s [SR(a_on_s) - SR(a_off_s)] for the SAME models s evaluated two ways (rule on/off).
    Seeds resampled once per replicate (pairing kept); shared circular time blocks."""
    a_on, a_off = np.atleast_2d(a_on), np.atleast_2d(a_off)
    S, T = a_on.shape
    rng = np.random.default_rng(seed)
    idx_t = circular_block_indices(rng, T, block, B)
    th = float((sharpe_rows(a_on) - sharpe_rows(a_off)).mean())
    stars = np.empty(B)
    for b in range(B):
        s = rng.integers(0, S, S)
        stars[b] = (sharpe_rows(a_on[s][:, idx_t[b]]) - sharpe_rows(a_off[s][:, idx_t[b]])).mean()
    _finite(th, stars)
    se = float(stars.std(ddof=1))
    return {"theta": th, "ci95": [float(np.quantile(stars, 0.025)), float(np.quantile(stars, 0.975))],
            "p_two_sided": float((np.sum(np.abs(stars - th) >= abs(th)) + 1) / (B + 1)), "se": se,
            "mde80": (1.959964 + 0.841621) * se, "block": block, "B": B}


# ====================================================================== protocol v4: one engine for every contrast
# A contrast is theta = sum_g w_g * mean_s SR(x_{g,s}) over groups g (an agent's runs/seeds, or a reference with one
# row).  Groups sharing a `pair` label share the run/seed index (rule on/off of the same models).
#
# Variance of theta_hat (runs x time).  SR_s(path) = SR_s(inf) + (1/T) sum_t psi_{s,t} + o(1/sqrt T), with psi the
# Sharpe influence series.  Var(theta_hat) = sum_u Var_s(c_s(inf)) / S_u + Var_path(averaged contrast), where c_s are
# the run-level contributions of resampling unit u.  The sample between-run variance Var_s(c_s(path)) ALSO contains the
# run-specific path noise (variance sigma_eps^2 per run), which the averaged influence series already carries: counting
# it in both places double-counts it.  This is why the v3 joint bootstrap is conservative when runs differ mostly by
# idiosyncratic noise.  The corrected between-run part subtracts the estimated path noise:
#     v_u = max(0, Var_s(c_s) - (1/(S-1)) sum_s LRV(psi^c_s - mean_s psi^c_s) / T) / S
# and the corrected standard error is se_adj^2 = sum_u v_u + LRV(mean influence) / T.
#
# Conventions computed from the same replicates (calibrated in round3_frank/CALIBRATION.md; the protocol manifest
# names the primary one; the others are sensitivity analyses):
#   percentile    v3: joint replicates (runs with replacement x ONE set of circular time blocks); percentile interval;
#                 centred p = #{|theta* - theta_hat| >= |theta_hat|}
#   normal_boot   theta_hat +- z * SD(theta*) from the joint replicates; p = 2 Phi(-|theta_hat| / SD(theta*))
#   stud_joint    symmetric bootstrap-t on the joint replicates; se uncorrected (double-counts the run path noise)
#   hac_normal    theta_hat +- z * se_adj (no resampling); p = 2 Phi(-|theta_hat| / se_adj)
#   stud_time     symmetric bootstrap-t whose critical value comes from TIME-ONLY replicates (runs fixed, studentized by
#                 the time part), applied to se_adj; p = #{|t*| >= |theta_hat| / se_adj}
#   hac_satt      theta_hat +- t_{0.975, df} * se_adj with a Welch-Satterthwaite df: each resampling unit's corrected
#                 between-run part has S_u - 1 df, the time part is treated as having infinite df (so df -> infinity when
#                 the time part dominates; for a single-unit contrast df -> S - 1 when the between-run part dominates, for
#                 a multi-unit contrast such as H2 df lies between min S_u - 1 and sum (S_u - 1)); p from the same t(df)
# Long-run variances: Bartlett (Newey-West) weights over lags 0..block-1 on the original sample; on bootstrap samples
# the block-sum estimator of the resampled blocks (as Goetze-Kuensch and Ledoit-Wolf 2008 recommend for studentizing
# block-bootstrap data).  stud_joint / stud_time adapt the studentized circular block bootstrap of Ledoit and Wolf (2008)
# to runs x time; they are NOT their two-portfolio test, and they differ from it in three further ways: the block
# length is the Politis-White estimate on returns (not their calibration), Bartlett weights replace prewhitened QS, and
# in stud_time the between-run share of the variance is analytic, not bootstrapped.  Interval and p-value agree for
# normal_boot, hac_normal and hac_satt, and for the studentized conventions up to bootstrap discreteness (1/B); for
# percentile they can disagree near the boundary.  A studentized critical value can be infinite (replicates with a
# zero SE and a non-zero deviation); the interval is then reported as unbounded and flagged, never as NaN.

Z975 = 1.959963984540054
Z80 = 0.8416212335729143
CONVENTIONS = ["percentile", "normal_boot", "stud_joint", "hac_normal", "stud_time", "hac_satt"]
DEGENERATE_TOL = 1e-9          # Sharpe units: contrasts and SEs below this are numerically zero (identical series)


def sharpe_influence(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Annualized Sharpe of each row (last axis = time) and its influence series psi_t (SR_hat - SR ~ mean_t psi_t).
    psi uses ddof=0 moments, so it averages to zero exactly.  A zero-variance row has SR 0 and psi 0 (cash); a
    constant NON-zero row raises (Sharpe undefined)."""
    x = np.asarray(x, float)
    if not np.isfinite(x).all():
        raise ValueError("non-finite returns")
    T = x.shape[-1]
    m = x.mean(axis=-1, keepdims=True)
    d = x - m
    v0 = (d * d).mean(axis=-1, keepdims=True)
    sd1 = np.sqrt(v0 * T / (T - 1))
    zero = sd1 <= 1e-10 * np.abs(m)
    zero |= v0 == 0
    if np.any(zero & (m != 0)):
        raise ValueError("constant non-zero return series: Sharpe undefined")
    s0 = np.where(zero, 1.0, np.sqrt(v0))
    srd = np.where(zero, 0.0, m / s0)
    psi = np.where(zero, 0.0, ANN * (d / s0 - 0.5 * srd * (d * d / (s0 * s0) - 1.0)))
    sr = np.where(zero, 0.0, m / np.where(zero, 1.0, sd1) * ANN)[..., 0]
    return sr, psi


def bartlett_lrv(psi: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West long-run variance of mean-zero series (last axis = time), Bartlett weights 1 - j/lags, j < lags."""
    psi = np.asarray(psi, float)
    T = psi.shape[-1]
    out = (psi * psi).sum(axis=-1) / T
    for j in range(1, max(1, int(lags))):
        if j >= T:
            break
        out = out + 2.0 * (1.0 - j / lags) * (psi[..., j:] * psi[..., :-j]).sum(axis=-1) / T
    return np.maximum(out, 0.0)


def _blocksum_lrv(psi: np.ndarray, block: int) -> np.ndarray:
    """Block-sum long-run variance of block-resampled series (last axis = time, blocks of `block` in order)."""
    T = psi.shape[-1]
    nb = int(np.ceil(T / block))
    pad = np.zeros(psi.shape[:-1] + (nb * block,))
    pad[..., :T] = psi
    z = pad.reshape(psi.shape[:-1] + (nb, block)).sum(axis=-1)
    return (z * z).sum(axis=-1) / T


def _design(groups):
    G, units, T = [], {}, None
    for i, g in enumerate(groups):
        x = np.atleast_2d(np.asarray(g["x"], float))
        T = x.shape[1] if T is None else T
        if x.shape[1] != T:
            raise ValueError("all series must share the calendar")
        u = g.get("pair", f"_g{i}")
        if u in units and units[u] != x.shape[0]:
            raise ValueError("paired groups must have the same number of runs")
        units[u] = x.shape[0]
        G.append((x, float(g["w"]), u))
    return G, units, T


def _seed_variances(srs, psis, G, units, T, block, corrected: bool, parts: list | None = None):
    """Between-run part of Var(theta_hat): sum over units of Var_s(c_s)/S, optionally minus the run path noise.
    parts, if given, receives (v_u / S_u, S_u) per unit (for the Satterthwaite df)."""
    v = 0.0
    for u, S in units.items():
        if S < 2:
            continue
        c = sum(w * srs[i] for i, (x, w, uu) in enumerate(G) if uu == u)            # (..., S)
        vu = np.var(c, axis=-1, ddof=1)
        if corrected:
            pc = sum(w * psis[i] for i, (x, w, uu) in enumerate(G) if uu == u)       # (..., S, T)
            dev = pc - pc.mean(axis=-2, keepdims=True)
            noise = bartlett_lrv(dev, block).sum(axis=-1) / (S - 1) / T
            vu = np.maximum(vu - noise, 0.0)
        v = v + vu / S
        if parts is not None:
            parts.append((vu / S, S))
    return v


def _p_normal(z: float) -> float:
    from math import erfc, sqrt
    return float(erfc(abs(z) / sqrt(2.0)))


def contrast_bootstrap(groups: list[dict], block: int, B: int = 10_000, seed: int = 0, chunk: int = 250) -> dict:
    """groups: [{"x": (S,T) returns, "w": weight, "pair": optional label}].  Returns theta, the six conventions
    (ci95_<conv>, p_<conv>), se_adj (corrected analytic SE) and its run/time parts, se_uncorrected, se_boot (SD of the
    joint theta*), the v3-style components (SD of runs-only and time-only replicates) and mde80_normal =
    (z_0.975 + z_0.8) * se_adj (a single-test normal approximation: not adjusted for Holm, not a guaranteed bound).
    A degenerate contrast (zero SE and theta = 0, e.g. identical series) gets p = 1 and a zero-width interval."""
    G, units, T = _design(groups)
    srs, psis = {}, {}
    for i, (x, w, u) in enumerate(G):
        srs[i], psis[i] = sharpe_influence(x)
    theta = float(sum(w * srs[i].mean() for i, (x, w, u) in enumerate(G)))
    psibar = sum(w * psis[i].mean(axis=0) for i, (x, w, u) in enumerate(G))
    v_time = float(bartlett_lrv(psibar, block)) / T
    v_seed_raw = float(_seed_variances(srs, psis, G, units, T, block, corrected=False))
    unit_parts: list = []
    v_seed_adj = float(_seed_variances(srs, psis, G, units, T, block, corrected=True, parts=unit_parts))
    den = sum(float(vp) ** 2 / (S_ - 1) for vp, S_ in unit_parts)
    df_satt = (v_seed_adj + v_time) ** 2 / den if den > 0 else float("inf")
    se_raw, se_adj = float(np.sqrt(v_seed_raw + v_time)), float(np.sqrt(v_seed_adj + v_time))
    rng = np.random.default_rng(seed)
    idx_t = circular_block_indices(rng, T, block, B)
    idx_u = {u: rng.integers(0, S, size=(B, S)) for u, S in units.items()}
    th_j, se_j, th_t, se_t = (np.empty(B) for _ in range(4))
    for lo in range(0, B, chunk):
        hi = min(B, lo + chunk)
        it = idx_t[lo:hi]
        for joint in (True, False):
            acc, pb, srb = 0.0, np.zeros((hi - lo, T)), {}
            for i, (x, w, u) in enumerate(G):
                xs = x[idx_u[u][lo:hi]] if joint else np.broadcast_to(x[None], (hi - lo,) + x.shape)
                xs = np.take_along_axis(xs, np.broadcast_to(it[:, None, :], xs.shape), axis=2)
                s_, p_ = sharpe_influence(xs)
                srb[i] = s_
                acc = acc + w * s_.mean(axis=1)
                pb += w * p_.mean(axis=1)
            vt = _blocksum_lrv(pb, block) / T
            if joint:
                th_j[lo:hi] = acc
                se_j[lo:hi] = np.sqrt(_seed_variances(srb, None, G, units, T, block, corrected=False) + vt)
            else:
                th_t[lo:hi] = acc
                se_t[lo:hi] = np.sqrt(vt)
    _finite(theta, th_j)
    _finite(theta, th_t)
    seed_only = np.array([sum(w * srs[i][idx_u[u][b]].mean() for i, (x, w, u) in enumerate(G)) for b in range(B)])
    se_boot = float(th_j.std(ddof=1))
    tiny = DEGENERATE_TOL
    out = {"theta": theta, "df_satterthwaite": df_satt, "se_adj": se_adj, "sd_seed_part_adj": float(np.sqrt(v_seed_adj)), "sd_time_part": float(np.sqrt(v_time)),
           "se_uncorrected": se_raw, "sd_seed_part_uncorrected": float(np.sqrt(v_seed_raw)), "se_boot": se_boot,
           "sd_seed_component": float(seed_only.std(ddof=1)), "sd_time_component": float(th_t.std(ddof=1)),
           "mde80_normal": (Z975 + Z80) * se_adj, "block": block, "B": B, "S": dict(units), "T": T}
    degenerate = se_adj <= tiny and se_boot <= tiny
    if (se_adj <= tiny or se_boot <= tiny) and not degenerate and abs(theta) > tiny:
        raise ValueError("theta != 0 with a zero standard error: statistic undefined")
    out["degenerate"] = bool(degenerate or (se_adj <= tiny and abs(theta) <= tiny))
    if out["degenerate"]:
        for c in CONVENTIONS:
            out[f"ci95_{c}"], out[f"p_{c}"] = [theta, theta], 1.0
        return out
    out["ci95_percentile"] = [float(np.quantile(th_j, 0.025)), float(np.quantile(th_j, 0.975))]
    out["p_percentile"] = float((np.sum(np.abs(th_j - theta) >= abs(theta)) + 1) / (B + 1))
    out["ci95_normal_boot"] = [theta - Z975 * se_boot, theta + Z975 * se_boot]
    out["p_normal_boot"] = _p_normal(theta / se_boot)
    out["ci95_hac_normal"] = [theta - Z975 * se_adj, theta + Z975 * se_adj]
    out["p_hac_normal"] = _p_normal(theta / se_adj)
    from scipy import stats as _st
    qt = float(_st.t.ppf(0.975, df_satt)) if np.isfinite(df_satt) else Z975
    out["ci95_hac_satt"] = [theta - qt * se_adj, theta + qt * se_adj]
    out["p_hac_satt"] = float(2 * _st.t.sf(abs(theta) / se_adj, df_satt)) if np.isfinite(df_satt) else _p_normal(theta / se_adj)

    def stud(stars, ses, se0, name):
        d = stars - theta
        t = np.where(ses > tiny, np.abs(d) / np.where(ses > tiny, ses, 1.0), np.where(np.abs(d) > tiny, np.inf, 0.0))
        q = float(np.quantile(t, 0.95, method="inverted_cdf"))          # an order statistic: never NaN, may be inf
        out[f"ci95_{name}"] = [theta - q * se0, theta + q * se0] if np.isfinite(q) else [-np.inf, np.inf]
        out[f"p_{name}"] = float((np.sum(t >= abs(theta) / se0) + 1) / (B + 1))
        out[f"q95_{name}"] = q
        out[f"unbounded_{name}"] = not np.isfinite(q)
    stud(th_j, se_j, se_raw, "stud_joint")
    stud(th_t, se_t, se_adj, "stud_time")
    return out


def vs_reference(agent: np.ndarray, ref: np.ndarray, **kw) -> dict:
    """H1/E1/E3-E5: mean over runs of SR(agent) - SR(reference)."""
    return contrast_bootstrap([{"x": agent, "w": 1.0}, {"x": np.atleast_2d(ref), "w": -1.0}], **kw)


def family_difference(g1: list[np.ndarray], g2: list[np.ndarray], **kw) -> dict:
    """H2: equal weight per agent within each family; runs resampled within each agent."""
    return contrast_bootstrap([{"x": x, "w": 1.0 / len(g1)} for x in g1] + [{"x": x, "w": -1.0 / len(g2)} for x in g2], **kw)


def paired_difference(a_on: np.ndarray, a_off: np.ndarray, **kw) -> dict:
    """H3/E6: the same models evaluated two ways; one run index per replicate for both."""
    return contrast_bootstrap([{"x": a_on, "w": 1.0, "pair": "p"}, {"x": a_off, "w": -1.0, "pair": "p"}], **kw)
