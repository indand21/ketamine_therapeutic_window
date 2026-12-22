"""Convergence of the variance-based sensitivity analysis, on one large seeded run.

Why this exists
---------------
scripts/run_sobol.py reported indices at base samples of 64 to 512, with
second-order indices at 256.  A referee pointed out, correctly, three things:

  * the share of variance arising from interactions is 1 - sum(S1), not
    1 - sum(S1)/sum(ST); the total-order sum counts each interaction once per
    factor taking part in it and is not a normalising constant;
  * the ordering of individual total-order indices changed between sample
    sizes; and
  * the second-order indices came from a single base sample of 256.

The output is heavy tailed (the toxic term spans orders of magnitude over the
ranges varied), so the estimators converge slowly.  This script therefore runs
one Saltelli design at a base sample of 4096 with second-order terms, with a
fixed seed, and analyses nested subsets of it (256, 512, ..., 4096) so that
the convergence sequence comes from a single design.  It reports

  * first- and total-order indices with bootstrap intervals at every size;
  * the interaction share 1 - sum(S1) with a bootstrap interval;
  * how stable the ranking of the total-order indices is under resampling;
  * second-order indices with intervals, and which exclude zero; and
  * the same on log-injury, where the tail does not dominate.

Nothing about the model or the problem definition changes: the 14 factors and
their bounds are imported from run_sobol.py, which remains their only
definition.

Cost
----
The injury layer is evaluated with the exact decomposition of Proposition 1,
so the differential equations depend only on the eight upstream factors.  In a
Saltelli design most rows differ from a neighbour in one downstream
coefficient only, so the upstream solution is computed once per distinct
upstream vector and reused: 18 solves per base point instead of 30.  A
self-test checks that this gives the same number as run_sobol.forward.

Run with:  PYTHONPATH=. python scripts/run_sobol_convergence.py
           PYTHONPATH=. python scripts/run_sobol_convergence.py --analyze-only
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from SALib.sample import sobol as sobol_sample
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_sobol as base  # noqa: E402  (the one definition of the problem)

from src.l1_pk import L1Model, DosingRegimen, InfusionSegment  # noqa: E402
from src.l1_pk.config import default_parameters, Clearances, Flows  # noqa: E402
from src.l2_occupancy import simulate_occupancy  # noqa: E402
from src.l2_occupancy.model import NMDARParams, L2Params  # noqa: E402
from src.l2_occupancy.p_open import POpenParams  # noqa: E402
from src.l3a_sd import DEFAULT_SD_PARAMS  # noqa: E402
from src.l3b_nrhypo import simulate_nrhypo, DEFAULT_NRHYPPO_PARAMS  # noqa: E402
from src.numeric_compat import trapezoid  # noqa: E402

RESULTS = Path("results")
CACHE = RESULTS / "_sobol_convergence_cache"

PROBLEM = base.PROBLEM
NAMES = PROBLEM["names"]
D = len(NAMES)
N_UPSTREAM = 8            # the first eight factors enter layers 1 and 2
N_BASE = 4096
BLOCK = 256               # base points evaluated and saved per block
SEED = 20261222
SIZES = (256, 512, 1024, 2048, 4096)
N_BOOT = 2000
ROWS_PER_BASE = 2 * D + 2


# ---------------------------------------------------------------------------
# Forward model, split at the point where the coefficients enter
# ---------------------------------------------------------------------------

def upstream(xu):
    """Layers 1 and 2 and the glutamate state, for one upstream vector."""
    (cl_out_hnk, q_per, cl_in_s, cl_out_s,
     k_on_s_pyr, k_on_s_int, k_off_pyr, k_off_int) = xu
    p = default_parameters()
    cl = p.clearances
    p = replace(
        p,
        flows=Flows(Q_per=q_per),
        clearances=Clearances(
            CL_in={"S": cl_in_s, "R": cl_in_s},
            CL_out={"S": cl_out_s, "R": cl_out_s},
            CL_ecf_in=cl.CL_ecf_in, CL_ecf_out=cl.CL_ecf_out,
            CL_met_NK=cl.CL_met_NK, CL_other_parent=cl.CL_other_parent,
            CL_met_HNK=cl.CL_met_HNK, CL_other_NK=cl.CL_other_NK,
            CL_out_HNK=cl_out_hnk,
            bbb_speed_factor=cl.bbb_speed_factor,
        ),
    )
    reg = DosingRegimen(
        infusions=[InfusionSegment(start=0.0, end=0.667,
                                   rate=base.DOSE * base.WEIGHT / 0.667)],
        s_fraction=0.5,
    )
    t = np.linspace(0.0, base.T_END, base.N_POINTS)
    r1 = L1Model(p).simulate(reg, base.T_END, t_eval=t)
    if not r1.success:
        return None
    l2 = L2Params(
        nmdar=NMDARParams(
            k_on_S={"pyr": k_on_s_pyr, "int": k_on_s_int},
            k_on_R={"pyr": k_on_s_pyr * 0.77, "int": k_on_s_int * 0.77},
            k_off={"pyr": k_off_pyr, "int": k_off_int},
        ),
        p_open=POpenParams(),
    )
    r2 = simulate_occupancy(t, r1.brain_ecf("KET_S"), r1.brain_ecf("KET_R"), l2)
    r3b = simulate_nrhypo(t, r2["int"], DEFAULT_NRHYPPO_PARAMS)
    glu = np.clip((r3b["Glu"] - DEFAULT_NRHYPPO_PARAMS.Glu_0)
                  / DEFAULT_NRHYPPO_PARAMS.Glu_max, 0.0, 1.0)
    return t, r2["pyr"], r2["int"], glu


def downstream(traj, xd):
    """Terminal injury from stored trajectories: the decomposition of Prop. 1."""
    t, B_pyr, B_int, glu = traj
    b_int_thresh, g_gain, gamma, alpha, beta, kappa = xd
    sd = DEFAULT_SD_PARAMS
    b_crit = float(np.clip((sd.K_peak / sd.K_thr_0 - 1.0) / kappa, 0.0, 1.0))
    if b_crit <= 0:
        lam = np.full_like(B_pyr, sd.lambda_SD_0)
    else:
        lam = sd.lambda_SD_0 * np.maximum(0.0, 1.0 - B_pyr / b_crit)
    dur = sd.D_SD_0 / (1.0 + sd.kappa_D * B_pyr)
    phi = lam * dur * (1.0 + glu)
    n_exp = DEFAULT_NRHYPPO_PARAMS.g_exponent
    P = trapezoid(phi, t)
    Q = trapezoid(B_pyr * phi, t)
    R = trapezoid(np.maximum(0.0, B_int - b_int_thresh) ** n_exp, t)
    return float(alpha * P - beta * Q + gamma * g_gain * R)


def _eval_group(args):
    """All rows sharing one upstream vector."""
    xu, rows_d = args
    try:
        traj = upstream(xu)
    except Exception:
        traj = None
    if traj is None:
        return np.full(len(rows_d), np.nan)
    return np.array([downstream(traj, xd) for xd in rows_d])


def evaluate(X, workers):
    """Evaluate every row of X, solving each distinct upstream vector once."""
    uniq, inverse = np.unique(X[:, :N_UPSTREAM], axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(len(uniq) + 1))
    jobs = [(uniq[g], X[order[bounds[g]:bounds[g + 1]], N_UPSTREAM:])
            for g in range(len(uniq))]
    Y = np.empty(len(X))
    if workers == 1:
        parts = [_eval_group(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_eval_group, jobs, chunksize=8))
    for g, part in enumerate(parts):
        Y[order[bounds[g]:bounds[g + 1]]] = part
    return Y, len(uniq)


def self_test(X, n=6):
    """The split forward model must reproduce run_sobol.forward."""
    rng = np.random.default_rng(SEED)
    worst = 0.0
    for i in rng.choice(len(X), size=n, replace=False):
        ref = base.forward(X[i])
        got = downstream(upstream(X[i, :N_UPSTREAM]), X[i, N_UPSTREAM:])
        worst = max(worst, abs(got - ref) / max(abs(ref), 1e-12))
    return worst


# ---------------------------------------------------------------------------
# Estimators (the ones SALib uses), written out so that sums can be bootstrapped
# ---------------------------------------------------------------------------

def split(Y):
    """Return A, B, AB, BA from a second-order Saltelli output vector."""
    Y = np.asarray(Y, dtype=float).reshape(-1, ROWS_PER_BASE)
    return Y[:, 0], Y[:, -1], Y[:, 1:D + 1], Y[:, D + 1:2 * D + 1]


def indices(A, B, AB, BA=None):
    """S1 and ST (Saltelli 2010), and S2 (Saltelli 2002) if BA is given."""
    var = np.var(np.r_[A, B])
    s1 = np.mean(B[:, None] * (AB - A[:, None]), axis=0) / var
    st = 0.5 * np.mean((A[:, None] - AB) ** 2, axis=0) / var
    if BA is None:
        return s1, st, None
    vjk = (BA.T @ AB) / len(A) - np.mean(A * B)          # [j, k]
    s2 = vjk / var - s1[:, None] - s1[None, :]
    return s1, st, s2


def analyse(Y, n_boot=N_BOOT, seed=SEED, second_order=True):
    """Indices with percentile bootstrap intervals over base points."""
    Y = np.asarray(Y, dtype=float)
    Y = (Y - Y.mean()) / Y.std()            # as SALib does
    A, B, AB, BA = split(Y)
    n = len(A)
    s1, st, s2 = indices(A, B, AB, BA if second_order else None)

    rng = np.random.default_rng(seed)
    b_s1 = np.empty((n_boot, D))
    b_st = np.empty((n_boot, D))
    b_s2 = np.empty((n_boot, D, D)) if second_order else None
    for b in range(n_boot):
        r = rng.integers(0, n, n)
        o1, ot, o2 = indices(A[r], B[r], AB[r], BA[r] if second_order else None)
        b_s1[b], b_st[b] = o1, ot
        if second_order:
            b_s2[b] = o2

    def ci(x):
        return np.percentile(x, [2.5, 97.5], axis=0)

    inter = 1.0 - b_s1.sum(axis=1)
    # How often each factor holds each rank among the total-order indices.
    ranks = np.argsort(np.argsort(-b_st, axis=1), axis=1)       # 0 = largest
    top = np.argsort(-st)
    out = {
        "n_base": int(n),
        "S1": s1.tolist(), "ST": st.tolist(),
        "S1_ci": ci(b_s1).T.tolist(), "ST_ci": ci(b_st).T.tolist(),
        "sum_S1": float(s1.sum()), "sum_ST": float(st.sum()),
        "sum_S1_ci": ci(b_s1.sum(axis=1)).tolist(),
        "interaction_share": float(1.0 - s1.sum()),
        "interaction_share_ci": ci(inter).tolist(),
        "ranking": [NAMES[k] for k in top],
        "prob_rank_1": {NAMES[k]: float(np.mean(ranks[:, k] == 0)) for k in top[:5]},
        "prob_top3_set_unchanged": float(np.mean(
            [set(np.argsort(-row)[:3]) == set(top[:3]) for row in b_st])),
        "prob_top3_order_unchanged": float(np.mean(
            [list(np.argsort(-row)[:3]) == list(top[:3]) for row in b_st])),
    }
    if second_order:
        lo, hi = ci(b_s2)
        pairs = []
        for j in range(D):
            for k in range(j + 1, D):
                pairs.append({"a": NAMES[j], "b": NAMES[k],
                              "S2": float(s2[j, k]),
                              "ci": [float(lo[j, k]), float(hi[j, k])],
                              "excludes_zero": bool(lo[j, k] > 0 or hi[j, k] < 0)})
        pairs.sort(key=lambda d: abs(d["S2"]), reverse=True)
        out["S2_pairs"] = pairs
        out["n_pairs_excluding_zero"] = int(sum(p["excludes_zero"] for p in pairs))
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run(workers):
    CACHE.mkdir(parents=True, exist_ok=True)
    X = sobol_sample.sample(PROBLEM, N_BASE, calc_second_order=True, seed=SEED)
    assert X.shape == (N_BASE * ROWS_PER_BASE, D)
    np.save(CACHE / "X.npy", X)

    err = self_test(X)
    print(f"self-test against run_sobol.forward: max relative difference {err:.2e}",
          flush=True)
    if err > 1e-9:
        raise RuntimeError("the split forward model does not reproduce run_sobol.forward")

    t0 = time.time()
    for b in range(N_BASE // BLOCK):
        path = CACHE / f"Y_{b:03d}.npy"
        if path.exists():
            continue
        rows = slice(b * BLOCK * ROWS_PER_BASE, (b + 1) * BLOCK * ROWS_PER_BASE)
        Y, n_unique = evaluate(X[rows], workers)
        np.save(path, Y)
        print(f"  block {b + 1:2d}/{N_BASE // BLOCK}: {Y.size} rows, "
              f"{n_unique} upstream solves, {int(np.isfinite(Y).sum())} valid, "
              f"{(time.time() - t0) / 60:.1f} min elapsed", flush=True)
    return err


def load():
    parts = []
    for b in range(N_BASE // BLOCK):
        path = CACHE / f"Y_{b:03d}.npy"
        if not path.exists():
            break
        parts.append(np.load(path))
    return np.concatenate(parts) if parts else np.empty(0)


def summarise(self_test_error=None):
    Y = load()
    n_done = Y.size // ROWS_PER_BASE
    if n_done == 0:
        raise SystemExit("no evaluations found; run without --analyze-only first")
    if not np.all(np.isfinite(Y)):
        raise RuntimeError(f"{int((~np.isfinite(Y)).sum())} failed evaluations")
    print(f"analysing {n_done} base points ({Y.size} evaluations)")

    sequence = []
    for n in SIZES:
        if n > n_done:
            break
        res = analyse(Y[:n * ROWS_PER_BASE])
        sequence.append(res)
        lo, hi = res["interaction_share_ci"]
        print(f"  N={n:5d}  sum S1 = {res['sum_S1']:.3f}  interaction share "
              f"{res['interaction_share']:.3f} ({lo:.3f} to {hi:.3f})  "
              f"top 3: {', '.join(res['ranking'][:3])}  "
              f"P(order unchanged) = {res['prob_top3_order_unchanged']:.2f}")

    stability = []
    for a, b in zip(sequence[:-1], sequence[1:]):
        stability.append({
            "from_n_base": a["n_base"], "to_n_base": b["n_base"],
            "spearman_rank_correlation": float(
                spearmanr(a["ST"], b["ST"]).correlation),
            "max_abs_change_in_ST": float(
                np.max(np.abs(np.array(a["ST"]) - np.array(b["ST"])))),
            "top3_same_set": set(a["ranking"][:3]) == set(b["ranking"][:3]),
            "top3_same_order": a["ranking"][:3] == b["ranking"][:3],
        })

    final = sequence[-1]
    print("  total-order indices at the largest sample:")
    for k in np.argsort(-np.array(final["ST"])):
        print(f"    {NAMES[k]:14s} S1 = {final['S1'][k]:+.3f} "
              f"({final['S1_ci'][k][0]:+.3f} to {final['S1_ci'][k][1]:+.3f})   "
              f"ST = {final['ST'][k]:.3f} "
              f"({final['ST_ci'][k][0]:.3f} to {final['ST_ci'][k][1]:.3f})")
    print(f"  second-order pairs whose interval excludes zero: "
          f"{final['n_pairs_excluding_zero']} of {len(final['S2_pairs'])}")
    for p in final["S2_pairs"][:8]:
        print(f"    {p['a']:14s} x {p['b']:14s} S2 = {p['S2']:+.3f} "
              f"({p['ci'][0]:+.3f} to {p['ci'][1]:+.3f})")

    if np.all(Y > 0):
        log_final = analyse(np.log(Y), second_order=False)
        lo, hi = log_final["interaction_share_ci"]
        print(f"  log-injury: sum S1 = {log_final['sum_S1']:.3f}, interaction "
              f"share {log_final['interaction_share']:.3f} ({lo:.3f} to {hi:.3f}); "
              f"ranking {', '.join(log_final['ranking'][:5])}")
    else:
        log_final = None

    out = {
        "output": "net_injury_at_0.5_mgkg",
        "design": {"n_base": int(n_done), "seed": SEED,
                   "n_evaluations": int(Y.size), "second_order": True,
                   "bootstrap_resamples": N_BOOT,
                   "interval": "95% percentile bootstrap over base points",
                   "nested": "each smaller size is the leading subset of one design"},
        "param_names": NAMES,
        "param_labels": [base.LABELS[n] for n in NAMES],
        "bounds": PROBLEM["bounds"],
        "output_distribution": {
            "min": float(Y.min()), "median": float(np.median(Y)),
            "mean": float(Y.mean()), "max": float(Y.max()),
            "skewness": float(((Y - Y.mean()) ** 3).mean() / Y.std() ** 3)},
        "sequence": sequence,
        "stability": stability,
        "final": final,
        "log_injury": log_final,
        "self_test_max_relative_difference": self_test_error,
    }
    (RESULTS / "sobol_convergence.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"  saved {RESULTS / 'sobol_convergence.json'}")


if __name__ == "__main__":
    err = None
    if "--analyze-only" not in sys.argv:
        workers = max(1, (os.cpu_count() or 2) - 2)
        for a in sys.argv[1:]:
            if a.startswith("--workers="):
                workers = int(a.split("=")[1])
        print(f"Sobol convergence run: base sample {N_BASE}, {D} factors, "
              f"{workers} worker processes", flush=True)
        err = run(workers)
    summarise(err)
