"""Structural sensitivity: what the conclusions depend on besides the coefficients.

Why this exists
---------------
The exhaustive sweep varies coefficients inside one model structure.  Two
referees asked what happens when the structure itself is varied, and named the
assumptions: the integration horizon, the convex toxic nonlinearity, the
resting-state gating of the channel, the preferential block of interneurons and
the saturating protective law.  Each is varied here, one at a time, with
everything else left as published.

Every variant leaves the upstream states independent of the eliminated
coefficients, so Proposition 1 holds in each of them and the same machinery
applies: the basis integrals are recomputed from the variant's trajectories,
the critical toxic weight follows in closed form, and the regimen ordering is
certified over the continuous coefficient box (scripts/run_certification.py).

Variants
--------
horizon      T = 12, 24 (published), 48 and 72 h, at a fixed time step
exponent     n = 1, 1.5, 2 (published) and 3 in the toxic rate
             [B_int - theta]_+^n, normalised to agree at a reference occupancy
linear       n = 1 with no threshold: does a protective range survive?
glutamate    the dynamic glutamate state of Eq. (8) drives the channel gate of
             Eq. (5), in two ways (see glutamate_trajectory)
selectivity  interneuron kinetics and gating moved toward the pyramidal values
protective   exponential fall of the event rate in place of the linear fall to
             a ceiling
time grid    the published results on time grids two to sixteen times finer

Run with:  PYTHONPATH=. python scripts/run_structural_sensitivity.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_identifiability as ident  # noqa: E402
import run_certification as cert  # noqa: E402

from src.l1_pk import L1Model, DosingRegimen  # noqa: E402
from src.l1_pk.config import default_parameters  # noqa: E402
from src.l2_occupancy import DEFAULT_L2_PARAMS  # noqa: E402
from src.l2_occupancy.model import NMDARParams, L2Params  # noqa: E402
from src.l2_occupancy.p_open import POpenParams, compute_sigma  # noqa: E402
from src.l3b_nrhypo import DEFAULT_NRHYPPO_PARAMS as NR  # noqa: E402

RESULTS = Path("results")
DOSES = ident.DOSE_GRID
NOM = ident.NOMINAL
A_NOM = NOM["beta"] / NOM["alpha"]
B_NOM = NOM["gamma"] * NOM["g_gain"] / NOM["alpha"]
DT = ident.T_END / (ident.N_POINTS - 1)        # published time step, h
NO_DRUG = DosingRegimen(boluses=[], s_fraction=0.5)


# ---------------------------------------------------------------------------
# A common summary, applied to every variant
# ---------------------------------------------------------------------------

def toxic_integral(pre, theta, n_exp, b_ref):
    """R with exponent n, scaled so every n gives the same rate at B = b_ref.

    [B - theta]_+^n (b_ref - theta)^(2 - n) equals (b_ref - theta)^2 at B = b_ref
    whatever n is, so the weight Gamma keeps its published meaning.
    """
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    if b_ref is None or n_exp == 2.0:
        return cert.R(pre, theta, n_exp)
    return cert.R(pre, theta, n_exp) * (b_ref - theta) ** (2.0 - n_exp)


def nominal_injury(pre, n_exp=2.0, b_ref=None, theta=None):
    P, Q = cert.PQ(pre, NOM["kappa"])
    th = NOM["theta"] if theta is None else theta
    return float(P[0] - A_NOM * Q[0]
                 + B_NOM * toxic_integral(pre, th, n_exp, b_ref)[0])


def dose_sets(doses, injury, untreated, tol=0.10):
    """Near-optimal and net-protective dose sets on the grid."""
    injury = np.asarray(injury)
    i_min = int(np.argmin(injury))
    near = doses[injury <= (1.0 + tol) * injury[i_min]]
    prot = doses[injury < untreated]
    # dose at which injury returns to the untreated value, by interpolation
    cross = None
    above = np.where((injury[:-1] < untreated) & (injury[1:] >= untreated))[0]
    if above.size:
        k = int(above[-1])
        cross = float(doses[k] + (untreated - injury[k])
                      * (doses[k + 1] - doses[k]) / (injury[k + 1] - injury[k]))
    return {
        "optimal_dose": float(doses[i_min]),
        "minimum_injury": float(injury[i_min]),
        "untreated_injury": float(untreated),
        "max_reduction_pct": float(100.0 * (untreated - injury[i_min]) / untreated),
        "near_optimal_10pct": [float(near.min()), float(near.max())] if near.size else None,
        "net_protective": [float(prot.min()), float(prot.max())] if prot.size else None,
        "net_protective_contiguous": bool(
            prot.size == 0 or np.all(np.diff(np.where(injury < untreated)[0]) == 1)),
        "net_protective_upper_interpolated": cross,
    }


def summarise(pre_dose, pre_bolus, pre_8h, pre_none, n_exp=2.0, b_ref=None,
              certify=True):
    """Nominal results, the critical weight and the certified ordering."""
    i_half = int(np.where(np.isclose(DOSES, 0.5))[0][0])
    injury = np.array([nominal_injury(p, n_exp, b_ref) for p in pre_dose])
    untreated = nominal_injury(pre_none, n_exp, b_ref)
    u_shaped, i_min = ident.classify(injury, DOSES)
    j_bolus = nominal_injury(pre_bolus, n_exp, b_ref)
    j_8h = nominal_injury(pre_8h, n_exp, b_ref)

    out = {
        "interior_optimum": bool(u_shaped),
        **dose_sets(DOSES, injury, untreated),
        "injury_at_0.5": {"bolus": j_bolus, "infusion_40min": float(injury[i_half]),
                          "infusion_8h": j_8h, "untreated": untreated},
        "bolus_minus_40min": j_bolus - float(injury[i_half]),
        "bolus_minus_8h": j_bolus - j_8h,
        "bolus_reduction_by_8h_pct": float(100.0 * (j_bolus - j_8h) / j_bolus),
        "peak_interneuron_occupancy": {
            "bolus": float(pre_bolus["B_int"].max()),
            "infusion_40min": float(pre_dose[i_half]["B_int"].max()),
            "infusion_8h": float(pre_8h["B_int"].max())},
        "dose_response": injury.tolist(),
    }

    # critical weight on the published kappa-theta-beta grid, in closed form
    kg, tg, ag = ident.KAPPA_GRID, ident.THETA_GRID, ident.BETA_RATIO_GRID
    Pg = np.array([cert.PQ(p, kg)[0] for p in pre_dose])
    Qg = np.array([cert.PQ(p, kg)[1] for p in pre_dose])
    Rg = np.array([toxic_integral(p, tg, n_exp, b_ref) for p in pre_dose])
    crit = np.array([[cert.critical_weight(Pg[:, i], Qg[:, i], Rg[:, j], ag)[0]
                      for j in range(len(tg))] for i in range(len(kg))])
    ik = int(np.argmin(np.abs(kg - NOM["kappa"])))
    it = int(np.argmin(np.abs(tg - NOM["theta"])))
    lo, hi, half_line = cert.critical_weight_set(Pg[:, ik], Qg[:, ik], Rg[:, it],
                                                 A_NOM)
    c_nom = lo if lo is not None else float("inf")
    finite = crit[np.isfinite(crit)]
    out["critical_weight"] = {
        "nominal": c_nom if np.isfinite(c_nom) else None,
        "upper_end": hi,
        "half_line": half_line,
        "interior_optimum_at_the_assumed_weight": bool(out["interior_optimum"]),
        "toxic_injury_at_the_lowest_dose": float(Rg[0, it]),
        "median": float(np.median(finite)) if finite.size else None,
        "min": float(finite.min()) if finite.size else None,
        "max": float(finite.max()) if finite.size else None,
        "frac_triples_with_a_finite_critical_weight": float(np.mean(np.isfinite(crit))),
        "frac_triples_below_assumed": float(np.mean(crit < B_NOM)),
    }

    if certify:
        keys = ("vertex_min", "certified_lower_bound", "certified_positive",
                "grid_fraction_ordering_holds", "theta_range_with_negative_dR",
                "smallest_weight_at_which_ordering_can_reverse")
        c40 = cert.certify_ordering(pre_bolus, pre_dose[i_half], n_exp)
        c8 = cert.certify_ordering(pre_bolus, pre_8h, n_exp)
        out["ordering_bolus_vs_40min"] = {k: c40[k] for k in keys}
        out["ordering_bolus_vs_8h"] = {k: c8[k] for k in keys}
    return out


def trajectories(make, n_points=ident.N_POINTS, t_end=None, **kw):
    """The four sets of trajectories a variant needs."""
    def run(reg):
        return make(reg, n_points=n_points, t_end=t_end, **kw)
    pre_dose = [run(cert.infusion(float(d))) for d in DOSES]
    return pre_dose, run(cert.bolus(0.5)), run(cert.infusion(0.5, 8.0)), run(NO_DRUG)


def headline(tag, s):
    c40, c8 = s.get("ordering_bolus_vs_40min"), s.get("ordering_bolus_vs_8h")
    cw = s["critical_weight"]
    print(f"  {tag:34s} window {str(s['interior_optimum']):5s} "
          f"opt {s['optimal_dose']:.2f}  protective {s['net_protective']}  "
          f"bolus-40min {s['bolus_minus_40min']:+7.2f}  bolus-8h {s['bolus_minus_8h']:+7.2f}  "
          f"crit {cw['nominal'] if cw['nominal'] is None else round(cw['nominal'], 1)}"
          + ("" if cw.get("half_line", True) else
             f" to {cw['upper_end']:.0f} (an interval, not a half-line)")
          + ("" if c40 is None else
             f"  certified 40min {c40['certified_positive']} "
             f"({100 * c40['grid_fraction_ordering_holds']:.1f}% of grid), "
             f"8h {c8['certified_positive']}"), flush=True)


# ---------------------------------------------------------------------------
# Glutamate-gated occupancy
# ---------------------------------------------------------------------------

def glutamate_trajectory(regimen, mode, n_points=ident.N_POINTS, t_end=None):
    """Occupancy with the channel gate driven by the dynamic glutamate state.

    The published model evaluates the gate of Eq. (5) at a resting glutamate of
    0.5 umol/l.  Here the glutamate state of Eq. (8) is integrated together with
    the two occupancies and fed back into the gate.

    mode "off"     the published model, recomputed by this routine as a check
    mode "direct"  the gate reads the glutamate state itself.  That state starts
                   at 2 and relaxes to 30 umol/l without any drug, so this also
                   moves the drug-free gate a long way from its published value.
    mode "fold"    the gate reads 0.5 umol/l times the fold change of glutamate
                   over its drug-free course, so the drug-free gate is exactly
                   the published one and only drug-induced glutamate release
                   feeds back.
    """
    t_end = ident.T_END if t_end is None else t_end
    t = np.linspace(0.0, t_end, n_points)
    r1 = L1Model(default_parameters()).simulate(regimen, t_end, t_eval=t)
    if not r1.success:
        raise RuntimeError("L1 integration failed")
    mw = 237.73
    c_s = r1.brain_ecf("KET_S") / mw
    c_r = r1.brain_ecf("KET_R") / mw            # mg/l -> mol/l, as in layer 2
    l2, po = DEFAULT_L2_PARAMS, DEFAULT_L2_PARAMS.p_open
    pops = ("pyr", "int")
    sigma = {p: compute_sigma(l2.V_rest[p], po.V_half[p], po.k[p]) for p in pops}
    glu_ss0 = NR.E_pyr_0 * NR.Glu_max

    def gate_glu(glu, time, pop):
        if mode == "off":
            return l2.Glu_rest[pop]
        if mode == "direct":
            return glu
        no_drug = glu_ss0 + (NR.Glu_0 - glu_ss0) * np.exp(-time / NR.tau_Glu)
        return l2.Glu_rest[pop] * glu / no_drug

    def rhs(time, y):
        b = {"pyr": y[0], "int": y[1]}
        glu = y[2]
        cs, cr = np.interp(time, t, c_s), np.interp(time, t, c_r)
        dy = np.zeros(3)
        for i, pop in enumerate(pops):
            g = max(gate_glu(glu, time, pop), 0.0)
            p_open = po.P_open_max[pop] * sigma[pop] * g / (po.K_Glu[pop] + g)
            k_on = (l2.nmdar.k_on_S[pop] * cs + l2.nmdar.k_on_R[pop] * cr) * 3600.0
            dy[i] = k_on * p_open * (1.0 - b[pop]) - l2.nmdar.k_off[pop] * 3600.0 * b[pop]
        e_pyr = NR.E_pyr_0 + (NR.E_pyr_max - NR.E_pyr_0) * NR.I_GABA_0 * y[1]
        dy[2] = (e_pyr * NR.Glu_max - glu) / NR.tau_Glu
        return dy

    sol = solve_ivp(rhs, (0.0, t_end), [0.0, 0.0, NR.Glu_0], method="LSODA",
                    t_eval=t, rtol=1e-8, atol=1e-10)
    if not sol.success:
        raise RuntimeError("coupled occupancy integration failed")
    glu = np.clip((sol.y[2] - NR.Glu_0) / NR.Glu_max, 0.0, 1.0)
    return {"t": t, "B_pyr": sol.y[0], "B_int": sol.y[1], "glu": glu}


# ---------------------------------------------------------------------------
# Interneuron selectivity
# ---------------------------------------------------------------------------

def selectivity_params(s):
    """Layer-2 parameters with the interneuron values moved toward pyramidal.

    s = 1 is the published model; s = 0 gives the two populations identical
    kinetics and gating, so interneuron and pyramidal occupancy coincide.
    """
    n, po = DEFAULT_L2_PARAMS.nmdar, DEFAULT_L2_PARAMS.p_open

    def mix(d):
        return {"pyr": d["pyr"], "int": d["pyr"] + s * (d["int"] - d["pyr"])}

    return L2Params(
        nmdar=NMDARParams(k_on_S=mix(n.k_on_S), k_on_R=mix(n.k_on_R),
                          k_off=mix(n.k_off)),
        p_open=POpenParams(V_half=mix(po.V_half), k=mix(po.k),
                           K_Glu=mix(po.K_Glu), P_open_max=mix(po.P_open_max)))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    out = {"nominal_coefficients": {**NOM, "beta_over_alpha": A_NOM,
                                    "Gamma_over_alpha": B_NOM}}

    def standard(reg, n_points, t_end, **kw):
        return cert.trajectory(reg, n_points=n_points, t_end=t_end, **kw)

    print("Published model ...")
    base = trajectories(standard)
    out["published"] = summarise(*base)
    headline("published", out["published"])
    b_ref = float(base[1]["B_int"].max())       # peak of the 0.5 mg/kg bolus
    out["reference_occupancy"] = b_ref

    # ---- integration horizon ------------------------------------------------
    print("Integration horizon ...")
    out["horizon"] = {}
    for T in (12.0, 24.0, 48.0, 72.0):
        n = int(round(T / DT)) + 1
        tr = base if T == 24.0 else trajectories(standard, n_points=n, t_end=T)
        s = summarise(*tr)
        s["T_h"], s["n_points"] = T, n
        out["horizon"][f"{T:g}"] = s
        headline(f"T = {T:g} h", s)

    # ---- toxic exponent -----------------------------------------------------
    print(f"Toxic exponent, normalised at B_int = {b_ref:.3f} ...")
    out["exponent"] = {}
    for n_exp in (1.0, 1.5, 2.0, 3.0):
        s = summarise(*base, n_exp=n_exp, b_ref=b_ref)
        out["exponent"][f"{n_exp:g}"] = s
        headline(f"n = {n_exp:g}", s)

    # ---- linear and thresholdless ------------------------------------------
    print("Linear toxic term with no threshold ...")
    pre_dose, _, _, pre_none = base
    P0 = float(cert.PQ(pre_none, NOM["kappa"])[0][0])
    b_prot = []
    for p in pre_dose:
        P, Q = cert.PQ(p, NOM["kappa"])
        r_lin = float(cert.R(p, 0.0, 1.0)[0])
        b_prot.append((P0 - float(P[0]) + A_NOM * float(Q[0])) / r_lin)
    b_prot = np.array(b_prot)
    # the same in the published units: a rate Gamma (b_ref - 0)^2 at B = b_ref
    out["linear_thresholdless"] = {
        "largest_weight_with_a_protective_dose": float(b_prot.max()),
        "at_dose_mg_kg": float(DOSES[int(np.argmax(b_prot))]),
        "weight_at_which_lowest_dose_is_protective": float(b_prot[0]),
        "in_published_units": float(b_prot.max() / b_ref),
        "note": ("I(D) < I(0) iff Gamma/alpha < (P(0) - P(D) + (beta/alpha) Q(D)) "
                 "/ INT B_int dt.  The toxic rate here is (Gamma/alpha) B_int; "
                 "'in published units' rescales it to agree with the published "
                 "quadratic rate at the reference occupancy with theta = 0."),
        "weight_by_dose": b_prot.tolist(),
    }
    print(f"  a protective dose exists whenever Gamma/alpha < {b_prot.max():.2f} "
          f"(at {DOSES[int(np.argmax(b_prot))]:.2f} mg/kg)")

    # ---- glutamate-gated occupancy -----------------------------------------
    print("Glutamate-gated occupancy ...")
    out["glutamate_gating"] = {}

    def gated(mode):
        return lambda reg, n_points, t_end: glutamate_trajectory(
            reg, mode, n_points=n_points, t_end=t_end)

    off = glutamate_trajectory(cert.bolus(0.5), "off")
    check = float(max(np.max(np.abs(off["B_pyr"] - base[1]["B_pyr"])),
                      np.max(np.abs(off["B_int"] - base[1]["B_int"])),
                      np.max(np.abs(off["glu"] - base[1]["glu"]))))
    out["glutamate_gating"]["uncoupled_check_max_abs_difference"] = check
    print(f"  uncoupled routine reproduces the published states to {check:.1e}")
    for mode in ("fold", "direct"):
        s = summarise(*trajectories(gated(mode)))
        out["glutamate_gating"][mode] = s
        headline(f"gate: {mode}", s)

    # ---- interneuron selectivity -------------------------------------------
    print("Interneuron selectivity ...")
    out["selectivity"] = {}
    for sel in (0.0, 0.25, 0.5, 0.75, 1.0):
        tr = base if sel == 1.0 else trajectories(
            standard, l2_params=selectivity_params(sel))
        s = summarise(*tr)
        out["selectivity"][f"{sel:g}"] = s
        headline(f"selectivity = {sel:g}", s)

    # ---- protective law -----------------------------------------------------
    print("Protective law ...")
    exp_tr = tuple(
        [dict(p, sd_form="exponential") for p in x] if isinstance(x, list)
        else dict(x, sd_form="exponential") for x in base)
    out["protective_law"] = {"exponential": summarise(*exp_tr)}
    headline("exponential event rate", out["protective_law"]["exponential"])

    # ---- time grid ----------------------------------------------------------
    print("Time-grid refinement ...")
    out["time_grid"] = {}
    for factor in (1, 2, 4, 8, 16):
        n = factor * (ident.N_POINTS - 1) + 1
        tr = base if factor == 1 else trajectories(standard, n_points=n)
        s = summarise(*tr, certify=(factor in (1, 16)))
        s["n_points"] = n
        out["time_grid"][str(factor)] = s
        headline(f"time grid x{factor}", s)

    (RESULTS / "structural_sensitivity.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"  saved {RESULTS / 'structural_sensitivity.json'}")


if __name__ == "__main__":
    main()
