"""What a clinical design could identify, if an injury-linked readout existed.

Why this exists
---------------
The manuscript proposed estimating the interneuron toxic threshold theta and
the toxic weight Gamma from psychotomimetic scores.  A referee pointed out that
the psychotomimetic burden of Eq. (11) is a function of brain concentration
alone, so its derivative with respect to theta and Gamma is identically zero:
no sample size estimates either from it.  That is correct, and the proposal is
withdrawn.

What would be needed is an observation model for injury itself.  None is
proposed here.  This script only records what follows from the model's
structure if one existed: suppose a readout y, measured per arm, were affine in
the modeled injury,

    y = y0 + s I,     I = alpha P(kappa) - beta Q(kappa) + Gamma R(theta).

Then by Proposition 1 y is linear in (y0, s alpha, s beta, s Gamma) for fixed
(kappa, theta), so there are six unknowns, of which four enter linearly.  The
arm means supply one equation per arm.  The rank of the sensitivity matrix of
the arm means with respect to the six unknowns is computed for the two designs
in results/prospective_design.json, together with the sensitivity of the
psychotomimetic burden to theta and Gamma, which is zero.

Run with:  PYTHONPATH=. python scripts/run_observation_identifiability.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_identifiability as ident  # noqa: E402
import run_certification as cert  # noqa: E402

from src.l1_pk import DosingRegimen  # noqa: E402

RESULTS = Path("results")
NOM = ident.NOMINAL

ARMS = {
    "Placebo": DosingRegimen(boluses=[], s_fraction=0.5),
    "Bolus 0.5 mg/kg": cert.bolus(0.5),
    "Bolus 1.0 mg/kg": cert.bolus(1.0),
    "Infusion 0.5 mg/kg over 4 h": cert.infusion(0.5, 4.0),
    "Infusion 1.0 mg/kg over 4 h": cert.infusion(1.0, 4.0),
}
DESIGNS = {
    "Trial-like": ["Placebo", "Bolus 0.5 mg/kg", "Bolus 1.0 mg/kg"],
    "Proposed": ["Placebo", "Bolus 0.5 mg/kg", "Infusion 0.5 mg/kg over 4 h",
                 "Infusion 1.0 mg/kg over 4 h", "Bolus 1.0 mg/kg"],
}
UNKNOWNS = ["y0", "s*alpha", "s*beta", "s*Gamma", "theta", "kappa"]


def sensitivity_row(pre):
    """d(arm mean)/d(unknown) at the nominal coefficients, with s = 1."""
    k, th = NOM["kappa"], NOM["theta"]
    Gamma = NOM["gamma"] * NOM["g_gain"]
    hk, ht = 1e-4, 1e-5
    P, Q = (x[0] for x in cert.PQ(pre, k))
    Pp, Qp = (x[0] for x in cert.PQ(pre, k + hk))
    Pm, Qm = (x[0] for x in cert.PQ(pre, k - hk))
    R0 = cert.R(pre, th)[0]
    dR = (cert.R(pre, th + ht)[0] - cert.R(pre, th - ht)[0]) / (2 * ht)
    dk = (NOM["alpha"] * (Pp - Pm) - NOM["beta"] * (Qp - Qm)) / (2 * hk)
    return np.array([1.0, P, -Q, R0, Gamma * dR, dk])


def main():
    rows = {name: sensitivity_row(cert.trajectory(reg)) for name, reg in ARMS.items()}
    out = {"unknowns": UNKNOWNS,
           "assumption": ("a readout affine in modeled injury; no such readout "
                          "is established"),
           "psychotomimetic_burden": {
               "d_psi_d_theta": 0.0, "d_psi_d_Gamma": 0.0,
               "reason": ("Eq. (11) is a function of brain concentration only; "
                          "theta and Gamma do not appear in it")},
           "designs": {}}
    for name, arms in DESIGNS.items():
        J = np.array([rows[a] for a in arms])
        # scale columns so that the rank does not depend on units
        Jn = J / np.maximum(np.abs(J).max(axis=0), 1e-300)
        sv = np.linalg.svd(Jn, compute_uv=False)
        rank = int(np.sum(sv > 1e-8 * sv[0]))
        above = int(sum(rows[a][3] > 0 for a in arms))
        out["designs"][name] = {
            "arms": arms, "n_arms": len(arms),
            "n_arms_with_supra_threshold_exposure": above,
            "n_unknowns": len(UNKNOWNS), "rank": rank,
            "identifiable_from_arm_means": bool(rank >= len(UNKNOWNS)),
            "singular_values_scaled": sv.tolist(),
        }
        print(f"  {name:11s}: {len(arms)} arms, {above} with supra-threshold "
              f"exposure, rank {rank} of {len(UNKNOWNS)} unknowns")
    out["minimum_arms_for_arm_mean_identification"] = len(UNKNOWNS)
    (RESULTS / "observation_identifiability.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"  saved {RESULTS / 'observation_identifiability.json'}")


if __name__ == "__main__":
    main()
