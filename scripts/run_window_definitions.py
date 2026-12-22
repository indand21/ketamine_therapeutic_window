"""Near-optimal and net-protective dose ranges, kept apart.

Why this exists
---------------
The dose window was defined as the doses whose injury lies within 10% of the
minimum.  A referee pointed out that this does not guarantee any benefit: the
largest modeled reduction relative to no drug is under 3%, so a 10% tolerance
admits doses that are worse than no drug, and admits no drug itself.

Two sets are therefore reported for every dose-response curve in the results:

    near-optimal     { D : I(D) <= 1.1 min I }      the published definition
    net-protective   { D : I(D) <  I(0) }           needs no tolerance

The second is the one that deserves the name "protective window".  It is
computed here from the stored curves, without re-running the model.

Run with:  PYTHONPATH=. python scripts/run_window_definitions.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

RESULTS = Path("results")
TOL = 0.10
ENANTIOMER_DOSES = np.round(np.concatenate(
    [np.arange(0.05, 1.0, 0.05), np.arange(1.0, 3.01, 0.25)]), 3)


def sets(doses, injury, untreated):
    doses, injury = np.asarray(doses, float), np.asarray(injury, float)
    i_min = int(np.argmin(injury))
    near = doses[injury <= (1.0 + TOL) * injury[i_min]]
    prot_idx = np.where(injury < untreated)[0]
    prot = doses[prot_idx]
    cross = None
    up = np.where((injury[:-1] < untreated) & (injury[1:] >= untreated))[0]
    if up.size:
        k = int(up[-1])
        cross = float(doses[k] + (untreated - injury[k])
                      * (doses[k + 1] - doses[k]) / (injury[k + 1] - injury[k]))

    def at(d):
        j = np.where(np.isclose(doses, d))[0]
        return float(injury[j[0]]) if j.size else None

    return {
        "optimal_dose": float(doses[i_min]),
        "minimum_injury": float(injury[i_min]),
        "untreated_injury": float(untreated),
        "max_reduction_pct": float(100.0 * (untreated - injury[i_min]) / untreated),
        "near_optimal": [float(near.min()), float(near.max())],
        "near_optimal_ceiling": float((1.0 + TOL) * injury[i_min]),
        "untreated_is_near_optimal": bool(untreated <= (1.0 + TOL) * injury[i_min]),
        "net_protective": [float(prot.min()), float(prot.max())] if prot.size else None,
        "net_protective_contiguous": bool(prot.size == 0
                                          or np.all(np.diff(prot_idx) == 1)),
        "net_protective_upper_interpolated": cross,
        "near_optimal_but_not_protective": [
            float(d) for d in near if d not in prot],
        "injury_at_0.5": at(0.5), "injury_at_1.0": at(1.0),
        "0.5_net_protective": bool(at(0.5) is not None and at(0.5) < untreated),
        "1.0_net_protective": bool(at(1.0) is not None and at(1.0) < untreated),
    }


def line(tag, s):
    print(f"  {tag:34s} optimum {s['optimal_dose']:.2f}  "
          f"max reduction {s['max_reduction_pct']:.1f}%  "
          f"near-optimal {s['near_optimal']}  net-protective {s['net_protective']}  "
          f"(returns to untreated at {s['net_protective_upper_interpolated']:.3f})")


def main():
    out = {"tolerance": TOL,
           "definitions": {
               "near_optimal": "doses with injury within 10% of the minimum",
               "net_protective": "doses with injury below the untreated value"}}

    untreated = json.loads((RESULTS / "podcast.json").read_text())["placebo"]["I_final"]
    with open(RESULTS / "window_doseresponse.csv") as f:
        rows = list(csv.DictReader(f))
    doses = [float(r["dose_mgkg"]) for r in rows]
    injury = [float(r["I_final"]) for r in rows]
    out["nominal"] = sets(doses, injury, untreated)
    print("Nominal coefficients, 40-min infusion:")
    line("nominal", out["nominal"])

    hc = json.loads((RESULTS / "human_constrained.json").read_text())
    out["brain_equilibration"] = {}
    print("Brain equilibration variants:")
    for key, c in hc.items():
        if not isinstance(c, dict) or "dose_response" not in c:
            continue
        s = sets(c["dose_response"]["doses"], c["dose_response"]["I_final"],
                 c["no_drug_I_final"])
        out["brain_equilibration"][key] = s
        line(key, s)

    er = json.loads((RESULTS / "enantiomer_ratio.json").read_text())
    out["enantiomer_ratio"] = {}
    print("Enantiomer potency ratio (human-constrained equilibration):")
    for key, c in er["conditions"].items():
        s = sets(ENANTIOMER_DOSES, c["enantiomer"]["racemic"]["I_final"], untreated)
        s["s_to_r_ratio"] = c["s_to_r_ratio"]
        out["enantiomer_ratio"][key] = s
        line(key, s)

    cy = json.loads((RESULTS / "cyp2b6.json").read_text())
    out["cyp2b6"] = {}
    print("CYP2B6 genotype:")
    for key, c in cy.items():
        if not isinstance(c, dict) or "I_final" not in c:
            continue
        s = sets(c["doses"], c["I_final"], untreated)
        out["cyp2b6"][key] = s
        line(key, s)

    (RESULTS / "window_definitions.json").write_text(json.dumps(out, indent=2),
                                                     encoding="utf-8")
    print(f"  saved {RESULTS / 'window_definitions.json'}")


if __name__ == "__main__":
    main()
