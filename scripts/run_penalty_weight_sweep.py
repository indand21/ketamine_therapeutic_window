"""How much the pharmacokinetic evaluation owes to the choice of penalty weight.

Why this exists
---------------
scripts/run_l1_calibration.py keeps total clearance and steady-state volume near
published intravenous estimates by Gaussian penalties, and the weight on those
penalties was chosen by looking at prediction error on the two curves the
calibration otherwise never used.  A referee pointed out that this makes those
curves a tuning set as well as an evaluation set: no parameter was estimated
from them, but one hyperparameter was selected on them.

This script records the selection that was made, so that its size can be read
rather than taken on trust.  It refits the six parameters at each candidate
weight, and at zero, and reports the prediction error on the calibration set
and on the evaluation curves for each.

Run with:  PYTHONPATH=. python scripts/run_penalty_weight_sweep.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1_calibration as cal  # noqa: E402

RESULTS = Path("results")
WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
CHOSEN = 1.0


def starting_point():
    """The published estimates, so that the chosen weight reproduces them.

    The objective is flat in the direction that trades peripheral volume against
    intercompartmental flow, and a refit from a different start can settle at a
    neighbouring point.  Starting every weight from the published solution keeps
    the comparison between weights free of that.
    """
    est = json.loads((RESULTS / "l1_calibration.json").read_text(
        encoding="utf-8"))["estimates"]
    return np.array([
        np.log(est["V_cen"]), np.log(est["V_per"]), np.log(est["Q_per"]),
        np.log(est["CL_parent_S"]),
        cal._logit((est["f_NK"] - cal.F_NK_LO) / (cal.F_NK_HI - cal.F_NK_LO)),
        np.log(est["CL_NK_total_S"]),
    ])


def published_row(theta0):
    """The published fit itself, which is the weight-1 solution as it was found.

    Refitting at weight 1 from this start moves the solution slightly, because
    the objective is nearly flat in the direction that trades peripheral volume
    against intercompartmental flow.  Both rows are reported so the size of that
    wobble can be seen beside the differences between weights.
    """
    _, pooled_cal = cal.curve_metrics(theta0, cal.CALIBRATION)
    _, pooled_ext = cal.curve_metrics(theta0, cal.EXTERNAL)
    sec = cal.secondary_parameters(theta0)
    return {
        "penalty_weight": CHOSEN, "refit": False,
        "calibration_MAPE_percent": pooled_cal["MAPE_percent"],
        "calibration_geometric_mean_ratio": pooled_cal["geometric_mean_ratio"],
        "evaluation_MAPE_percent": pooled_ext["MAPE_percent"],
        "evaluation_RMSLE_log10": pooled_ext["RMSLE_log10"],
        "evaluation_geometric_mean_ratio": pooled_ext["geometric_mean_ratio"],
        "evaluation_fraction_within_2fold": pooled_ext["fraction_within_2fold"],
        "CL_S_l_per_h": sec["CL_S"], "Vss_l": sec["Vss"],
        "t_half_S_h": sec["t_half_S_h"],
    }


def main():
    theta0 = starting_point()
    rows = []
    for w in WEIGHTS:
        cal.PRIOR_WEIGHT = w
        theta, _ = cal.fit(theta0, cal.CALIBRATION)
        theta, _ = cal.fit(theta, cal.CALIBRATION)
        _, pooled_cal = cal.curve_metrics(theta, cal.CALIBRATION)
        _, pooled_ext = cal.curve_metrics(theta, cal.EXTERNAL)
        sec = cal.secondary_parameters(theta)
        rows.append({
            "penalty_weight": w, "refit": True,
            "calibration_MAPE_percent": pooled_cal["MAPE_percent"],
            "calibration_geometric_mean_ratio": pooled_cal["geometric_mean_ratio"],
            "evaluation_MAPE_percent": pooled_ext["MAPE_percent"],
            "evaluation_RMSLE_log10": pooled_ext["RMSLE_log10"],
            "evaluation_geometric_mean_ratio": pooled_ext["geometric_mean_ratio"],
            "evaluation_fraction_within_2fold": pooled_ext["fraction_within_2fold"],
            "CL_S_l_per_h": sec["CL_S"], "Vss_l": sec["Vss"],
            "t_half_S_h": sec["t_half_S_h"],
        })
        print(f"  weight {w:4.2f}: calibration {pooled_cal['MAPE_percent']:5.1f}%  "
              f"evaluation {pooled_ext['MAPE_percent']:5.1f}% "
              f"(log-scale RMSE {pooled_ext['RMSLE_log10']:.3f}, "
              f"GMR {pooled_ext['geometric_mean_ratio']:.2f})  "
              f"CL_S {sec['CL_S']:.1f} l/h  Vss {sec['Vss']:.0f} l")
    cal.PRIOR_WEIGHT = CHOSEN

    ev = np.array([r["evaluation_MAPE_percent"] for r in rows])
    cl = np.array([r["calibration_MAPE_percent"] for r in rows])
    chosen = next(r for r in rows if r["penalty_weight"] == CHOSEN)
    candidates = [r for r in rows if r["penalty_weight"] > 0]
    pub = published_row(theta0)
    print(f"  published fit (weight 1, not refitted): calibration "
          f"{pub['calibration_MAPE_percent']:.1f}%  evaluation "
          f"{pub['evaluation_MAPE_percent']:.1f}% "
          f"(log-scale RMSE {pub['evaluation_RMSLE_log10']:.3f})")

    out = {
        "published_fit": pub,
        "note": ("The evaluation curves were used to select the penalty weight, "
                 "so they are a tuning set and not an independent validation "
                 "set, although no model parameter was ever estimated from "
                 "them.  The selection as stated does not reproduce: on median "
                 "absolute error the chosen weight of 1 is the worst of the "
                 "candidates, not the best.  The choice now rests on the prior "
                 "scaling alone, a weight of 1 being the value at which each "
                 "penalty carries exactly its published standard deviation."),
        "chosen_weight": CHOSEN,
        "candidate_weights": [r["penalty_weight"] for r in candidates],
        "rows": rows,
        "evaluation_MAPE_at_chosen": chosen["evaluation_MAPE_percent"],
        "evaluation_MAPE_range_over_candidates": [
            float(min(r["evaluation_MAPE_percent"] for r in candidates)),
            float(max(r["evaluation_MAPE_percent"] for r in candidates))],
        "evaluation_MAPE_without_penalty": rows[0]["evaluation_MAPE_percent"],
        "calibration_MAPE_range_over_candidates": [
            float(min(r["calibration_MAPE_percent"] for r in candidates)),
            float(max(r["calibration_MAPE_percent"] for r in candidates))],
        "chosen_minimises_MAPE_over_candidates": bool(
            chosen["evaluation_MAPE_percent"]
            <= min(r["evaluation_MAPE_percent"] for r in candidates) + 1e-9),
        "chosen_minimises_log_scale_error_over_candidates": bool(
            chosen["evaluation_RMSLE_log10"]
            <= min(r["evaluation_RMSLE_log10"] for r in candidates) + 1e-9),
        "weight_minimising_MAPE": min(
            candidates, key=lambda r: r["evaluation_MAPE_percent"])["penalty_weight"],
        "weight_minimising_log_scale_error": min(
            candidates, key=lambda r: r["evaluation_RMSLE_log10"])["penalty_weight"],
    }
    (RESULTS / "penalty_weight_sweep.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"  evaluation error across candidate weights: "
          f"{ev[1:].min():.1f}% to {ev[1:].max():.1f}%; without a penalty {ev[0]:.1f}%")
    print(f"  calibration error across candidate weights: "
          f"{cl[1:].min():.1f}% to {cl[1:].max():.1f}%")
    print(f"  saved {RESULTS / 'penalty_weight_sweep.json'}")


if __name__ == "__main__":
    main()
