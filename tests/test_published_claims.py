"""Regression tests on the claims the manuscript actually makes.

The rest of the suite tests the model layers.  These tests protect the
published numbers: the identity behind Proposition 1, the summary statistics of
the exhaustive sweep quoted in the Results, and the parameter set of the global
sensitivity analysis.

The sweep itself is not re-run here -- it takes minutes -- so the stored
results are checked against the values in the manuscript, and the decomposition
they rest on is recomputed from scratch.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load_script(name):
    """Import one of the analysis scripts as a module."""
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Proposition 1: the injury layer is exactly linear in its coefficients
# ---------------------------------------------------------------------------

def test_decomposition_matches_full_integration():
    """I = alpha*P - beta*Q + Gamma*R must reproduce the integrated injury.

    This is the identity the exhaustive sweep replaces a million ODE solves
    with.  If it ever stops holding, every number in the sweep is wrong, and
    nothing else in the suite would notice.
    """
    run = load_script("run_identifiability")
    pre = run.occupancy_for(run.infusion(0.5))
    max_err, median_err = run.verify_linearity(pre, np.random.default_rng(20261105),
                                               n_checks=4)
    assert max_err < 1e-4, f"decomposition error {max_err:.2e} is too large"
    assert median_err < 1e-5


# ---------------------------------------------------------------------------
# The sweep summaries quoted in the Results
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def identifiability():
    path = RESULTS / "identifiability.json"
    if not path.exists():
        pytest.skip("results/identifiability.json not present")
    return json.loads(path.read_text(encoding="utf-8"))


def test_sweep_size_and_coverage(identifiability):
    """The sweep covers 932,263 combinations, of which 569,667 lie above the
    critical toxic weight, and every one of those has an interior optimum."""
    sweep = identifiability["exhaustive_sweep"]
    assert sweep["n_sets"] == 932263
    assert sweep["n_sets_above_critical"] == 569667
    assert sweep["frac_ushape_above_critical"] == 1.0
    assert sweep["n_monotonicity_violations"] == 0
    assert sweep["frac_bolus_worse"] == 1.0


def test_critical_weight_statistics(identifiability):
    """The two quantities the Results report separately: the critical weight at
    the nominal coefficients, and its distribution across the sweep."""
    crit = identifiability["critical_values"]
    assert crit["Gamma_over_alpha_critical"] == pytest.approx(47, rel=0.02)
    assert crit["margin_fold"] == pytest.approx(53, rel=0.02)
    nominal = identifiability["nominal"]["Gamma_over_alpha"]
    assert crit["margin_fold"] == pytest.approx(
        nominal / crit["Gamma_over_alpha_critical"], rel=1e-6), \
        "the fold margin must be the nominal value over the critical value"

    cmap = identifiability["critical_gamma_map"]
    assert cmap["median"] == pytest.approx(57, rel=0.02)
    assert cmap["min"] == pytest.approx(21, rel=0.03)
    assert cmap["max"] == pytest.approx(134, rel=0.02)
    assert cmap["frac_triples_with_critical_below_nominal"] == 1.0


def test_linearity_check_recorded(identifiability):
    assert identifiability["linearity_check"]["max_relative_error"] < 1e-4
    assert identifiability["linearity_check"]["n_checks"] >= 12


# ---------------------------------------------------------------------------
# The sensitivity analysis the manuscript describes is the one that ran
# ---------------------------------------------------------------------------

def test_sobol_problem_matches_results():
    """The manuscript reports 14 parameters; the stored run and the script that
    produced it must agree on which, and on their bounds.

    A second, 10-parameter copy of this problem definition once lived in
    src/phase6/sensitivity.py with different bounds.  This test is why it was
    removed instead of corrected.
    """
    path = RESULTS / "sobol.json"
    if not path.exists():
        pytest.skip("results/sobol.json not present")
    stored = json.loads(path.read_text(encoding="utf-8"))
    problem = load_script("run_sobol").PROBLEM

    assert problem["num_vars"] == 14
    assert stored["param_names"] == problem["names"]
    assert len(stored["param_labels"]) == 14
    assert np.allclose(np.asarray(stored["bounds"], dtype=float),
                       np.asarray(problem["bounds"], dtype=float))


def test_no_second_sensitivity_problem():
    """Only one definition of the sensitivity problem may exist in the tree."""
    here = Path(__file__).resolve()
    hits = [p for p in ROOT.rglob("*.py")
            if ".git" not in p.parts and p.resolve() != here
            and '"num_vars":' in p.read_text(encoding="utf-8")]
    assert [p.name for p in hits] == ["run_sobol.py"], \
        f"more than one sensitivity problem definition: {[str(p) for p in hits]}"


# ---------------------------------------------------------------------------
# The continuous-domain claims added in revision
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def certification():
    path = RESULTS / "certification.json"
    if not path.exists():
        pytest.skip("results/certification.json not present")
    return json.loads(path.read_text(encoding="utf-8"))


def test_vertex_minimum_bounds_the_rectangle():
    """Proposition 2: an affine function on a rectangle is minimised at a vertex.

    The manuscript rests the regimen ordering on this, so it is checked against
    brute force rather than taken on faith: for random coefficient rectangles the
    minimum over a dense interior grid must never fall below the vertex minimum.
    """
    cert = load_script("run_certification")
    pre_x = cert.trajectory(cert.bolus(0.5))
    pre_y = cert.trajectory(cert.infusion(0.5))
    rng = np.random.default_rng(20261223)
    for _ in range(5):
        kappa = float(rng.uniform(2.0, 10.0))
        theta = float(rng.uniform(0.15, 0.45))
        a_lo, a_hi = sorted(rng.uniform(0.1, 1.5, 2))
        b_lo, b_hi = sorted(rng.uniform(1.0, 25000.0, 2))
        dP = float(cert.PQ(pre_x, kappa)[0][0] - cert.PQ(pre_y, kappa)[0][0])
        dQ = float(cert.PQ(pre_x, kappa)[1][0] - cert.PQ(pre_y, kappa)[1][0])
        dR = float(cert.R(pre_x, theta)[0] - cert.R(pre_y, theta)[0])

        def dJ(a, b):
            return dP - a * dQ + b * dR

        vertex = min(dJ(a, b) for a in (a_lo, a_hi) for b in (b_lo, b_hi))
        grid = min(dJ(a, b)
                   for a in np.linspace(a_lo, a_hi, 40)
                   for b in np.linspace(b_lo, b_hi, 40))
        assert grid >= vertex - 1e-9 * max(1.0, abs(vertex))


def test_critical_weight_closed_form_matches_the_classification():
    """Proposition 3: the closed form must switch the classification exactly."""
    cert = load_script("run_certification")
    ident = load_script("run_identifiability")
    pre = [cert.trajectory(cert.infusion(float(d))) for d in cert.DOSES]
    kappa, theta = ident.NOMINAL["kappa"], ident.NOMINAL["theta"]
    a = ident.NOMINAL["beta"] / ident.NOMINAL["alpha"]
    P = np.array([cert.PQ(p, kappa)[0][0] for p in pre])
    Q = np.array([cert.PQ(p, kappa)[1][0] for p in pre])
    R = np.array([cert.R(p, theta)[0] for p in pre])
    b_crit = float(cert.critical_weight(P, Q, R, a)[0][0])
    assert cert.classify_matches(P, Q, R, a, b_crit)
    assert 20.0 < b_crit < 130.0


def test_certified_ordering_and_boundary(certification):
    """The headline numbers of the revision, against the stored run."""
    ro = certification["regimen_ordering"]
    assert ro["bolus_vs_40min_0.5"]["certified_positive"]
    assert ro["bolus_vs_8h_0.5"]["certified_positive"]
    assert ro["bolus_vs_40min_0.5"]["vertex_evaluations"] == 2108
    table = ro["bolus_vs_infusion_by_dose_and_duration"]
    highest = {tag: max(r["dose_mg_kg"] for r in table
                        if r["infusion"] == tag and r["certified_positive"])
               for tag in ("40min", "2h", "4h", "8h")}
    assert highest == {"40min": 0.95, "2h": 1.5, "4h": 2.0, "8h": 3.0}

    cw = certification["critical_weight"]
    assert cw["closed_form_matches_classification"]
    assert cw["nominal"]["critical_weight"] == pytest.approx(47.4, rel=0.01)
    assert cw["continuous_in_beta_ratio"]["min_over_kappa_theta_grid"] == \
        pytest.approx(20.8, rel=0.01)
    assert cw["continuous_in_beta_ratio"]["max_over_kappa_theta_grid"] == \
        pytest.approx(122.8, rel=0.01)
    # the published grid counts must still fall out of the closed form
    assert cw["on_published_grid"]["n_grid_points_above_critical"] == 569667
    assert cw["on_published_grid"]["n_grid_points"] == 932263


def test_structural_variants_agree_with_the_table():
    """Table 5 of the manuscript, against the stored run."""
    path = RESULTS / "structural_sensitivity.json"
    if not path.exists():
        pytest.skip("results/structural_sensitivity.json not present")
    ss = json.loads(path.read_text(encoding="utf-8"))

    assert ss["published"]["optimal_dose"] == 0.30
    assert ss["published"]["net_protective"] == [0.05, 0.35]
    # the ordering against a slow infusion survives every variant
    for group in ("horizon", "exponent", "selectivity"):
        for key, r in ss[group].items():
            assert r["ordering_bolus_vs_8h"]["certified_positive"], (group, key)
    # and against a 40-min infusion it fails for a linear toxic rate
    assert not ss["exponent"]["1"]["ordering_bolus_vs_40min"]["certified_positive"]
    assert ss["exponent"]["1.5"]["ordering_bolus_vs_40min"]["certified_positive"]
    # the two glutamate couplings disagree, which is the reported result
    assert ss["glutamate_gating"]["fold"]["interior_optimum"]
    assert not ss["glutamate_gating"]["direct"]["interior_optimum"]
    # a thresholdless linear toxic term does not preclude a protective dose
    assert ss["linear_thresholdless"]["largest_weight_with_a_protective_dose"] > 0


def test_interaction_share_is_one_minus_sum_of_first_order():
    """The arithmetic the earlier version got wrong."""
    path = RESULTS / "sobol_convergence.json"
    if not path.exists():
        pytest.skip("results/sobol_convergence.json not present")
    sc = json.loads(path.read_text(encoding="utf-8"))
    for row in sc["sequence"]:
        assert row["interaction_share"] == pytest.approx(1.0 - row["sum_S1"])
    stored = json.loads((RESULTS / "sobol.json").read_text(encoding="utf-8"))
    run = stored["second_order_run"]
    wrong = 1 - run["sum_S1"] / run["sum_ST"]
    right = 1 - run["sum_S1"]
    assert wrong == pytest.approx(0.91, abs=0.01)
    assert right == pytest.approx(0.79, abs=0.01)


def test_half_line_hypothesis_holds_in_the_published_model():
    """Proposition 3 needs R(D_1) = 0, and the manuscript asserts it holds here.

    If the lowest dose ever starts contributing toxic injury -- a wider theta
    range, a lower dose grid, a change to the occupancy layer -- the set of
    toxic weights giving an interior optimum stops being a half-line and the
    closed form returns only its lower end.
    """
    cert = load_script("run_certification")
    pre_low = cert.trajectory(cert.infusion(float(cert.DOSES[0])))
    for theta in (cert.THETA[0], cert.THETA[1]):
        assert float(cert.R(pre_low, theta)[0]) == 0.0
    assert float(np.max(pre_low["B_int"])) < cert.THETA[0]


def test_closed_form_reports_an_interval_when_the_hypothesis_fails():
    """A toxic integral that is positive at the lowest dose bounds the set above.

    Built by hand rather than by running a variant, so the test is fast and
    states the mathematics directly.
    """
    cert = load_script("run_certification")
    doses = cert.DOSES
    # A protective limb that falls, a toxic integral that is positive everywhere
    # and grows with dose: large weights push the minimiser onto the lowest dose.
    P = np.linspace(10.0, 1.0, len(doses))
    Q = np.zeros_like(P)
    R = 0.5 + np.linspace(0.0, 4.0, len(doses)) ** 2
    lo, hi, half_line = cert.critical_weight_set(P, Q, R, 0.0)
    assert half_line is False
    assert hi is not None and lo is not None and lo < hi

