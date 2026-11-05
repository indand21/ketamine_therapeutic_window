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
