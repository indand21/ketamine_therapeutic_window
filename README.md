# Ketamine therapeutic window: a multiscale QSP model

A multiscale quantitative systems pharmacology (QSP) model of ketamine that links
enantiomer-resolved pharmacokinetics to opposing protective and toxic actions at
cortical NMDA receptors, and from there to a net injury readout. The model defines
a narrow, mechanism-driven neuroprotective window and is used to explore how dose
and delivery regimen (bolus vs infusion) shape the balance of benefit and harm.

> **Scope and framing.** The pharmacokinetic layer is calibrated to digitized
> human intravenous concentration-time data and evaluated on a held-out dataset
> (`docs/L1_Calibration.md`). Several downstream (injury, occupancy, spreading
> depolarization, and psychotomimetic) coefficients cannot be estimated from
> available data, so those outputs are in **arbitrary units** and are intended to
> be read **qualitatively**. Rather than leave that layer unconstrained, it is
> reduced exactly: the injury readout is linear in its six unmeasured
> coefficients, which therefore enter only through four shape-determining
> quantities. Those four are swept on a grid, and two further results decide the
> continuum between its points: the ordering of two dose-matched regimens is
> affine in two of them and so is settled at the corners of a rectangle, and the
> toxic weight at which a dose optimum appears is available in closed form.
> `docs/Identifiability.md` gives the derivations and states which coefficient
> combinations are estimable and what the conclusions do and do not depend on.
> `scripts/run_structural_sensitivity.py` then varies the functional forms
> themselves, since nothing in a coefficient-level result speaks to those. The model is hypothesis-generating, not a source of quantitative
> dosing guidance.

## Model architecture

The model is a system of ordinary differential equations organized into linked layers:

| Layer | Module | Description |
|-------|--------|-------------|
| L1 | `src/l1_pk/` | Four-compartment PK of S-/R-ketamine, norketamine, and (2R,6R)-hydroxynorketamine, with blood-brain transfer |
| L2 | `src/l2_occupancy/` | State-dependent NMDA receptor open-channel occupancy in pyramidal and interneuron populations |
| L3a | `src/l3a_sd/` | Protective layer: pyramidal occupancy raises the spreading depolarization threshold |
| L3b | `src/l3b_nrhypo/` | Toxic layer: interneuron occupancy above threshold accumulates NMDA-hypofunction injury |
| L4/L5 | `src/l4_l5/` | Net injury integration and clinical constraints (psychotomimetic burden, MAP) |
| PGx / VPop / GSA | `src/phase6/`, `src/pgx/` | CYP2B6 pharmacogenetics, virtual population, sensitivity, emergence, identifiability |

Supporting modules: `src/validation/` (PK structural validation against published
targets), `src/calibration/` (L1 calibration to digitized data), `src/ingestion/`
(digitized concentration-time data loaders), `src/verification/` (numerical checks).

## Installation

Requires Python 3.9+.

```bash
pip install -r requirements.txt
```

## Reproducing the results

All analyses read the current (corrected) parameters from the source code and write
raw outputs to `results/` (CSV/JSON) and figures to `figures/` (PNG + TIFF, 300 dpi).
Both directories are committed as a convenience snapshot so the outputs can be inspected
without re-running, and both are fully regenerable by the pipeline below. Run from the
repository root with `PYTHONPATH=.`:

```bash
# 1. Calibrate the pharmacokinetic layer to digitized human data (slow: the
#    bootstrap dominates)                       ->  results/l1_calibration.json
PYTHONPATH=. python scripts/run_l1_calibration.py

# 2. Core results: secondary PK parameters, dose-response window, PODCAST arms,
#    regimen, enantiomer, virtual population, CYP2B6, emergence, overlays
PYTHONPATH=. python scripts/regenerate_all.py

# 3. Identifiability of the injury layer and the critical toxic weight
PYTHONPATH=. python scripts/run_identifiability.py

# 4. Global variance-based (Sobol) sensitivity, with convergence sequence and
#    second-order indices                                 ->  results/sobol.json
PYTHONPATH=. python scripts/run_sobol.py

# 5. Prediction error against every digitized curve
PYTHONPATH=. python scripts/run_pk_goodness_of_fit.py

# 6. Design of the study that would calibrate what remains unmeasured
PYTHONPATH=. python scripts/run_prospective_design.py

# 7. Publication figures  ->  figures/  (reads results/)
PYTHONPATH=. python scripts/make_figures.py
```

Six further analyses were added in revision. Each reads the published parameters
and recomputes; none alters the model, so the files above are reproduced
unchanged when they are run:

```bash
# Propositions 2 and 3: the regimen ordering certified over the continuous
# coefficient box, and the critical toxic weight in closed form
PYTHONPATH=. python scripts/run_certification.py

# the same conclusions under five changes of structure (horizon, toxic exponent,
# glutamate-gated occupancy, interneuron selectivity, protective law)
PYTHONPATH=. python scripts/run_structural_sensitivity.py

# doses within 10% of the minimum versus doses that beat no drug at all
PYTHONPATH=. python scripts/run_window_definitions.py

# the sensitivity analysis on one seeded design, with bootstrap intervals and
# the interaction share computed as 1 - sum(S1)   (slow: ~3 h on 10 workers)
PYTHONPATH=. python scripts/run_sobol_convergence.py

# what the calibration's penalty weight was selected on, and what it costs
PYTHONPATH=. python scripts/run_penalty_weight_sweep.py

# why the psychotomimetic overlay cannot identify the toxic parameters
PYTHONPATH=. python scripts/run_observation_identifiability.py
```

The model's predictions are then tested against human pharmacodynamic estimates that
took no part in building it (Olofsen et al., Anesthesiology 2022;136:792-801, from the
same volunteers that supplied the calibration data). These run on the model as it
stands, without refitting anything:

```bash
# transfer-clearance scale factor reproducing the measured t1/2ke0 of 8.3 min
PYTHONPATH=. python scripts/calibrate_bbb_speed.py

# regimen comparison and dose response under the human-constrained settings
PYTHONPATH=. python scripts/run_human_constrained.py

# S:R potency sweep spanning the published human estimates
PYTHONPATH=. python scripts/run_enantiomer_ratio.py

# the trial arms evaluated across that sweep
PYTHONPATH=. python scripts/run_podcast_robustness.py
```

Two switches control them, both defaulting to the original behaviour so the main
analysis reproduces unchanged: `Clearances.bbb_speed_factor`, which scales all four
blood-brain transfer clearances and leaves the unbound partition coefficient
unchanged, and `ClinicalParams.psych_model`, which selects the illustrative linear
ramp or the published sigmoid.

Step 2 onwards read the calibrated parameters from `src/l1_pk/config.py`, which
step 1 produces. Step 7 depends on the preceding steps having written the
corresponding `results/` files. `scripts/run_robustness.py` is retained but
superseded by `run_identifiability.py`, which answers the same question exactly
rather than by sampling.

### Figure numbering

Figures are numbered in order of first citation, so Fig. 4 is the identifiability
figure and Fig. 5 the regimen figure. `scripts/make_figures.py` is the script that
produced the figures as submitted: UK spelling and negative-index units
(mg kg^-1 rather than mg/kg), figure parts denoted by lowercase letters, and each
figure written both under its descriptive stem and as `Fig<N>` / `ESM_Fig<N>`.

## Tests

```bash
PYTHONPATH=. python -m pytest
```

The suite covers mass conservation, numerical stability, each model layer, PK
validation, calibration, and the virtual-population and sensitivity machinery.
`tests/test_published_claims.py` is the one to keep green: it asserts the claims
the manuscript makes, including Proposition 1 against full integration and the
vertex bound of Proposition 2 against brute force over a dense interior grid.

## Data

`docs/validation/digitised/` contains concentration-time data digitised from published
figures (Hasan 2021; Kamp 2020) used for L1 validation and calibration, with the
digitization method and self-checks documented in that folder's `README.md`.

## Repository layout

```
config/                    L1 parameter reference copy (YAML; config.py is authoritative)
docs/                      technical specifications, parameter provenance, calibration
                           and identifiability records (see docs/README.md)
docs/validation/digitised/ digitised published PK data + provenance
scripts/                   reproduction pipeline (calibration, results, identifiability,
                           sensitivity, goodness of fit, study design, figures)
src/                       model source (layers L1-L5, PGx, VPop, GSA, validation)
tests/                     unit and property tests
```

## Citation

This code accompanies the manuscript "An exact reduction certifies conclusions over
unmeasurable parameters in a multiscale ketamine model" (Mishra N, Anil A,
Archana AS, Keerthy SU, Srinivasan A), under review at npj Systems Biology and
Applications. Propositions 1 to 3 of that manuscript are derived in
`docs/Identifiability.md` and evaluated by `scripts/run_identifiability.py` and
`scripts/run_certification.py`. Please cite the publication once
available; until then, cite this repository (see `CITATION.cff`).

## License

Released under the MIT License (see `LICENSE`).
