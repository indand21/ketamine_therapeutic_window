# Identifiability of the injury layer

Produced by `scripts/run_identifiability.py`; raw output in
`results/identifiability.json`.

**Correspondence with the manuscript.** This document is the working record of
the result stated formally as **Proposition 1** in the manuscript, whose proof
is the argument of Sect. 2 below. The three corollaries drawn there are the
three consequences in Sect. 3: exact confounding of `gamma` with `g_gain`,
scale invariance under `alpha`, and exhaustive enumeration in place of sampling.
The two structural conditions under which the argument holds — that the
unmeasured coefficients do not feed back into the states driving the output
(the premise opening Sect. 2), and that the output is linear in some of them —
are stated in general form in the manuscript's Methods, under "Exact
reduction of the injury layer" and its "When this applies" subsection;
Sect. 6 below records what the result does not establish. The subsection is
named rather than numbered here because each journal has renumbered it.

---

## 1. The problem

Six coefficients of the protective and toxic layers cannot be estimated from any
available outcome data:

| Symbol | Meaning | Nominal |
|---|---|---|
| alpha | excitotoxic injury coefficient | 1.0 |
| beta | protective coefficient | 0.8 |
| gamma | hypofunction injury weight | 50 |
| g_gain | hypofunction gain | 50 |
| theta | interneuron toxic threshold | 0.3 |
| kappa | spreading depolarisation threshold gain | 5.0 |

An earlier version assigned illustrative values and sampled 300 parameter sets
over plausible ranges. That answered a weaker question than the one that
matters: it reported how often a conclusion held across the values sampled, not
whether the model can distinguish those values at all.

## 2. The injury layer is linear in its coefficients

Once the layer 1 and layer 2 trajectories are fixed, and neither depends on any
of the six, the injury equation is linear in `alpha`, `beta`, and the product
`gamma * g_gain`. Terminal injury at dose D is exactly

```
I(D) = alpha * P(D; kappa)  -  beta * Q(D; kappa)  +  Gamma * R(D; theta)
```

with `Gamma = gamma * g_gain` and the three basis integrals

```
P = INT Phi_exc dt
Q = INT B_pyr * Phi_exc dt
R = INT max(0, B_int - theta)^n dt
```

which depend on dose, on `kappa`, and on `theta`, but on no coefficient.

Verified numerically, not merely derived: for twelve random coefficient vectors,
the closed form and full integration of the differential equation agree to a
maximum relative error of 3e-5, that is to solver tolerance.

## 3. Consequences

**gamma and g_gain are confounded.** They enter only through their product. No
measurement of the injury readout, however precise, separates them. This is why
the earlier variance-based sensitivity analysis, which varied `g_gain`, could
omit `gamma`: varying one already spanned the other. The current analysis
includes both and reports the confounding, and the empirical signature is
visible in the Sobol output, where the two have almost identical total-order
indices (0.20 and 0.23) and their pairwise second-order index is the second
largest of any pair.

**alpha sets scale, not shape.** Dividing through leaves the curve depending
only on `beta/alpha`, `Gamma/alpha`, `theta`, and `kappa`.

**Six free coefficients reduce to four shape-determining quantities.**

**The coefficient space can be swept, not sampled.** Because P, Q, and R do not
depend on the coefficients, they are computed once per dose and per (kappa,
theta) and every combination is then evaluated at negligible cost. A sweep is
still only a statement about the points swept; Sect. 4a is what takes the
analysis off the grid.

## 4. What the window requires

Exhaustive sweep, 932 263 combinations of (kappa, theta, beta/alpha,
Gamma/alpha):

| Result | Value |
|---|---|
| Window present above the critical toxic weight | 100.00% of 569 667 sets |
| Window present below it | 0% |
| Cases where raising Gamma removed an existing window | 0 |
| Bolus worse than the dose-matched infusion | 100% of all 932 263 sets |
| Critical Gamma/alpha, median (range) | 57 (21 to 134) |
| Nominal Gamma/alpha | 2500 |
| Margin | 53-fold; above critical for 100% of (kappa, theta, beta/alpha) triples |
| Equivalent critical gamma at nominal g_gain | 0.95, against a nominal 50 |

The transition is a **boundary, not a gradual fade**. This makes the earlier
framing ("a window appeared in 299 of 300 parameterisations") less informative
than it looked: 299 out of 300 was a property of the box that happened to be
sampled, not of the model. The same caution applies to the counts in the table
above, which are properties of the grid; the statements that survive it are in
Sect. 4a.

## 4a. Off the grid: Propositions 2 and 3

Produced by `scripts/run_certification.py`; raw output in
`results/certification.json`. Both results exploit the same linearity as
Proposition 1, and both were added after two referees pointed out that a grid
decides nothing between its points.

**Proposition 2 (regimen ordering).** For two regimens at a matched dose the
difference in normalised injury is `dJ = dP - a dQ + b dR` with `a = beta/alpha`
and `b = Gamma/alpha`, affine in `(a, b)`, so its minimum over a rectangle is
attained at a vertex. Four evaluations per `(kappa, theta)` pair therefore decide
the whole rectangle: 2 108 evaluations in place of 932 263, and a statement about
the continuum rather than a count. In `kappa` and `theta` the basis integrals are
integrals of known functions with bounded derivatives, so evaluating on a fine
one-dimensional grid and subtracting `L h / 2` closes the gaps there too.

| Comparison at 0.5 mg/kg | Vertex minimum | Certified lower bound | Certified up to |
|---|---|---|---|
| bolus vs 40 min | 0.196 | 0.194 | 0.95 mg/kg |
| bolus vs 2 h | 0.401 | 0.399 | 1.5 mg/kg |
| bolus vs 4 h | 0.515 | 0.513 | 2.0 mg/kg |
| bolus vs 8 h | 0.587 | 0.585 | 3.0 mg/kg, the highest simulated |

The last column is the finding the grid count had concealed. Above those doses
the certificate fails, because a long infusion holds interneuron occupancy above
a *low* threshold for longer than a bolus does, so at the bottom of the theta
range the bolus no longer has the larger toxic integral. The earlier claim that
the bolus was worse "in 100% of all 932 263 sets" was true of those points and
is not true of the box.

**Proposition 3 (the critical weight in closed form).** On the dose grid each
`J_k(b) = A_k + b R_k` is affine in `b`, so the set of toxic weights giving an
interior optimum is exactly a half-line whose endpoint is

```
b* = max over the two conditions of  min_k (rho A_k - A_K) / (R_K - rho R_k)
```

with `rho = 1.05`. Three consequences: the boundary is exact rather than
bracketed; a window once present cannot disappear as `Gamma` rises, which the
sweep could only report as the absence of a counterexample; and each term is
affine in `a`, so `b*` is concave and piecewise linear in `a` and its exact range
over a continuous interval of `a` follows from its breakpoints.

| Quantity | Value |
|---|---|
| Critical Gamma/alpha at the nominal coefficients | 47.4 |
| Range over the continuous interval of beta/alpha, at every (kappa, theta) | 20.8 to 122.8 |
| Median over the grid of triples | 49.6 |
| Agreement with the grid classification | 1 581 of 1 581 vectors |
| Unchanged when the (kappa, theta) grid is refined fourfold | yes, to 3 s.f. |
| On a time grid eight times finer | 47.6, range 20.9 to 122.6 |

## 5. What the critical value does and does not rest on

An earlier version of this document, and of the manuscript, said that `Gamma`
exceeding its critical value "is the formal statement that N-methyl-D-aspartate
receptor antagonists are neurotoxic at sufficient exposure", and therefore that
the window follows from an established fact. **That claim is withdrawn.** The
Olney lesion establishes that these compounds injure cortical neurons at
sufficient exposure; it does not supply the coefficient converting that injury
into this model's dimensionless currency, and the inference from one to the other
was not warranted.

What can be said is what the critical value means in the model's own units: at
the critical weight the toxic term contributes injury equal to **16.6%** of the
untreated burden at the highest dose simulated (3.0 mg/kg), whereas the
illustrative 2500 contributes **8.8 times** that burden. The first is a weak
requirement, the second an assumption with nothing measured behind it. The
statement the manuscript now makes is conditional: an interior optimum exists if
and only if the toxic weight exceeds a boundary lying between 20.8 and 122.8 over
the admissible box, and where the true value falls relative to it is unknown.

## 6. What this does not establish

The decomposition says which coefficient combinations the model can distinguish
**given its structure**. It does not validate the structure. If the true relation
between interneuron blockade and injury is not convex above a threshold, or if
the protective term should not scale with the excitotoxic flux, no analysis of
the coefficients will help. `scripts/run_structural_sensitivity.py` therefore
varies five structural assumptions directly — the integration horizon, the toxic
exponent, the glutamate gating of occupancy, interneuron selectivity and the
protective law — and recomputes the closed form and the certificate inside each.
The interior optimum and the ordering against a slow infusion survive all of
them; the ordering against a 40-min infusion does not survive a linear toxic
rate, and nothing survives moving the drug-free channel gate. Five variants are
not a proof of structural robustness, and the ones varied are the ones we thought
of.

Nor does it make the injury readout dimensional. `I` is in arbitrary units
before and after. The conclusions that survive the sweep are ordinal ones, about
the shape of a curve and the ranking of regimens, and those are the only
conclusions drawn.

## 7. Reproducing

```bash
PYTHONPATH=. python scripts/run_identifiability.py        # ~5 min, the sweep
PYTHONPATH=. python scripts/run_certification.py          # Propositions 2 and 3
PYTHONPATH=. python scripts/run_structural_sensitivity.py # the structural variants
PYTHONPATH=. python scripts/run_window_definitions.py     # the two dose ranges
```

`tests/test_published_claims.py` asserts the results of all four, including the
vertex bound of Proposition 2 against brute force over a dense interior grid.
