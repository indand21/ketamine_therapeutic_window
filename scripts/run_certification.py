"""Continuous-domain statements about the injury layer, from the exact reduction.

Why this exists
---------------
scripts/run_identifiability.py evaluates 932,263 points of a grid.  Two referees
pointed out that a grid, however fine, establishes a property at its points and
nowhere else.  The linear structure of Proposition 1 allows more than that, and
this script computes what it allows.

Write the normalised injury as

    J(D; kappa, theta, a, b) = P(D; kappa) - a Q(D; kappa) + b R(D; theta),
    a = beta/alpha,  b = Gamma/alpha.

1. Regimen ordering (Proposition 2).  For two regimens at a matched dose,

       dJ = dP(kappa) - a dQ(kappa) + b dR(theta)

   is affine in (a, b), so on a rectangle of (a, b) its minimum is attained at a
   vertex.  The four vertices therefore decide the sign over the whole
   continuous rectangle.  In kappa and theta the upstream trajectories do not
   change at all, so dP, dQ and dR are explicit one-dimensional integrals with
   computable Lipschitz constants: evaluating them on a fine grid and
   subtracting the Lipschitz slack gives a lower bound that holds between the
   grid points as well.  The result is a certified lower bound on dJ over the
   whole continuous box, for the discretised model.

2. The critical toxic weight (Proposition 3).  On a dose grid D_1 < ... < D_K,
   J_k(b) = A_k + b R_k with A_k = P_k - a Q_k is affine in b.  The published
   classification of a curve as having an interior optimum is a union of
   half-lines in b, so the set of b for which a window exists is exactly an
   interval (b_crit, infinity), and

       b_crit = min over k of (rho A_k - A_K) / (R_K - rho R_k),   rho = 1.05,

   taken over the doses with R_K > rho R_k.  That is a closed form: the critical
   weight need not be located on a grid, and a window cannot disappear again as
   b increases.  Each term is affine in a, so b_crit is concave and piecewise
   linear in a and its exact range over the interval of a follows from its
   breakpoints.

What remains discretised, and is reported as such: the dose grid on which a
window is defined, the (kappa, theta) grid for the window statement, and the
time grid on which the trajectories are stored.  The last is checked by
repeating the certificate on a time grid eight times finer.

Run with:  PYTHONPATH=. python scripts/run_certification.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_identifiability as ident  # noqa: E402

from src.l1_pk import L1Model, DosingRegimen, DoseEvent, InfusionSegment  # noqa: E402
from src.l1_pk.config import default_parameters  # noqa: E402
from src.l2_occupancy import simulate_occupancy, DEFAULT_L2_PARAMS  # noqa: E402
from src.l3a_sd import DEFAULT_SD_PARAMS  # noqa: E402
from src.l3b_nrhypo import DEFAULT_NRHYPPO_PARAMS  # noqa: E402

classify = ident.classify

RESULTS = Path("results")

WEIGHT = ident.WEIGHT
T_END = ident.T_END
DOSES = ident.DOSE_GRID
RHO = 1.05                      # "clearly rising" factor in ident.classify
N_EXP = DEFAULT_NRHYPPO_PARAMS.g_exponent

# The admissible box: the ranges of the published sweep.
KAPPA = (float(ident.KAPPA_GRID[0]), float(ident.KAPPA_GRID[-1]))
THETA = (float(ident.THETA_GRID[0]), float(ident.THETA_GRID[-1]))
A_BOX = (float(ident.BETA_RATIO_GRID[0]), float(ident.BETA_RATIO_GRID[-1]))
B_BOX = (float(ident.GAMMA_RATIO_GRID[0]), float(ident.GAMMA_RATIO_GRID[-1]))

# Fine one-dimensional grids used for the Lipschitz certificate.
N_KAPPA_FINE = 8001
N_THETA_FINE = 6001


# ---------------------------------------------------------------------------
# Trajectories and basis integrals
# ---------------------------------------------------------------------------

def trajectory(regimen, n_points=ident.N_POINTS, l2_params=None, params=None,
               t_end=None):
    """Upstream states for one regimen: time, occupancies, glutamate excess."""
    t_end = T_END if t_end is None else t_end
    t = np.linspace(0.0, t_end, n_points)
    r1 = L1Model(default_parameters() if params is None else params
                 ).simulate(regimen, t_end, t_eval=t)
    if not r1.success:
        raise RuntimeError("L1 integration failed")
    r2 = simulate_occupancy(t, r1.brain_ecf("KET_S"), r1.brain_ecf("KET_R"),
                            DEFAULT_L2_PARAMS if l2_params is None else l2_params)
    pre = {"t": t, "B_pyr": r2["pyr"], "B_int": r2["int"]}
    pre["glu"] = ident.glu_excess_for(pre)
    return pre


def infusion(dose, hours=ident.INFUSION_H):
    return DosingRegimen(
        infusions=[InfusionSegment(0.0, hours, dose * WEIGHT / hours)],
        s_fraction=0.5)


def bolus(dose):
    return DosingRegimen(boluses=[DoseEvent(0.0, dose * WEIGHT)], s_fraction=0.5)


def weights(t):
    """Trapezoid weights, so that integrals are plain weighted sums."""
    w = np.zeros_like(t)
    dt = np.diff(t)
    w[:-1] += dt / 2.0
    w[1:] += dt / 2.0
    return w


def PQ(pre, kappa):
    """P(kappa) and Q(kappa) for an array of kappa (vectorised).

    pre["sd_form"], if present, selects an alternative protective law used only
    by the structural sensitivity analysis: "exponential" replaces the linear
    fall of the event rate to zero by exp(-B / B_crit), which has the same
    initial slope and no ceiling.
    """
    sd = DEFAULT_SD_PARAMS
    kappa = np.atleast_1d(np.asarray(kappa, dtype=float))
    B, w = pre["B_pyr"], weights(pre["t"])
    c = sd.K_peak / sd.K_thr_0 - 1.0
    b_crit = np.clip(c / kappa, 0.0, 1.0)[:, None]
    if pre.get("sd_form", "ceiling") == "exponential":
        lam = sd.lambda_SD_0 * np.exp(-B[None, :] / b_crit)
    else:
        lam = sd.lambda_SD_0 * np.maximum(0.0, 1.0 - B[None, :] / b_crit)
    core = (sd.D_SD_0 / (1.0 + sd.kappa_D * B)) * (1.0 + pre["glu"]) * w
    P = lam @ core
    Q = lam @ (core * B)
    return P, Q


def R(pre, theta, n_exp=N_EXP):
    """R(theta) for an array of theta (vectorised)."""
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    excess = np.maximum(0.0, pre["B_int"][None, :] - theta[:, None])
    return (excess ** n_exp) @ weights(pre["t"])


def lipschitz_PQ(pre):
    """Bounds on |dP/dkappa| and |dQ/dkappa| valid for every kappa.

    lambda = lambda0 max(0, 1 - B / min(1, c/kappa)).  For kappa <= c the clip
    makes it independent of kappa; for kappa > c it is lambda0 max(0, 1 - kappa
    B / c), whose slope in kappa lies between -lambda0 B / c and 0.
    """
    sd = DEFAULT_SD_PARAMS
    B, w = pre["B_pyr"], weights(pre["t"])
    c = sd.K_peak / sd.K_thr_0 - 1.0
    core = (sd.D_SD_0 / (1.0 + sd.kappa_D * B)) * (1.0 + pre["glu"]) * w
    lp = float(np.sum(sd.lambda_SD_0 * (B / c) * core))
    lq = float(np.sum(sd.lambda_SD_0 * (B / c) * core * B))
    return lp, lq


def lipschitz_R(pre, theta_min, n_exp=N_EXP):
    """Bound on |dR/dtheta| for theta >= theta_min: n INT [B - theta_min]_+^(n-1)."""
    excess = np.maximum(0.0, pre["B_int"] - theta_min)
    if n_exp == 1.0:
        integrand = (excess > 0).astype(float)
    else:
        integrand = excess ** (n_exp - 1.0)
    return float(n_exp * np.sum(integrand * weights(pre["t"])))


# ---------------------------------------------------------------------------
# Proposition 2: the regimen ordering over the continuous box
# ---------------------------------------------------------------------------

def certify_ordering(pre_x, pre_y, n_exp=N_EXP, box=None):
    """Certified lower bound on J(x) - J(y) over the continuous box.

    Returns the vertex minimum on the published (kappa, theta) grid, the minimum
    on the fine grids, the Lipschitz slack, and the certified bound.
    """
    kap, th, a_box, b_box = box or (KAPPA, THETA, A_BOX, B_BOX)

    # (i) the referee's vertex test on the published kappa-theta grid
    Pk_x, Qk_x = PQ(pre_x, ident.KAPPA_GRID)
    Pk_y, Qk_y = PQ(pre_y, ident.KAPPA_GRID)
    dR_grid = R(pre_x, ident.THETA_GRID, n_exp) - R(pre_y, ident.THETA_GRID, n_exp)
    dP, dQ = Pk_x - Pk_y, Qk_x - Qk_y
    vertex = np.array([[[dP[i] - a * dQ[i] + b * dR_grid[j]
                         for a in a_box for b in b_box]
                        for j in range(len(ident.THETA_GRID))]
                       for i in range(len(ident.KAPPA_GRID))])
    n_vertex = int(vertex.size)

    # (ii) kappa and theta on fine grids, with Lipschitz slack
    kf = np.linspace(kap[0], kap[1], N_KAPPA_FINE)
    tf = np.linspace(th[0], th[1], N_THETA_FINE)
    Pf_x, Qf_x = PQ(pre_x, kf)
    Pf_y, Qf_y = PQ(pre_y, kf)
    dPf, dQf = Pf_x - Pf_y, Qf_x - Qf_y
    lp_x, lq_x = lipschitz_PQ(pre_x)
    lp_y, lq_y = lipschitz_PQ(pre_y)
    h_k = (kap[1] - kap[0]) / (N_KAPPA_FINE - 1)
    g_bounds = []
    for a in a_box:
        slack = (lp_x + lp_y + a * (lq_x + lq_y)) * h_k / 2.0
        g_bounds.append(float(np.min(dPf - a * dQf)) - slack)
    g_lb = min(g_bounds)

    # theta: above the peak occupancy of regimen y its toxic integral is exactly
    # zero, so dR = R_x >= 0 there with no slack; the Lipschitz certificate is
    # needed only below that peak.
    dRf = R(pre_x, tf, n_exp) - R(pre_y, tf, n_exp)
    th_hi = min(th[1], float(np.max(pre_y["B_int"])))
    if th_hi <= th[0]:
        r_lb, slack_r = 0.0, 0.0
    else:
        tsub = np.linspace(th[0], th_hi, N_THETA_FINE)
        dRs = R(pre_x, tsub, n_exp) - R(pre_y, tsub, n_exp)
        h_t = (th_hi - th[0]) / (N_THETA_FINE - 1)
        slack_r = (lipschitz_R(pre_x, th[0], n_exp)
                   + lipschitz_R(pre_y, th[0], n_exp)) * h_t / 2.0
        r_lb = min(float(np.min(dRs)) - slack_r, 0.0) if th_hi < th[1] \
            else float(np.min(dRs)) - slack_r
        # below the peak dR may be strictly positive; above it dR >= 0, so the
        # bound over the whole interval is min(bound below, 0)
        if th_hi < th[1] and float(np.min(dRs)) - slack_r > 0:
            r_lb = 0.0
    # b multiplies dR: the worst case is the smallest b if dR >= 0 everywhere,
    # the largest b otherwise.
    b_term = b_box[0] * r_lb if r_lb >= 0 else b_box[1] * r_lb
    certified = g_lb + b_term

    # Where on the published grid the ordering holds, and where dR is negative.
    full = (dP[:, None, None, None] - ident.BETA_RATIO_GRID[None, None, :, None]
            * dQ[:, None, None, None]
            + ident.GAMMA_RATIO_GRID[None, None, None, :] * dR_grid[None, :, None, None])
    neg = tf[dRf < 0]
    # smallest b at which the ordering can reverse: g / |dR| where dR < 0
    g_min = float(np.min([np.min(dPf - a * dQf) for a in a_box]))
    b_reverse = (g_min / float(-np.min(dRf))) if np.min(dRf) < 0 and g_min > 0 else None

    return {
        "vertex_evaluations": n_vertex,
        "vertex_min": float(vertex.min()),
        "vertex_all_positive": bool(np.all(vertex > 0)),
        "coefficient_free_part_min": float(np.min([np.min(dPf - a * dQf)
                                                   for a in a_box])),
        "coefficient_free_part_lower_bound": g_lb,
        "grid_fraction_ordering_holds": float(np.mean(full > 0)),
        "grid_points": int(full.size),
        "theta_range_with_negative_dR": ([float(neg.min()), float(neg.max())]
                                         if neg.size else None),
        "smallest_weight_at_which_ordering_can_reverse": b_reverse,
        "dR_min_on_fine_grid": float(np.min(dRf)),
        "dR_lower_bound": r_lb,
        "dR_nonnegative_certified": bool(r_lb >= 0),
        "certified_lower_bound": float(certified),
        "certified_positive": bool(certified > 0),
        "fine_grid": {"kappa_points": N_KAPPA_FINE, "theta_points": N_THETA_FINE},
    }


def time_above_dominance(pre_x, pre_y, theta_min):
    """Does regimen x spend at least as long above every occupancy level?

    For any exponent n >= 1,  R = n INT_theta^1 (u - theta)^(n-1) mu(u) du, where
    mu(u) is the time spent with interneuron occupancy above u.  If mu_x >= mu_y
    at every level u >= theta_min, then R_x >= R_y for every threshold at or
    above theta_min and every n >= 1 at once.
    """
    w = weights(pre_x["t"])
    levels = np.linspace(theta_min, 1.0, 2001)
    mu_x = (pre_x["B_int"][None, :] > levels[:, None]) @ w
    mu_y = (pre_y["B_int"][None, :] > levels[:, None]) @ w
    worst = float(np.min(mu_x - mu_y))
    bad = levels[(mu_x - mu_y) < 0]
    return {"dominates": bool(worst >= 0),
            "min_difference_h": worst,
            "levels_violated": [float(bad.min()), float(bad.max())] if bad.size else None}


# ---------------------------------------------------------------------------
# Proposition 3: the critical toxic weight in closed form
# ---------------------------------------------------------------------------

def critical_weight(P, Q, R_, a):
    """Exact critical b for the published classification, at fixed kappa, theta.

    P, Q, R_ are arrays over the dose grid; a may be a scalar or an array.
    Returns (b_crit, b_interior, first_dose_ok):
      b_crit      smallest b beyond which ident.classify is true, or infinity
                  where no b makes it true
      b_interior  smallest b at which the minimiser leaves the top dose
      first_dose_ok  True if the minimiser is never the lowest dose
    """
    a = np.atleast_1d(np.asarray(a, dtype=float))
    A = P[None, :] - a[:, None] * Q[None, :]               # [a, dose]
    AK, RK = A[:, -1:], R_[-1]

    # rising limb: J_K > rho J_k for some k  <=>  b > (rho A_k - A_K)/(R_K - rho R_k)
    den = RK - RHO * R_[:-1]
    num = RHO * A[:, :-1] - AK
    with np.errstate(divide="ignore", invalid="ignore"):
        cand = np.where(den[None, :] > 0, num / den[None, :], np.inf)
    b_rise = cand.min(axis=1)

    # minimiser below the top dose: J_k <= J_K for some k < K
    den2 = RK - R_[:-1]
    num2 = A[:, :-1] - AK
    with np.errstate(divide="ignore", invalid="ignore"):
        cand2 = np.where(den2[None, :] > 0, num2 / den2[None, :], np.inf)
    b_int = cand2.min(axis=1)

    # minimiser above the lowest dose for every b: a later dose with the same R
    # and smaller A always beats it
    same_r = np.isclose(R_[1:], R_[0], rtol=0.0, atol=0.0)
    first_ok = np.any(same_r[None, :] & (A[:, 1:] < A[:, :1]), axis=1)

    b_crit = np.maximum(b_rise, b_int)

    # The derivation assumes the minimiser leaves the top dose as b grows; it says
    # nothing about a curve whose minimum sits at the *lowest* dose for every b,
    # which happens when the protective limb is monotone.  Rather than return a
    # number that no weight realises, each candidate is checked against the
    # classification it is supposed to switch, and set to infinity where it does
    # not: "no interior optimum at any toxic weight".
    for i, bc in enumerate(b_crit):
        if not np.isfinite(bc):
            continue
        ok, _ = classify(P - a[i] * Q + bc * (1.0 + 1e-6) * R_, DOSES)
        if not ok:
            b_crit[i] = np.inf

    return b_crit, b_int, first_ok


def critical_weight_set(P, Q, R_, a, grid=None):
    """The set of toxic weights giving an interior optimum, without assuming a half-line.

    Proposition 3 needs the lowest dose to contribute no toxic injury, R(D_1) = 0,
    which is what stops the minimiser sliding down to it as b grows.  That holds
    throughout the published box, where interneuron occupancy at 0.05 mg/kg is
    below every threshold in the grid, but it fails in variants that saturate
    occupancy.  This routine does not assume it: it returns

        (lower, upper, half_line)

    with upper None when the set is a half-line, so a caller can tell the two
    cases apart and report the second honestly.
    """
    grid = ident.GAMMA_RATIO_GRID if grid is None else grid
    half_line = bool(R_[0] == 0.0)
    lo = float(critical_weight(P, Q, R_, a)[0][0])
    if half_line or not np.isfinite(lo):
        return (lo if np.isfinite(lo) else None), None, half_line
    base = P - a * Q
    ok = np.array([classify(base + float(b) * R_, DOSES)[0] for b in grid])
    if not ok.any():
        return None, None, half_line
    hi = float(grid[np.where(ok)[0][-1]])
    return lo, (hi if not ok[-1] else None), half_line


def critical_weight_range_in_a(P, Q, R_, a_box):
    """Exact minimum and maximum of b_crit over a continuous interval of a.

    Each candidate is affine in a, so b_rise is a minimum of affine functions:
    concave and piecewise linear.  Its minimum over an interval is at an
    endpoint; its maximum is at an endpoint or at an intersection of two
    candidates.
    """
    den = R_[-1] - RHO * R_[:-1]
    keep = den > 0
    # candidate_k(a) = (rho (P_k - a Q_k) - (P_K - a Q_K)) / den_k = c_k + a s_k
    c = (RHO * P[:-1][keep] - P[-1]) / den[keep]
    s = (-RHO * Q[:-1][keep] + Q[-1]) / den[keep]
    pts = [a_box[0], a_box[1]]
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            if s[i] != s[j]:
                x = (c[j] - c[i]) / (s[i] - s[j])
                if a_box[0] < x < a_box[1]:
                    pts.append(float(x))
    pts = np.array(pts)
    vals = critical_weight(P, Q, R_, pts)[0]
    return float(vals.min()), float(vals.max())


def classify_matches(P, Q, R_, a, b_crit):
    """ident.classify must switch from False to True exactly at b_crit."""
    base = P - a * Q
    below, _ = ident.classify(base + b_crit * (1.0 - 1e-9) * R_, DOSES)
    above, _ = ident.classify(base + b_crit * (1.0 + 1e-9) * R_, DOSES)
    return (not below) and above


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def basis_on_dose_grid(n_points):
    pre = [trajectory(infusion(float(d)), n_points) for d in DOSES]
    return pre


def window_analysis(pre_dose, label):
    """Critical weights on the published grid, and their continuous range in a."""
    kg, tg, ag = ident.KAPPA_GRID, ident.THETA_GRID, ident.BETA_RATIO_GRID
    Pg = np.array([PQ(p, kg)[0] for p in pre_dose])        # [dose, kappa]
    Qg = np.array([PQ(p, kg)[1] for p in pre_dose])
    Rg = np.array([R(p, tg) for p in pre_dose])            # [dose, theta]

    crit = np.empty((len(kg), len(tg), len(ag)))
    b_int = np.empty_like(crit)
    first_ok = np.empty_like(crit, dtype=bool)
    cont_lo = np.empty((len(kg), len(tg)))
    cont_hi = np.empty((len(kg), len(tg)))
    mismatches = 0
    rng = np.random.default_rng(20261222)
    for i in range(len(kg)):
        for j in range(len(tg)):
            c, bi, fo = critical_weight(Pg[:, i], Qg[:, i], Rg[:, j], ag)
            crit[i, j], b_int[i, j], first_ok[i, j] = c, bi, fo
            cont_lo[i, j], cont_hi[i, j] = critical_weight_range_in_a(
                Pg[:, i], Qg[:, i], Rg[:, j], A_BOX)
            for k in rng.choice(len(ag), size=3, replace=False):
                if not classify_matches(Pg[:, i], Qg[:, i], Rg[:, j], ag[k], c[k]):
                    mismatches += 1

    # The published count: grid points of b above the exact critical weight.
    bg = ident.GAMMA_RATIO_GRID
    n_above = int(np.sum(bg[None, None, None, :] > crit[..., None]))
    n_total = int(crit.size * len(bg))

    ik = int(np.argmin(np.abs(kg - ident.NOMINAL["kappa"])))
    it = int(np.argmin(np.abs(tg - ident.NOMINAL["theta"])))
    a_nom = ident.NOMINAL["beta"] / ident.NOMINAL["alpha"]
    b_nom = ident.NOMINAL["gamma"] * ident.NOMINAL["g_gain"] / ident.NOMINAL["alpha"]
    c_nom, bi_nom, _ = critical_weight(Pg[:, ik], Qg[:, ik], Rg[:, it], a_nom)
    c_nom, bi_nom = float(c_nom[0]), float(bi_nom[0])
    c_nom_finite = bool(np.isfinite(c_nom))

    # What the critical weight means in the model's own units: the toxic injury
    # it assigns to the highest dose, relative to the untreated injury.
    base0 = trajectory(DosingRegimen(boluses=[], s_fraction=0.5), len(pre_dose[0]["t"]))
    P0 = float(PQ(base0, ident.NOMINAL["kappa"])[0][0])
    tox_top_at_crit = c_nom * float(Rg[-1, it])
    tox_top_at_nom = b_nom * float(Rg[-1, it])

    # Optimum and protective range as the toxic weight varies, at the nominal
    # kappa, theta and beta/alpha (for the figure).
    A_nom = Pg[:, ik] - a_nom * Qg[:, ik]
    sweep = []
    for b in np.geomspace(B_BOX[0], B_BOX[1], 121):
        inj = A_nom + b * Rg[:, it]
        ok, imin = ident.classify(inj, DOSES)
        prot = DOSES[inj < P0]
        sweep.append({"Gamma_over_alpha": float(b), "interior_optimum": bool(ok),
                      "optimal_dose": float(DOSES[imin]),
                      "net_protective_upper": float(prot.max()) if prot.size else None})

    out = {
        "label": label,
        "weight_sweep_at_nominal": sweep,
        "critical_weight_map": crit.tolist(),
        "classification": ("minimum at an interior dose of the grid and injury at "
                           "the highest dose more than 5% above the minimum"),
        "closed_form_matches_classification": mismatches == 0,
        "n_classification_checks": int(3 * len(kg) * len(tg)),
        "minimiser_never_at_lowest_dose": bool(first_ok.all()),
        "nominal": {
            "critical_weight": c_nom if c_nom_finite else None,
            "interior_optimum_at_any_weight": c_nom_finite,
            "interior_minimum_weight": bi_nom,
            "assumed_weight": b_nom,
            "fold_margin": b_nom / c_nom if c_nom_finite else None,
            "untreated_injury_per_alpha": P0,
            "toxic_injury_at_top_dose_at_critical_weight":
                tox_top_at_crit if c_nom_finite else None,
            "as_fraction_of_untreated":
                tox_top_at_crit / P0 if c_nom_finite else None,
            "toxic_injury_at_top_dose_at_assumed_weight": tox_top_at_nom,
            "assumed_as_multiple_of_untreated": tox_top_at_nom / P0,
            "top_dose_mg_kg": float(DOSES[-1]),
        },
        "on_published_grid": {
            "n_triples": int(crit.size),
            "median": float(np.median(crit)),
            "min": float(crit.min()), "max": float(crit.max()),
            "interior_minimum_weight_median": float(np.median(b_int)),
            "interior_minimum_weight_range": [float(b_int.min()), float(b_int.max())],
            "n_grid_points_above_critical": n_above,
            "n_grid_points": n_total,
            "frac_triples_with_critical_below_assumed": float(np.mean(crit < b_nom)),
        },
        "continuous_in_beta_ratio": {
            "interval": list(A_BOX),
            "min_over_kappa_theta_grid": float(cont_lo.min()),
            "max_over_kappa_theta_grid": float(cont_hi.max()),
            "note": ("exact range over the continuous interval of beta/alpha at "
                     "each of the kappa-theta grid points"),
        },
    }
    return out, (Pg, Qg, Rg, crit)


def refinement_in_kappa_theta(pre_dose, factor=4):
    """Range of the critical weight when the kappa-theta grid is refined."""
    kg = np.linspace(KAPPA[0], KAPPA[1], factor * (len(ident.KAPPA_GRID) - 1) + 1)
    tg = np.linspace(THETA[0], THETA[1], factor * (len(ident.THETA_GRID) - 1) + 1)
    Pg = np.array([PQ(p, kg)[0] for p in pre_dose])
    Qg = np.array([PQ(p, kg)[1] for p in pre_dose])
    Rg = np.array([R(p, tg) for p in pre_dose])
    lo, hi = np.inf, -np.inf
    for i in range(len(kg)):
        for j in range(len(tg)):
            a, b = critical_weight_range_in_a(Pg[:, i], Qg[:, i], Rg[:, j], A_BOX)
            lo, hi = min(lo, a), max(hi, b)
    return {"kappa_points": len(kg), "theta_points": len(tg),
            "min": float(lo), "max": float(hi)}


def main():
    print("Trajectories on the published time grid ...")
    pre_dose = basis_on_dose_grid(ident.N_POINTS)
    i_half = int(np.where(np.isclose(DOSES, 0.5))[0][0])
    pre_bolus = trajectory(bolus(0.5))

    # The vectorised basis integrals must be the ones the sweep used.
    Pv, Qv = PQ(pre_bolus, ident.KAPPA_GRID)
    Rv = R(pre_bolus, ident.THETA_GRID)
    Pi, Qi, Ri = ident.basis_integrals(pre_bolus, ident.KAPPA_GRID, ident.THETA_GRID)
    basis_err = float(max(np.max(np.abs(Pv - Pi) / Pi), np.max(np.abs(Qv - Qi) / Qi),
                          np.max(np.abs(Rv - Ri) / np.maximum(Ri, 1e-300))))
    print(f"  vectorised basis integrals agree with the sweep's to {basis_err:.1e}")

    # ---- Proposition 2 ------------------------------------------------------
    print("Regimen ordering over the continuous box (Proposition 2) ...")
    ordering = {}
    cert = certify_ordering(pre_bolus, pre_dose[i_half])
    cert["time_above_dominance"] = time_above_dominance(pre_bolus, pre_dose[i_half],
                                                        THETA[0])
    ordering["bolus_vs_40min_0.5"] = cert
    print(f"  bolus vs 40 min at 0.5 mg/kg: vertex minimum {cert['vertex_min']:.4f} "
          f"over {cert['vertex_evaluations']} evaluations; certified lower bound "
          f"{cert['certified_lower_bound']:.4f} "
          f"(positive: {cert['certified_positive']})")
    print(f"    time-above-level dominance: {cert['time_above_dominance']}")

    for hours in (2.0, 4.0, 8.0):
        c = certify_ordering(pre_bolus, trajectory(infusion(0.5, hours)))
        ordering[f"bolus_vs_{hours:g}h_0.5"] = c
        print(f"  bolus vs {hours:g} h at 0.5 mg/kg: certified lower bound "
              f"{c['certified_lower_bound']:.4f} (positive: {c['certified_positive']})")
    c = certify_ordering(pre_dose[i_half], trajectory(infusion(0.5, 8.0)))
    ordering["40min_vs_8h_0.5"] = c
    print(f"  40 min vs 8 h at 0.5 mg/kg: certified lower bound "
          f"{c['certified_lower_bound']:.4f} (positive: {c['certified_positive']})")

    # The same test at every dose and infusion duration.  The ordering is not
    # claimed beyond what this table shows.
    a_nom = ident.NOMINAL["beta"] / ident.NOMINAL["alpha"]
    b_nom = ident.NOMINAL["gamma"] * ident.NOMINAL["g_gain"] / ident.NOMINAL["alpha"]
    k_nom, t_nom = ident.NOMINAL["kappa"], ident.NOMINAL["theta"]

    def nominal_J(pre):
        Pn, Qn = PQ(pre, k_nom)
        return float(Pn[0] - a_nom * Qn[0] + b_nom * R(pre, t_nom)[0])

    table = []
    for hours, tag in ((ident.INFUSION_H, "40min"), (2.0, "2h"), (4.0, "4h"), (8.0, "8h")):
        for d in DOSES:
            pre_b = trajectory(bolus(float(d)))
            pre_i = (pre_dose[int(np.where(np.isclose(DOSES, d))[0][0])]
                     if tag == "40min" else trajectory(infusion(float(d), hours)))
            c = certify_ordering(pre_b, pre_i)
            row = {"dose_mg_kg": float(d), "infusion": tag,
                   "nominal_bolus_minus_infusion": nominal_J(pre_b) - nominal_J(pre_i)}
            row.update({k: c[k] for k in (
                "vertex_min", "certified_lower_bound", "certified_positive",
                "grid_fraction_ordering_holds", "theta_range_with_negative_dR",
                "smallest_weight_at_which_ordering_can_reverse")})
            table.append(row)
        ok = [r["dose_mg_kg"] for r in table if r["infusion"] == tag
              and r["certified_positive"]]
        bad = [r["dose_mg_kg"] for r in table if r["infusion"] == tag
               and not r["certified_positive"]]
        print(f"  bolus vs {tag}: certified at {len(ok)} of {len(DOSES)} doses; "
              f"not certified at {bad}")
        for r in table:
            if r["infusion"] == tag and not r["certified_positive"]:
                print(f"      dose {r['dose_mg_kg']:.2f}: vertex min {r['vertex_min']:+.2f}, "
                      f"holds on {100 * r['grid_fraction_ordering_holds']:.2f}% of the grid, "
                      f"dR < 0 for theta in {r['theta_range_with_negative_dR']}, "
                      f"can reverse from b = "
                      f"{r['smallest_weight_at_which_ordering_can_reverse']}, "
                      f"nominal difference {r['nominal_bolus_minus_infusion']:+.1f}")
    ordering["bolus_vs_infusion_by_dose_and_duration"] = table

    # ---- Proposition 3 ------------------------------------------------------
    print("Critical toxic weight in closed form (Proposition 3) ...")
    window, _ = window_analysis(pre_dose, "published time grid")
    nom = window["nominal"]
    grid = window["on_published_grid"]
    print(f"  closed form reproduces the classification: "
          f"{window['closed_form_matches_classification']}")
    print(f"  nominal critical weight {nom['critical_weight']:.2f} "
          f"(assumed {nom['assumed_weight']:.0f}, x{nom['fold_margin']:.1f}); "
          f"interior minimum from {nom['interior_minimum_weight']:.2f}")
    print(f"  at the critical weight the top dose carries toxic injury equal to "
          f"{100 * nom['as_fraction_of_untreated']:.1f}% of the untreated injury")
    print(f"  on the grid: median {grid['median']:.1f}, range {grid['min']:.1f} to "
          f"{grid['max']:.1f}; {grid['n_grid_points_above_critical']} of "
          f"{grid['n_grid_points']} grid points above it")
    cont = window["continuous_in_beta_ratio"]
    print(f"  continuous in beta/alpha: {cont['min_over_kappa_theta_grid']:.1f} to "
          f"{cont['max_over_kappa_theta_grid']:.1f}")
    refine = refinement_in_kappa_theta(pre_dose)
    print(f"  kappa-theta grid refined fourfold: {refine['min']:.1f} to "
          f"{refine['max']:.1f}")

    # ---- Numerical accuracy: the same certificate on a finer time grid ------
    print("Repeating on a time grid eight times finer ...")
    n_fine = 8 * ident.N_POINTS
    pre_dose_f = basis_on_dose_grid(n_fine)
    pre_bolus_f = trajectory(bolus(0.5), n_fine)
    cert_f = certify_ordering(pre_bolus_f, pre_dose_f[i_half])
    window_f, _ = window_analysis(pre_dose_f, "time grid eight times finer")
    print(f"  ordering: certified lower bound {cert_f['certified_lower_bound']:.4f}")
    print(f"  critical weight: nominal {window_f['nominal']['critical_weight']:.2f}, "
          f"range {window_f['on_published_grid']['min']:.1f} to "
          f"{window_f['on_published_grid']['max']:.1f}")

    # The hypothesis Proposition 3 needs: no toxic injury at the lowest dose.
    r_low = {float(th): float(R(pre_dose[0], th)[0]) for th in (THETA[0], THETA[1])}
    print(f"  toxic integral at the lowest dose, at both ends of the theta range: "
          f"{r_low}")

    out = {
        "half_line_hypothesis": {
            "statement": ("Proposition 3 gives a half-line provided the lowest "
                          "dose contributes no toxic injury, R(D_1) = 0; "
                          "otherwise a large enough weight moves the minimiser "
                          "onto the lowest dose and the set is bounded above"),
            "R_at_lowest_dose": r_low,
            "holds": all(v == 0.0 for v in r_low.values()),
            "peak_interneuron_occupancy_at_lowest_dose":
                float(np.max(pre_dose[0]["B_int"])),
            "lowest_threshold_in_the_box": THETA[0],
        },
        "box": {"kappa": list(KAPPA), "theta": list(THETA),
                "beta_over_alpha": list(A_BOX), "Gamma_over_alpha": list(B_BOX)},
        "time_grid": {"T_end_h": T_END, "n_points": ident.N_POINTS},
        "vectorised_basis_max_relative_difference": basis_err,
        "regimen_ordering": ordering,
        "critical_weight": window,
        "critical_weight_refined_kappa_theta": refine,
        "finer_time_grid": {
            "n_points": n_fine,
            "regimen_ordering_bolus_vs_40min_0.5": cert_f,
            "critical_weight": window_f,
        },
    }
    (RESULTS / "certification.json").write_text(json.dumps(out, indent=2),
                                                encoding="utf-8")
    print(f"  saved {RESULTS / 'certification.json'}")


if __name__ == "__main__":
    main()
