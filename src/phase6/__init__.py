"""Phase 6 — Virtual Population, Emergence Test, identifiability utilities.

Provides:
    - Virtual population generation (CYP2B6, injury severity, age)
    - Emergence test (ablate L3b, perturb L2, U-shape audit)
    - Generic identifiability utilities (observability, Fisher information)

The global sensitivity analysis reported in the manuscript is NOT here: it is
scripts/run_sobol.py, which owns the 14-parameter problem definition and wrote
results/sobol.json.  A second, 10-parameter version of it used to live in this
package, unused and with different bounds; it was removed rather than left to
contradict the published analysis.
"""

from src.phase6.virtual_population import (
    VirtualSubject,
    VirtualPopulation,
    generate_virtual_population,
    CYP2B6_ALLELE_FREQ,
)
from src.phase6.emergence import (
    EmergenceResult,
    run_emergence_test,
    run_u_shape_audit,
)
from src.phase6.identifiability import (
    IdentifiabilityResult,
    check_structural_identifiability,
    compute_fim,
)
