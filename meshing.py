"""Mesh-convergence tools and rule-based solver strategy.

* grid_convergence_index(): Richardson extrapolation + GCI (Celik et al., 2008 / ASME V&V 20)
* check_mesh_quality(): thresholds for common quality metrics
* recommend_strategy(): defensible default solver/discretisation choices per physics
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict


@dataclass
class GCIResult:
    f_exact: float        # Richardson-extrapolated value
    p_observed: float     # observed order of convergence
    gci_fine: float       # GCI on fine grid (fraction, e.g. 0.01 = 1 %)
    gci_coarse: float
    asymptotic_ratio: float  # ~1.0 => in asymptotic range
    monotonic: bool

    def asdict(self):
        return asdict(self)


def grid_convergence_index(f_coarse: float, f_medium: float, f_fine: float, r: float = 2.0,
                           Fs: float = 1.25) -> GCIResult:
    """Three-grid GCI with constant refinement ratio r (h_coarse = r*h_medium = r^2*h_fine)."""
    e32 = f_medium - f_coarse
    e21 = f_fine - f_medium
    if e21 == 0 or e32 == 0:
        raise ValueError("Solutions identical on two grids: cannot estimate order.")
    monotonic = (e32 * e21) > 0
    p = abs(math.log(abs(e32 / e21))) / math.log(r)
    f_ext = f_fine + (f_fine - f_medium) / (r**p - 1.0)
    ea21 = abs((f_medium - f_fine) / f_fine)
    ea32 = abs((f_coarse - f_medium) / f_medium)
    gci_fine = Fs * ea21 / (r**p - 1.0)
    gci_coarse = Fs * ea32 / (r**p - 1.0)
    asym = gci_coarse / (r**p * gci_fine) if gci_fine > 0 else float("nan")
    return GCIResult(f_ext, p, gci_fine, gci_coarse, asym, monotonic)


# max allowed values (None = no hard limit) - typical solver-guideline numbers
QUALITY_LIMITS = {
    "max_non_orthogonality": 70.0,   # deg (OpenFOAM: <70 OK, >85 fatal)
    "max_skewness": 4.0,             # OpenFOAM face skewness
    "max_aspect_ratio": 1000.0,
    "max_skewness_fluent": 0.85,     # Fluent cell equiangle skewness
    "min_orthogonal_quality": 0.1,   # Fluent (min, bigger is better)
    "min_jacobian": 0.0,             # FE: must be > 0
}


def check_mesh_quality(metrics: dict) -> dict:
    """Return {metric: (value, ok)} for each supplied metric with a known limit."""
    out = {}
    for key, val in metrics.items():
        lim = QUALITY_LIMITS.get(key)
        if lim is None:
            continue
        ok = val >= lim if key.startswith("min_") else val <= lim
        if key == "min_jacobian":
            ok = val > lim
        out[key] = (val, bool(ok))
    return out


def recommend_strategy(physics: str, n_cells: int = 0, steady: bool = True, mach: float = 0.0) -> dict:
    """Rule-based starting point for mesh + solver settings (always verify with a convergence study)."""
    physics = physics.lower()
    s: dict = {"physics": physics}
    if physics == "cfd_incompressible":
        s.update(
            solver="SIMPLEC (pressure-based, coupled if n_cells<5e6)" if steady else "PISO / fractional-step",
            turbulence="k-omega SST with y+ ~ 1 (wall-resolved) or y+ 30-100 with wall functions",
            discretisation="2nd-order upwind (momentum), linear-upwind for turbulence once converged",
            mesh="prism layers (>=10, growth<=1.2), non-orthogonality<70 deg, refine wake/rotor regions",
            linear_solver="GAMG for p, symGaussSeidel/smoothSolver for U,k,omega",
            convergence="scaled residuals <1e-5 AND monitored force coefficients flat to <0.1 %",
        )
    elif physics == "cfd_compressible":
        s.update(
            solver="density-based coupled implicit" if mach > 0.3 else "pressure-based coupled",
            turbulence="k-omega SST", discretisation="2nd-order upwind, Roe-FDS/AUSM flux",
            mesh="shock-adapted refinement, y+ ~ 1", convergence="mass imbalance <0.1 %, flat monitors",
        )
    elif physics == "structural_static":
        direct = n_cells < 400_000
        s.update(
            solver="direct sparse (MUMPS/PARDISO)" if direct else "iterative (PCG + AMG/ILU)",
            element="quadratic tets/hexes (C3D10/C3D20R) or beams/shells for slender parts",
            mesh="refine at fillets/holes/load paths; check stress is mesh-converged with GCI",
            convergence="force residual <1e-3, displacement correction <1e-2 (Abaqus defaults)",
        )
    elif physics == "structural_modal":
        s.update(solver="Lanczos / block-Lanczos eigen-solver", element="same mesh as static, mass-consistent",
                 mesh="min. ~10 elements per bending half-wave", convergence="frequency change <1 % on refinement")
    elif physics == "structural_nonlinear":
        s.update(solver="Newton-Raphson with automatic incrementation + line search",
                 mesh="hex/reduced-integration, hourglass control", convergence="residual <5e-3 of average force")
    else:
        raise ValueError(f"Unknown physics '{physics}'")
    return s
