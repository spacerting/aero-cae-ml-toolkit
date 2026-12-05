"""OpenFOAM driver: parametric lid-driven-cavity case (icoFoam) + log parsers.

The cavity is the canonical verification case; the same generator pattern
(templated dictionaries, auto-selected linear solvers, checkMesh gate) carries over
to simpleFoam / pimpleFoam cases for ducts, rotors, etc.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd

from .base import SolverRunner

HEADER = """FoamFile
{{
    version 2.0;
    format  ascii;
    class   {cls};
    {loc}
    object  {obj};
}}
"""


def _hdr(obj, cls="dictionary", loc=""):
    return HEADER.format(cls=cls, obj=obj, loc=f'location "{loc}";' if loc else "")


class OpenFOAMCavity(SolverRunner):
    executable = "icoFoam"

    def __init__(self, workdir, n: int = 20, reynolds: float = 10.0, lid_velocity: float = 1.0,
                 end_time: float = 0.5, courant: float = 0.5, size: float = 0.1):
        super().__init__(workdir)
        self.n, self.Re, self.U, self.end_time, self.Co, self.size = n, reynolds, lid_velocity, end_time, courant, size

    # ---- derived settings (solver strategy) -------------------------------
    @property
    def n_cells(self) -> int:
        return self.n * self.n

    @property
    def nu(self) -> float:
        return self.U * self.size / self.Re

    @property
    def delta_t(self) -> float:
        """Time step from Courant limit dt = Co*dx/U, floored to 1 significant figure (never exceeds Co)."""
        dt = self.Co * (self.size / self.n) / self.U
        mag = 10 ** math.floor(math.log10(dt))
        return float(f"{math.floor(dt / mag * (1 + 1e-9)) * mag:.6g}")

    def p_solver_block(self) -> str:
        if self.n_cells > 50_000:   # big meshes: multigrid pays off
            return ("{ solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol 0.05;\n"
                    "        cacheAgglomeration true; nCellsInCoarsestLevel 10; agglomerator faceAreaPair; mergeLevels 1; }")
        return "{ solver PCG; preconditioner DIC; tolerance 1e-6; relTol 0.05; }"

    # ---- file writers ------------------------------------------------------
    def write_inputs(self) -> list[Path]:
        d = self.workdir
        (d / "system").mkdir(exist_ok=True); (d / "constant").mkdir(exist_ok=True); (d / "0").mkdir(exist_ok=True)
        s, n = self.size, self.n
        files = {
            "system/blockMeshDict": _hdr("blockMeshDict") + f"""
convertToMeters {s};
vertices ( (0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 0.1) (1 0 0.1) (1 1 0.1) (0 1 0.1) );
blocks ( hex (0 1 2 3 4 5 6 7) ({n} {n} 1) simpleGrading (1 1 1) );
edges ();
boundary
(
    movingWall  {{ type wall;  faces ((3 7 6 2)); }}
    fixedWalls  {{ type wall;  faces ((0 4 7 3) (2 6 5 1) (1 5 4 0)); }}
    frontAndBack{{ type empty; faces ((0 3 2 1) (4 5 6 7)); }}
);
""",
            "system/controlDict": _hdr("controlDict") + f"""
application icoFoam;
startFrom startTime; startTime 0;
stopAt endTime; endTime {self.end_time};
deltaT {self.delta_t};
writeControl runTime; writeInterval {self.end_time};
writeFormat ascii; writePrecision 8; timeFormat general; timePrecision 6;
runTimeModifiable true;
""",
            "system/fvSchemes": _hdr("fvSchemes") + """
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; grad(p) Gauss linear; }
divSchemes { default none; div(phi,U) Gauss linear; }
laplacianSchemes { default Gauss linear orthogonal; }
interpolationSchemes { default linear; }
snGradSchemes { default orthogonal; }
""",
            "system/fvSolution": _hdr("fvSolution") + f"""
solvers
{{
    p      {self.p_solver_block()}
    pFinal {{ $p; relTol 0; }}
    U      {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-5; relTol 0; }}
}}
PISO {{ nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }}
""",
            "constant/transportProperties": _hdr("transportProperties") + f"\nnu [0 2 -1 0 0 0 0] {self.nu:.8g};\n",
            "0/U": _hdr("U", "volVectorField", "0") + f"""
dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField
{{
    movingWall  {{ type fixedValue; value uniform ({self.U} 0 0); }}
    fixedWalls  {{ type noSlip; }}
    frontAndBack{{ type empty; }}
}}
""",
            "0/p": _hdr("p", "volScalarField", "0") + """
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    movingWall  { type zeroGradient; }
    fixedWalls  { type zeroGradient; }
    frontAndBack{ type empty; }
}
""",
        }
        paths = []
        for rel, text in files.items():
            p = d / rel
            p.write_text(text)
            paths.append(p)
        return paths

    def commands(self):
        return [["blockMesh"], ["checkMesh"], ["icoFoam"]]


# ---- log parsers --------------------------------------------------------------
def parse_check_mesh(text: str) -> dict:
    """Extract mesh size and quality metrics from a checkMesh log."""
    def grab(pattern, cast=float):
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else None
    return {
        "n_cells": grab(r"cells:\s+(\d+)", int),
        "max_non_orthogonality": grab(r"non-orthogonality Max:\s*([\d.eE+-]+)"),
        "max_skewness": grab(r"Max skewness =\s*([\d.eE+-]+)"),
        "max_aspect_ratio": grab(r"Max aspect ratio =\s*([\d.eE+-]+)"),
        "mesh_ok": "Mesh OK" in text,
    }


def parse_residuals(text: str) -> pd.DataFrame:
    """Initial residual history per field from an OpenFOAM solver log."""
    rows, t = [], None
    for line in text.splitlines():
        m = re.match(r"^Time = ([\d.eE+-]+)", line)
        if m:
            t = float(m.group(1)); continue
        m = re.search(r"Solving for (\w+), Initial residual = ([\d.eE+-]+)", line)
        if m and t is not None:
            rows.append({"time": t, "field": m.group(1), "initial_residual": float(m.group(2))})
    return pd.DataFrame(rows, columns=["time", "field", "initial_residual"])
