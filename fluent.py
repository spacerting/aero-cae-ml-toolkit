"""ANSYS Fluent driver: generates a TUI journal file and launches Fluent in batch.

TUI command paths vary slightly between Fluent releases - review the generated
journal once against your version, then it can be reused for any number of cases.
"""
from __future__ import annotations

from pathlib import Path

from .base import SolverRunner


class FluentJournal(SolverRunner):
    executable = "fluent"

    def __init__(self, workdir, case_file: str, iterations: int = 1000, dim: str = "3ddp", n_proc: int = 4,
                 pressure_velocity: str = "coupled", momentum_scheme: str = "second-order-upwind",
                 turbulence_scheme: str = "first-order-upwind", report_surface: str | None = None,
                 residual_target: float = 1e-5):
        super().__init__(workdir)
        self.case_file, self.iterations, self.dim, self.n_proc = case_file, iterations, dim, n_proc
        self.pv, self.mom, self.turb = pressure_velocity, momentum_scheme, turbulence_scheme
        self.report_surface, self.res = report_surface, residual_target

    def journal_text(self) -> str:
        stem = Path(self.case_file).name.split(".")[0]
        lines = [
            f'/file/read-case "{self.case_file}"',
            "/mesh/check",
            "/mesh/quality",                       # prints orthogonal quality / skewness
            f"/solve/set/p-v-coupling {24 if self.pv == 'coupled' else 20}",   # 24 = Coupled, 20 = SIMPLE
            "/solve/set/discretization-scheme/mom 1" if self.mom == "second-order-upwind" else "/solve/set/discretization-scheme/mom 0",
            "/solve/set/discretization-scheme/k 0",
            "/solve/set/discretization-scheme/omega 0",
            f"/solve/monitors/residual/convergence-criteria {self.res} {self.res} {self.res} {self.res} {self.res} {self.res}",
            "/solve/initialize/hyb-initialization",
            f"/solve/iterate {self.iterations}",
        ]
        if self.report_surface:
            lines += [f"/report/surface-integrals/area-weighted-avg {self.report_surface} () pressure yes {stem}_report.srp"]
        lines += [f'/file/write-case-data "{stem}_solved.cas.h5"', "/exit yes"]
        return "\n".join(lines) + "\n"

    def write_inputs(self):
        p = self.workdir / "run.jou"
        p.write_text(self.journal_text())
        return [p]

    def commands(self):
        return [[self.executable, self.dim, "-g", f"-t{self.n_proc}", "-i", "run.jou"]]
