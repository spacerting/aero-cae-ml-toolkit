"""COMSOL driver: batch-mode parametric sweep over an existing .mph model.

Assumption: the .mph model defines global parameters named like the sweep keys and
contains an Export node that writes results to the CSV path given by the
`results_file` parameter. Each design point is solved as an independent batch job,
which parallelises trivially on a cluster.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .base import SolverRunner


class ComsolBatch(SolverRunner):
    executable = "comsol"

    def __init__(self, workdir, model: str, design: pd.DataFrame, n_cores: int = 4):
        super().__init__(workdir)
        self.model, self.design, self.n_cores = model, design.reset_index(drop=True), n_cores

    def point_command(self, i: int, row: pd.Series) -> list[str]:
        names = ",".join(self.design.columns)
        vals = ",".join(f"{v:.8g}" for v in row.values)
        out = f"point_{i:04d}.mph"
        return [self.executable, "batch", "-np", str(self.n_cores), "-inputfile", self.model,
                "-outputfile", out, "-pname", names, "-plist", vals, "-batchlog", f"point_{i:04d}.log"]

    def commands(self):
        return [self.point_command(i, r) for i, r in self.design.iterrows()]

    def write_inputs(self):
        p = self.workdir / "design_points.csv"
        self.design.to_csv(p, index_label="point")
        sh = self.workdir / "run_sweep.sh"
        sh.write_text("#!/usr/bin/env bash\nset -e\n" + "\n".join(" ".join(c) for c in self.commands()) + "\n")
        sh.chmod(0o755)
        return [p, sh]
