"""Common interface for external solver drivers."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


class SolverNotFound(RuntimeError):
    pass


class SolverRunner:
    """Write inputs -> (optionally) launch solver -> return log path.

    `dry_run=True` (default) only writes the input files, so the generators can be
    developed/tested on machines without solver licences.
    """

    executable: str = ""

    def __init__(self, workdir: str | Path):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)

    # -- to be implemented by subclasses -----------------------------------
    def write_inputs(self) -> list[Path]:
        raise NotImplementedError

    def commands(self) -> list[list[str]]:
        raise NotImplementedError

    # -- shared -------------------------------------------------------------
    def available(self) -> bool:
        return shutil.which(self.executable) is not None

    def run(self, dry_run: bool = True, timeout: int | None = None) -> Path:
        files = self.write_inputs()
        log = self.workdir / f"{self.__class__.__name__}.log"
        if dry_run:
            log.write_text("DRY RUN - files written:\n" + "\n".join(map(str, files)) + "\n\nCommands:\n"
                           + "\n".join(" ".join(c) for c in self.commands()) + "\n")
            return log
        if not self.available():
            raise SolverNotFound(f"'{self.executable}' not found on PATH")
        with log.open("w") as fh:
            for cmd in self.commands():
                fh.write(f"$ {' '.join(cmd)}\n"); fh.flush()
                subprocess.run(cmd, cwd=self.workdir, stdout=fh, stderr=subprocess.STDOUT,
                               check=True, timeout=timeout)
        return log
