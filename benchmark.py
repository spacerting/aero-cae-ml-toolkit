"""Analytical drone-arm benchmark (hollow-tube cantilever with tip load).

Serves two purposes:
  1. Ground truth to verify FE/CFD set-ups (Abaqus beam model, COMSOL, ...).
  2. A cheap "solver" so the surrogate / reporting pipeline runs anywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["L", "D", "t", "F"]
TARGETS = ["tip_deflection", "max_stress", "f1"]


def tube_section(D, t):
    """Area and second moment of area of a thin-walled circular tube."""
    Di = D - 2.0 * t
    A = np.pi / 4.0 * (D**2 - Di**2)
    I = np.pi / 64.0 * (D**4 - Di**4)
    return A, I


def cantilever_response(L, D, t, F, E=70e9, rho=1600.0):
    """Euler-Bernoulli tip deflection [m], root bending stress [Pa], 1st bending freq [Hz]."""
    L, D, t, F = map(np.asarray, (L, D, t, F))
    A, I = tube_section(D, t)
    defl = F * L**3 / (3.0 * E * I)
    sigma = F * L * (D / 2.0) / I
    f1 = (1.875104**2 / (2.0 * np.pi)) * np.sqrt(E * I / (rho * A * L**4))
    return defl, sigma, f1


def evaluate(df: pd.DataFrame, material: dict, noise: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Append analytical responses to design points. `noise` = relative log-normal scatter (mimics mesh/solver noise)."""
    d, s, f = cantilever_response(df["L"], df["D"], df["t"], df["F"], material["E"], material["rho"])
    out = df.copy()
    rng = np.random.default_rng(seed)
    jit = (lambda x: x * np.exp(rng.normal(0, noise, size=len(out)))) if noise else (lambda x: x)
    out["tip_deflection"], out["max_stress"], out["f1"] = jit(d), jit(s), jit(f)
    out["mass"] = tube_section(out["D"], out["t"])[0] * out["L"] * material["rho"]
    return out


def synthetic_fe_result(h: float, exact: float, c: float = 8.0, p: float = 2.0) -> float:
    """Mimic a discretisation-error-contaminated FE result: f(h) = exact * (1 + c h^p)."""
    return float(exact * (1.0 + c * h**p))
