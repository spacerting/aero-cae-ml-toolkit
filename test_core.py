import numpy as np
import pandas as pd
import pytest

from cae_ml import benchmark, meshing, processing, surrogate
from cae_ml.solvers import AbaqusBeamJob, ComsolBatch, FluentJournal, OpenFOAMCavity, SolverNotFound
from cae_ml.solvers.openfoam import parse_check_mesh, parse_residuals

MAT = {"E": 70e9, "rho": 1600.0}


def test_cantilever_matches_hand_calc():
    d, s, f = benchmark.cantilever_response(0.25, 0.02, 0.002, 15.0, **MAT)
    I = np.pi / 64 * (0.02**4 - 0.016**4)
    assert d == pytest.approx(15 * 0.25**3 / (3 * 70e9 * I))
    assert s == pytest.approx(15 * 0.25 * 0.01 / I)
    assert 100 < f < 2000


def test_gci_recovers_order_and_exact():
    exact = 1.0
    vals = [benchmark.synthetic_fe_result(h, exact) for h in (0.04, 0.02, 0.01)]
    g = meshing.grid_convergence_index(*vals, r=2.0)
    assert g.p_observed == pytest.approx(2.0, abs=1e-6)
    assert g.f_exact == pytest.approx(exact, rel=1e-9)
    assert g.monotonic and g.asymptotic_ratio == pytest.approx(1.0, abs=0.01)


def test_quality_and_strategy():
    q = meshing.check_mesh_quality({"max_non_orthogonality": 75, "min_orthogonal_quality": 0.3})
    assert q["max_non_orthogonality"][1] is False and q["min_orthogonal_quality"][1] is True
    assert "direct" in meshing.recommend_strategy("structural_static", 1000)["solver"]
    assert "iterative" in meshing.recommend_strategy("structural_static", 1_000_000)["solver"]
    with pytest.raises(ValueError):
        meshing.recommend_strategy("magic")


def test_cleaning_keeps_skewed_valid_data_and_drops_bad():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": np.exp(rng.normal(0, 0.8, 300))})
    n_ok = len(processing.clean(df, ["x"])[0])
    assert n_ok >= 295
    bad = pd.concat([df, pd.DataFrame({"x": [np.nan, np.inf, 1e9]})], ignore_index=True)
    out, log = processing.clean(bad, ["x"])
    assert log["dropped_outliers"] >= 1 and np.isfinite(out["x"]).all() and out["x"].max() < 1e6


def test_surrogate_accuracy_on_noisy_data():
    bounds = {"L": [0.15, 0.4], "D": [0.012, 0.03], "t": [0.0008, 0.003], "F": [5, 25]}
    df = benchmark.evaluate(surrogate.latin_hypercube(bounds, 100, 1), MAT, noise=0.01, seed=1)
    test = benchmark.evaluate(surrogate.latin_hypercube(bounds, 40, 2), MAT)
    s = surrogate.SurrogateSuite(benchmark.FEATURES, ["tip_deflection"])
    s.fit(df, include_tf=False)
    assert s.evaluate_holdout(test)["mape"].iloc[0] < 0.05
    mean, std = s.predict_with_uncertainty(test, "tip_deflection")
    assert (std > 0).all() and mean.shape == (40,)


def test_openfoam_files_and_parsers(tmp_path):
    c = OpenFOAMCavity(tmp_path, n=20, reynolds=10)
    c.run(dry_run=True)
    assert (tmp_path / "system/blockMeshDict").exists() and "(20 20 1)" in (tmp_path / "system/blockMeshDict").read_text()
    assert c.delta_t == 0.002  # floor of Co*dx/U = 0.0025, so Co <= 0.5 and c.nu == pytest.approx(0.01)
    assert "GAMG" in OpenFOAMCavity(tmp_path, n=300).p_solver_block()
    log = "cells:            400\nMesh non-orthogonality Max: 0 average: 0\nMax skewness = 0.5\nMax aspect ratio = 1\nMesh OK.\n"
    q = parse_check_mesh(log)
    assert q["n_cells"] == 400 and q["mesh_ok"] and q["max_skewness"] == 0.5
    r = parse_residuals("Time = 0.005\nSmoothSolver:  Solving for Ux, Initial residual = 1e-3, Final residual = 1e-7, No Iterations 2\n")
    assert r.iloc[0]["field"] == "Ux" and r.iloc[0]["initial_residual"] == 1e-3


def test_other_solver_inputs(tmp_path):
    AbaqusBeamJob(tmp_path / "a", n_elem=4).run(dry_run=True)
    inp = (tmp_path / "a/arm.inp").read_text()
    assert inp.count("B31") == 1 and "ENCASTRE" in inp and "-15" in inp
    FluentJournal(tmp_path / "f", "x.cas.h5").run(dry_run=True)
    assert "/solve/iterate 1000" in (tmp_path / "f/run.jou").read_text()
    ComsolBatch(tmp_path / "c", "m.mph", pd.DataFrame({"L": [0.2, 0.3], "D": [0.02, 0.02]})).run(dry_run=True)
    assert "-pname L,D" in (tmp_path / "c/run_sweep.sh").read_text()


def test_real_run_without_solver_raises(tmp_path):
    with pytest.raises(SolverNotFound):
        OpenFOAMCavity(tmp_path).run(dry_run=False)
