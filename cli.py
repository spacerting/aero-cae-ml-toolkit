"""Command line: `cae-ml pipeline --config configs/drone_arm.yaml --out outputs`"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import benchmark, fault_detection as fd, meshing, processing, reporting, surrogate
from .solvers import AbaqusBeamJob, ComsolBatch, FluentJournal, OpenFOAMCavity


def run_pipeline(cfg: dict, out: Path, include_tf: bool = True) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    mat = {k: (float(v) if k != "name" else v) for k, v in cfg["material"].items()}
    rep = reporting.Report("Drone arm: CAE + ML study")

    # 1. Mesh convergence (GCI) --------------------------------------------------------
    ms = cfg["mesh_study"]; nom = ms["nominal"]
    exact_defl = float(benchmark.cantilever_response(nom["L"], nom["D"], nom["t"], nom["F"], mat["E"], mat["rho"])[0])
    h = ms["h"]; vals = [benchmark.synthetic_fe_result(x, exact_defl) for x in h]
    gci = meshing.grid_convergence_index(*vals, r=ms["ratio"])
    rep.add("1. Mesh convergence (GCI)",
            f"Observed order p = {gci.p_observed:.2f}; fine-grid GCI = {100*gci.gci_fine:.3f} %; "
            f"asymptotic ratio = {gci.asymptotic_ratio:.3f} (≈1 means asymptotic range). "
            "Solver values here are synthetic (analytic result + h² error); replace with real FE/CFD output.",
            tables=[pd.DataFrame({"h [m]": h, "tip deflection [mm]": np.array(vals) * 1e3})],
            figures=[reporting.plot_mesh_convergence(h, np.array(vals) * 1e3, gci.f_exact * 1e3)])
    strat = meshing.recommend_strategy("structural_static", n_cells=50_000)
    rep.add("2. Solver strategy (structural static)", tables=[pd.DataFrame(strat, index=["recommendation"]).T])

    # 2. DOE -> "solver" -> clean -> check -------------------------------------------------
    doe = surrogate.latin_hypercube(cfg["design_space"], cfg["doe"]["n_samples"], cfg["doe"]["seed"])
    data = benchmark.evaluate(doe, mat, noise=cfg["doe"].get("noise", 0.0), seed=cfg["doe"]["seed"])
    data.to_csv(out / "doe_results.csv", index=False)
    data, log = processing.clean(data, benchmark.TARGETS)
    lim = cfg["limits"]
    chk = processing.check_limits(data, {"max_stress": (None, mat["yield"] / lim["safety_factor"]),
                                         "tip_deflection": (None, lim["max_tip_deflection"]), "f1": (lim["min_f1"], None)})
    data["feasible"] = chk["all_ok"]
    rep.add("3. Data processing", f"Cleaning log: {log}. Feasible designs (stress ≤ yield/SF, deflection and first-mode limits from config): "
            f"{int(data['feasible'].sum())}/{len(data)}.", tables=[processing.summarise(data, benchmark.FEATURES + benchmark.TARGETS)])

    # 3. Surrogates ---------------------------------------------------------------------------
    n_test = max(20, len(data) // 5)
    test, train = data.iloc[:n_test], data.iloc[n_test:]
    suite = surrogate.SurrogateSuite(benchmark.FEATURES, benchmark.TARGETS)
    cv = suite.cross_validate(train, include_tf=include_tf)
    suite.fit(train, include_tf=include_tf)
    hold = suite.evaluate_holdout(test)
    pred = suite.predict(test)
    suite.save(out / "surrogate.joblib")
    rep.add("4. Surrogate models", f"Best model per target (5-fold CV, lowest MAPE): {suite.best}",
            tables=[cv.set_index(["target", "model"]), hold],
            figures=[reporting.plot_parity(test[t].to_numpy(), pred[t].to_numpy(), t) for t in benchmark.TARGETS])
    rep.add("5. Feature importance (max_stress)", tables=[suite.importance(test, "max_stress").to_frame("permutation importance")])

    # 4. Fault detection -----------------------------------------------------------------------
    fc = cfg["fault_detection"]
    ds = fd.make_dataset(fc["n_per_class"], fc["fs"], fc["rpm"], fc["seed"])
    healthy = ds[ds.label == "healthy"].drop(columns="label").sample(frac=1, random_state=0)
    test_ds = fd.make_dataset(60, fc["fs"], fc["rpm"], fc["seed"] + 1)
    figs, tabs = [], []
    for method in ["isolation_forest", "autoencoder"]:
        det = fd.FaultDetector(method).fit(healthy)   # fit() holds out 20 % of healthy data to set the alarm threshold
        res = fd.evaluate_detector(det, test_ds); res.columns = [method]; tabs.append(res)
        figs.append(reporting.plot_fault_scores(det.score(test_ds.drop(columns="label")), test_ds.label.to_numpy(), det.threshold, method))
    _, acc, cm = fd.train_diagnoser(ds, test_ds)
    rep.add("6. Fault detection (trained on healthy data only)",
            f"Autoencoder backend: {fd.AutoencoderDetector().backend}. Alarm rate per class (healthy row = false-alarm rate). "
            f"Supervised diagnosis accuracy (RandomForest): {acc:.3f}.",
            tables=[pd.concat(tabs, axis=1), cm], figures=figs)

    # 5. Solver input generation (dry-run) -----------------------------------------------------
    cases = out / "cases"
    OpenFOAMCavity(cases / "openfoam_cavity", n=40).run(dry_run=True)
    FluentJournal(cases / "fluent", "duct.cas.h5", iterations=800).run(dry_run=True)
    AbaqusBeamJob(cases / "abaqus", **{k: nom[k] for k in ("L", "D", "t", "F")}, E=mat["E"], rho=mat["rho"]).run(dry_run=True)
    ComsolBatch(cases / "comsol", "arm.mph", doe.head(5)).run(dry_run=True)
    rep.add("7. Solver inputs", "OpenFOAM, Fluent, Abaqus and COMSOL inputs were generated in `cases/` (dry run).")

    return rep.save(out / "report.html")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cae-ml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pipeline", help="run the full demo pipeline and write an HTML report")
    p.add_argument("--config", default="configs/drone_arm.yaml"); p.add_argument("--out", default="outputs")
    p.add_argument("--no-tf", action="store_true", help="skip TensorFlow models")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    path = run_pipeline(cfg, Path(a.out), include_tf=not a.no_tf)
    print(f"Report written to {path}")


if __name__ == "__main__":
    main()
