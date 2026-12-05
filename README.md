# cae-ml-toolkit

Computational-engineering toolkit covering the full loop from **simulation set-up** to **data pipelines**,
**ML surrogates** and **fault detection**, built around a drone-arm / drone-motor use case.

| CV claim | Where it lives |
|---|---|
| Simulation practice in Fluent, COMSOL, Abaqus, OpenFOAM, incl. meshing and solver strategy | `src/cae_ml/solvers/`, `src/cae_ml/meshing.py` |
| Automated engineering data processing and reporting in Python | `src/cae_ml/processing.py`, `src/cae_ml/reporting.py`, `src/cae_ml/cli.py` |
| ML surrogate modelling (scikit-learn, TensorFlow) | `src/cae_ml/surrogate.py` |
| Fault-detection methods | `src/cae_ml/fault_detection.py` |

## Quick start

```bash
pip install -e ".[tf,dev]"        # drop [tf] to use scikit-learn fallbacks only
cae-ml pipeline --config configs/drone_arm.yaml --out outputs
pytest -q
```

`outputs/report.html` is a single self-contained report (plots embedded). The run also writes
`doe_results.csv`, a trained `surrogate.joblib`, and ready-to-run solver inputs in `outputs/cases/`.

## Running on GitHub Actions

`.github/workflows/ci.yml` runs on every push to `main`, every pull request, weekly (Mondays), and on demand
(**Actions → pipeline → Run workflow**, optionally with another config path).

1. `test`: installs the package and runs `pytest`.
2. `run-pipeline`: runs the full `cae-ml pipeline`, posts the surrogate CV table to the job summary, and uploads
   `outputs/` (report, DOE CSV, trained model, solver inputs) as the **cae-ml-outputs** artifact.
3. `deploy-report` (optional): publishes `report.html` to GitHub Pages. Enable it with
   Settings → Pages → Source = "GitHub Actions", then add a repository variable `DEPLOY_PAGES` = `true`.

## What each part does

**Solver drivers** (`solvers/`): a shared `SolverRunner` writes inputs, then optionally launches the solver
(`run(dry_run=False)`). The default `dry_run=True` only writes files, so you can develop without licences.

- `OpenFOAMCavity`: complete parametric `icoFoam` case (blockMesh, schemes, solvers, BCs). Time step comes from a Courant limit,
  and the pressure solver switches PCG → GAMG on mesh size. `parse_check_mesh` / `parse_residuals` read logs.
- `FluentJournal`: TUI journal (read case, mesh checks, discretisation, convergence criteria, iterate, write) run with `fluent 3ddp -g -i`.
- `AbaqusBeamJob`: B31 pipe-section cantilever `.inp` (static + frequency steps) plus `.dat` parsers.
- `ComsolBatch`: one `comsol batch` job per design point with `-pname/-plist`, for sweeps on a cluster.

**Meshing and solver strategy** (`meshing.py`): three-grid Richardson extrapolation and GCI (Celik et al.), mesh-quality limit checks,
and a rule-based `recommend_strategy()` for CFD and structural problems.

**Data pipeline** (`processing.py`, `reporting.py`): ingest CSV/JSON results, robust cleaning (MAD in log space, so valid
power-law data isn't discarded), limit checks (stress ≤ yield/SF, deflection, first-mode margin), summaries, unit sanity checks, HTML report.

**Surrogates** (`surrogate.py`): Latin-hypercube DOE, log-log transform, models = Gaussian process, gradient boosting and a
TensorFlow MLP (sklearn MLP fallback). 5-fold CV picks the best model per target. Also provides GP uncertainty and permutation importance.

**Fault detection** (`fault_detection.py`): synthetic motor-vibration windows (healthy, imbalance, bearing, looseness) → spectral/statistical
features → detectors trained on **healthy data only** (IsolationForest, TF autoencoder) with a quantile threshold, plus a RandomForest diagnoser.

## Example results (default config, 1 % noise)

| | Result |
|---|---|
| Mesh study | observed order p = 2.0, fine-grid GCI = 0.10 % |
| Surrogates (5-fold CV MAPE) | GP ≈ 0.8–0.9 %, TF-MLP ≈ 1.0–1.2 %, GBM 7–37 % (weak on 120 points) |
| Hold-out R² | ≥ 0.9995 for deflection, stress, first frequency |
| Fault detection (alarm rate) | autoencoder: 3 % false alarms, 98–100 % detection; isolation forest: 0 % false alarms, 87 % on imbalance, 100 % on others |

## Limitations (read before using for real work)

- The "solver" in the demo is an analytical cantilever with synthetic discretisation error, so surrogate scores are easy and optimistic.
  Replace `benchmark.evaluate` with parsed results from real runs (`processing.load_results`).
- Vibration data is synthetic; thresholds and detection rates will differ on real sensor data.
- The Fluent, COMSOL and Abaqus drivers were **not run against the real solvers** (no licences in the dev environment).
  Only file generation and parsing are unit-tested. Check command paths and `.dat`/log formats against your versions before relying on them.
  COMSOL expects an existing `.mph` that exposes the swept parameters and exports a results CSV.
- `--no-tf` skips the TF surrogate; the autoencoder uses TF whenever it is installed.

## Layout

```
configs/drone_arm.yaml      study definition (bounds, limits, mesh study, fault settings)
src/cae_ml/                 library + CLI
tests/                      pytest suite (10 tests)
```
