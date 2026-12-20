# codeFit_modelV5: fit the idle V5 model to a spontaneous recording

Standalone code that finds initial values of `A`, `C`, `beta` and `gamma` for the
V5 model (`docs/organoid_modelV5.tex`) from a recording without stimulation.
The procedure is described in `docs/fit_idleModelV5.tex`. The routines are
copied from the V4 fit (`2026_controllable_net/wetware_compiler/codeV4`) and
adapted; nothing is imported from there.

## Model that is fitted

    x[n+1]   = A x[n] + eps[n],   eps ~ N(0, I_D)
    eta[i,n] = beta[i] + C[i] x[n] - gamma[i] R[i,n]
    P(spike) = E[i,n] {1 - exp(-dt * lambda_ref * exp(eta[i,n]))}
    R[i,n+1] = alpha R[i,n] + y[i,n],   E = 0 for tau_abs after a spike

The log intensity is not clipped during the fit. Clipping is applied only by
the simulator.

## Steps

All computation runs on a worker node through `salloc`. Nothing computes on a
login node. `RES` is the results directory.

| Step | Command | Output under `RES` |
|---|---|---|
| Self-test | `./salloc_v5.sh RES gpu 40 selftest python selftest_v5.py --device cuda` | printed checks |
| Preprocess | `./salloc_v5.sh RES cpu 10 prep python preprocess_v5.py --results RES` | `cleaned/rate1_abs4ms.selection.npz` |
| Reference, no latent modes | `./salloc_v5.sh RES gpu 10 ref python fit_v5.py --results RES --latent-dim 0 --seed 101 --device cuda` | `fits/rate1_w01_d0_s101/` |
| Latent fits, two per allocation | `V5_TASKS=2 ./salloc_v5.sh RES gpu 90 fits ./fit_tasks_v5.sh RES 4 80 101 202` | `fits/rate1_w01_d4_s<seed>/` |
| Summary and generation on the training slice | `./salloc_v5.sh RES gpu 20 summary python summarize_v5.py --results RES` | `summary/rate1_w01_d4.initV5.npz` |
| Counts given the inferred state | `./salloc_v5.sh RES gpu 10 diagnose python diagnose_v5.py --results RES --device cuda` | `summary/rate1_w01_d4.diagnostics.npz` |
| Evaluation on the validation slice: generation, H1, H2 | `./salloc_v5.sh RES gpu 60 eval python evaluate_v5.py --results RES --device cuda` | `summary/rate1_w01_d4.evaluation.npz` |
| Figures and report tables | `./salloc_v5.sh RES cpu 15 report bash -c "python figures_v5.py --results RES && python report_v5.py --results RES"` | `report/figures/`, `report/values.tex`, `report/tab_*.tex` |
| Node-hours used | `./budget_v5.sh RES` | printed table |

A latent fit that is interrupted continues from its last checkpoint when the
same command is run again. A finished fit is never rerun in place; see
"Continuing an ended fit" below.

## Files

| File | Content |
|---|---|
| `settings_P006640_w0_r1.json` | Every setting of the fit and of the evaluation. Stored in the metadata of every archive. |
| `units_P006640_w0_r1_rate1.json` | The 110 unit identifiers frozen from the V4 analysis. |
| `io_v5.py` | Archives (`.npz` with one `metadata_json` string), hashes, provenance, file layout. |
| `preprocess_v5.py` | Unit list, 1 ms bins, check against the V4 archive, absolute refractory filter. |
| `observations_v5.py` | One-bin log probability, slope and curvature; history and eligibility. |
| `banded_v5.py` | Banded precision of the latent trajectory and selected blocks of its inverse. |
| `model_v5.py` | Variational Gaussian trajectory inference, parameter updates, starts, the iteration and its stopping rules. |
| `convergence_v5.py` | The agreed stopping rule (fit document Eq. stop). |
| `fit_v5.py` | Runs one fit; checkpoints, continuation, receipts; loads a slice of the selection archive. |
| `simulate_v5.py` | Idle V5 generator with clipping and the absolute refractory time; population counts and the burst table. |
| `summarize_v5.py` | Selection among starts, V5 coordinates, spread across starts, generation against the training slice. |
| `diagnose_v5.py` | Spike counts given the inferred latent state; shape of the inferred state. |
| `evaluation_v5.py` | H1 (held-out neurons), H2 (forecast with a particle filter), gain over the reference. |
| `evaluate_v5.py` | Runs generation, H1 and H2 on the validation slice. |
| `figures_v5.py`, `report_v5.py` | Figures, numbers and table bodies of the report. |
| `selftest_v5.py` | Checks on small problems with known answers, including recovery of a known model and the evaluation code. |
| `salloc_v5.sh`, `fit_tasks_v5.sh`, `budget_v5.sh` | Slurm launch and node-hour accounting. |

## Archives

Every archive is a single `.npz` file with its arrays and one JSON string under
the key `metadata_json`. Read one with

    from io_v5 import load
    arrays, meta = load("RES/summary/rate1_w01_d4.initV5.npz")

Files are created exclusively and never overwritten. The metadata record the
code version, the git commit and whether the code matched it, the time, the
Slurm job, all settings, and the SHA-256 hash of every input file and code file.
Each step verifies the hash of the archive it reads.

The refractory time `tau_abs_ms` and the bin width are written by preprocessing
into the selection archive. Later steps read them from there.

## Method

`docs/fit_idleModelV5.tex` describes the method, and the code implements that
method only. There are no switches between alternative methods.

| Step | Fit document | Code |
|---|---|---|
| Trajectory inference: variational Gaussian, lower bound on the log evidence | Section 3 | `model_v5.smooth` |
| Recentring | Section 4.1 | `model_v5.recentre` |
| Recurrence update with free noise covariance, then identity noise restored | Section 4.2 | `model_v5.dynamics_step` |
| Projection, baseline, suppression | Section 4.3 | `model_v5.observation_step` |
| Agreed rule recorded; stop when 20 gains are below `em_strict_absolute_tolerance` (0.01) or at `em_max_iterations` (600) | Section 5.3 | `model_v5.fit` |
| V5 coordinates and spread across starts | Section 6 | `summarize_v5.py` |
| Counts given the inferred state | Section 7.1 | `diagnose_v5.py` |
| Free-running generation, bursts | Section 7.2 | `simulate_v5.py`, `summarize_v5.py` (training), `evaluate_v5.py` (validation) |
| H1, H2 and the gain | Sections 7.3 to 7.5 | `evaluation_v5.py` |

H1 and H2 are the A1 and A2 of the V4 analysis, renamed so that they are not
confused with the recurrence A.

The fits of P006640 were made with an earlier state of this code, then in
`codeV5/`, which also held the Laplace inference of V4 for comparison. That
state is kept in `RES/calibration/code_as_fitted_codeV5/`. The numerical
functions used by the fits are unchanged apart from the removal of the
alternative branches.

## Continuing an ended fit

`em_max_iterations` and `em_strict_absolute_tolerance` may be changed after a
fit has ended. Then

    V5_TASKS=2 V5_FIT_ARGS=--extend ./salloc_v5.sh RES gpu 40 extend ./fit_tasks_v5.sh RES 4 35 202 303

continues each fit from its last checkpoint. The final files of the earlier
ending move into `ended_at_NNN/` inside the fit directory and are recorded in
the new archive (`previous_endings`). Any other change of the fit settings is
refused.
