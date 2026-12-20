# Synthetic V5 organoid trained to balance a pole

Tests the method of Robbins et al. 2026 (`papers/`) on a synthetic organoid: model V5
(`docs/organoid_modelV5.tex`) with the idle fit of `codeFit_modelV5/`. Method, decisions
and equations: `docs/train_RL_plant_modelV5_take1.tex`.

All computation goes through `salloc_v5.sh` (worker node, account in the settings).
`RES` is the results directory, e.g. `tmp/2026_P006640_w0_1Hz_r1_V5rl_take1`.
Set `V5_SETTINGS=$PWD/settings_rl_P006640_w0_r1.json` for the closed-loop steps and
`V5_CPUS=64` to get more cores. Archives are never overwritten.

## 1. Stimulation: is the idle network suitable?

| Step | Command | Output |
| --- | --- | --- |
| Reference numbers of the paper | `./salloc_v5.sh RES cpu 10 zenodo python zenodo_reference.py --results RES` | `RES/zenodo/reference.json` |
| Record and stimulate phases, scan of the input scale | `./salloc_v5.sh RES cpu 20 stimulate python stimulate_v5.py --results RES` | `RES/stimulate/scan.npz` |
| Connectivity measures, rule counts, unit roles | `./salloc_v5.sh RES cpu 20 select python select_v5.py --results RES --chi 40 --zeta 0.6 --tag chi40_zeta0.6` | `RES/stimulate/chi40_zeta0.6.selection.json`, `.table.txt` |

## 2. Closed loop and training

`train_v5.py --experiment <name>` runs one process; `--part` sets its random numbers and
`--tag` its file name. Several processes run side by side inside one allocation (see
`RES/slurm/job_main.sh` for the runs of the report).

| Experiment | What it does | Output `RES/train/` |
| --- | --- | --- |
| `random_controller` | Decoder counts replaced by Poisson noise; gives the proficiency threshold | `random_controller<tag>_part0.npz` |
| `gainmap` | Fixed multipliers of the two encoders on a grid, no plasticity | `gainmap<tag>_part<k>.npz` |
| `cycled` | Cycles in the order of `--order` (none, random, pairs, adaptive), repeated `--rounds` times, rests in closed form | `cycled<tag>_part<k>.npz` |
| `continuous` | One condition in every cycle (`--order none`, `random`, `pairs`, `adaptive`, or `always` = a random pair after every episode; default adaptive) | `continuous<tag>_part<k>.npz` |
| `patterns` | Every ordered pair delivered once to a resting organoid; multipliers afterwards | `patterns<tag>_part<k>.npz` |

Options: `--delta 0` switches plasticity off; `--plasticity-seed` draws another set of
plasticity vectors (another synthetic organoid); `--chi`, `--normalization`, `--rho-g`,
`--pool`, `--cycle-sec` override the settings.

## 3. Report

| Step | Command | Output |
| --- | --- | --- |
| Text summary | `python summarize_rl_v5.py --results RES --runs cycled_main` (or `--gainmap gainmap_main`) | printed |
| Numbers and tables | `python report_rl_v5.py --results RES` | `RES/report/summary_rl.npz`, `values.tex`, `tab_*.tex` |
| Figures | `python figures_rl_v5.py --results RES` | `RES/report/figures/` |
| Node-hours used | `./budget_v5.sh RES > RES/slurm/budget.txt` | `RES/slurm/budget.txt`; run it before `report_rl_v5.py`, which reads the total |

The archive sets that the report reads are named under `report_sets` in the settings.

## Files

| File | Content |
| --- | --- |
| `organoid_v5.py` | Batched V5 organoid: pulse input, depletion, fast and slow filters, plastic input gains, rests |
| `stimulate_v5.py` | Spontaneous run (candidate units by rate) and single-pulse stimulation of every unit for every (chi, zeta) |
| `select_v5.py` | First-order and multi-order connectivity, burst probability, configurations that pass the paper's rules, ranking by two-sided separation |
| `zenodo_reference.py` | Summary of the paper's deposited data, read with a restricted unpickler |
| `loop_v5.py` | Cartpole, encoding and decoding, episodes and cycles, random controller, delivery rule and pattern values |
| `train_v5.py` | The experiments of section 2 |
| `summarize_rl_v5.py` | Loaders, table of cycles, text summaries |
| `report_rl_v5.py`, `figures_rl_v5.py` | Numbers, tables and figures of the report |
| `settings_stim_P006640_w0_r1.json` | Parameters of the stimulation tools; `fit_archive` points to the idle fit |
| `settings_rl_P006640_w0_r1.json` | Parameters of the closed loop and of training |
| `io_v5.py`, `salloc_v5.sh`, `budget_v5.sh` | Archive convention and Slurm helpers copied from `codeFit_modelV5/` |

The paper's data are expected in `tmp/zenodo_17684862_robbins2026/`
(https://doi.org/10.5281/zenodo.17684862).
