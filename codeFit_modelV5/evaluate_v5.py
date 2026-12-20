#!/usr/bin/env python
"""Evaluate the selected fit on the validation slice (fit document, Section 7).

Three evaluations, none of which changes a fitted value:

  generation  the idle V5 model runs freely for the length of the slice; rates,
              population counts and bursts are compared with the recording;
  H1          spikes of held-out neurons predicted from the visible neurons;
  H2          spikes forecast from the population `lead` bins earlier and the
              neuron's own recent spikes.

Reads the summary archive for the selected values and the selection archive
for the spikes.  Writes <results>/summary/<cohort>_<window>_d<D>.evaluation.npz.
"""
import argparse
import sys
import time

import numpy as np
import torch

from evaluation_v5 import boundary_prior, folds_from_rates, gains, predict_h1, predict_h2, reference_prediction
from fit_v5 import open_selection, segment
from io_v5 import load, load_settings, provenance, read_json, results_layout, save, write_json
from model_v5 import Data
from simulate_v5 import burst_table, population_counts, simulate


def burst_facts(table, y, window, threshold, seconds):
    """Summary of the bursts of one spike array."""
    counts = population_counts(y, window)
    inside = counts >= threshold
    n = len(table["start_sec"])
    def middle(values):
        return dict(mean=float(np.mean(values)), median=float(np.median(values))) if len(values) else None
    return dict(bursts=int(n), bursts_per_minute=float(60*n/seconds),
                duration_ms=middle(1000*table["duration_sec"]), interval_sec=middle(table["interval_sec"]),
                participation=middle(table["participation"]), peak_count=middle(table["peak_count"]),
                largest_count=int(counts.max()), spikes=int(counts.sum()),
                spikes_in_burst_windows=int(counts[inside].sum()),
                share_of_spikes_in_burst_windows=float(counts[inside].sum()/max(counts.sum(), 1)),
                time_in_burst_windows=float(inside.mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", required=True)
    parser.add_argument("--settings", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    started = time.monotonic()

    cfg, settings_record = load_settings(args.settings)
    layout = results_layout(args.results, cfg)
    target = layout["evaluation"]
    if target.exists():
        sys.exit(f"{target} exists; never overwritten.")
    d = cfg["latent_dim"]

    receipt = read_json(layout["summary"].with_suffix(".json"))
    S, summary_meta = load(layout["summary"], expect_sha256=receipt["sha256"])
    chosen = int(summary_meta["summary"]["selected_seed"])
    model = {k: S[k] for k in ("A", "C", "beta", "gamma")}                 # V5 coordinates
    reference_dir = layout["fit_dir"](0, cfg["reference_seed"])
    reference_sha = read_json(reference_dir/"completed.json")["sha256"]
    reference, _ = load(reference_dir/"fit.npz", expect_sha256=reference_sha)

    arrays, selection_meta, timing, selection_sha = open_selection(layout, cfg)
    dt, logdt = timing["dt"], timing["log_dt_lambda"]
    train_left, train_right = [int(v) for v in arrays["train_steps"]]
    left, right = [int(v) for v in arrays["valid_steps"]]
    if left != train_right:
        sys.exit("The validation slice must start where the training slice ends.")
    V = right-left
    window = int(round(cfg["check_count_window_ms"]/cfg["time_step_ms"]))
    threshold = cfg["burst_min_spikes"]
    inputs = {str(layout["summary"]): receipt["sha256"], str(layout["selection"]): selection_sha,
              str(reference_dir/"fit.npz"): reference_sha}

    y, r, gate, _ = segment(arrays, timing, cfg, left, right)
    spikes = int(y.sum())
    recorded_rate = y.mean(axis=0)/dt
    lp0, lq0 = reference_prediction(r, gate, reference, logdt)
    print(f"validation slice: {V} bins, {y.shape[1]} units, {spikes} spikes", flush=True)

    # ------------------------------------------------------------------ free-running generation
    warmup = int(round(cfg["check_warmup_sec"]/dt))
    recorded_table = burst_table(y, window, threshold, dt)
    recorded_bursts = burst_facts(recorded_table, y, window, threshold, V*dt)
    recorded_counts = population_counts(y, window)
    runs, simulated_rates, simulated_counts, tables = [], [], [], []
    for seed in cfg["eval_simulation_seeds"]:
        sim = simulate(model, V, seed, dt=dt, K=timing["K"], alpha=timing["alpha"], lambda_ref=cfg["lambda_ref_hz"],
                       eta_min=cfg["eta_min"], eta_max=cfg["eta_max"], clip=True, warmup_bins=warmup)
        table = burst_table(sim["y"], window, threshold, dt)
        facts = burst_facts(table, sim["y"], window, threshold, V*dt)
        runs.append(dict(seed=int(seed), spikes_over_recorded=facts["spikes"]/spikes, **facts))
        simulated_rates.append(sim["y"].mean(axis=0)/dt)
        simulated_counts.append(population_counts(sim["y"], window))
        tables.append(table)
        print(f"generation, simulation seed {seed}: {facts['spikes']} spikes (recorded {spikes}), "
              f"{facts['bursts']} bursts (recorded {recorded_bursts['bursts']})", flush=True)
    simulated_rates = np.stack(simulated_rates)
    unit_ratio = simulated_rates.mean(axis=0)/recorded_rate
    generation = dict(
        simulations=len(runs), bins=V, warmup_bins=warmup, burst_window_ms=cfg["check_count_window_ms"],
        burst_min_spikes=threshold, recorded=recorded_bursts, simulated=runs,
        rate_ratio_per_unit=dict(min=float(unit_ratio.min()), p10=float(np.percentile(unit_ratio, 10)),
                                 median=float(np.median(unit_ratio)), p90=float(np.percentile(unit_ratio, 90)),
                                 max=float(unit_ratio.max())),
        units_with_ratio_outside_0p5_to_2=int(((unit_ratio < .5) | (unit_ratio > 2.)).sum()))

    # ------------------------------------------------------------------ H1: held-out neurons
    y_train, r_train, gate_train, _ = segment(arrays, timing, cfg, train_left, train_right)
    train = Data(y_train, r_train, gate_train, logdt, args.device)
    posterior, _ = load(layout["fit_dir"](d, chosen)/"posterior.npz")
    prior, prior_info = boundary_prior(train, model, cfg, x0=posterior["x"]@S["rotation_from_fit_coordinates"].T)
    fitted_evidence = float(S["final_evidence_starts"][int(S["selected_index"])])
    prior_info["evidence_recorded_by_the_fit"] = fitted_evidence
    print(f"boundary prior: inference converged {prior_info['converged']}, training evidence "
          f"{prior_info['evidence']:.2f} (fit recorded {fitted_evidence:.2f})", flush=True)
    folds = folds_from_rates(y_train.mean(axis=0)/dt, cfg["eval_fold_count"])
    del train
    lp, lq, h1_info = predict_h1(y, r, gate, model, folds, prior, cfg, logdt, args.device)
    h1, h1_arrays = gains(y, gate, lp, lq, lp0, lq0, window, threshold)
    h1.update(valid=bool(all(f["converged"] for f in h1_info) and prior_info["converged"]), folds=h1_info,
              fold_sizes=np.bincount(folds), boundary_prior=prior_info,
              normalization_error=float(np.max(np.abs(np.logaddexp(lp, lq)))))
    print(f"H1 gain {h1['gain_bits_per_spike']:.4f} bits/spike, predicted/recorded "
          f"{h1['predicted_over_recorded']:.4f}", flush=True)

    # ------------------------------------------------------------------ H2: forecast
    lead = cfg["eval_lead_bins"]
    first = int(round(cfg["eval_warmup_sec"]/dt))
    y2, r2, gate2, _ = segment(arrays, timing, cfg, left-first, right)
    h2_runs, h2_arrays = [], None
    for seed in cfg["eval_particle_seeds"]:
        lp, lq, info = predict_h2(y2, r2, gate2, first, model, logdt, seed, cfg["eval_particles"], lead,
                                  cfg["eval_forecast_batch"], args.device)
        facts, unit_arrays = gains(y, gate, lp, lq, lp0, lq0, window, threshold)
        facts.update(info, valid=bool(info["normalization_error"] < 1e-8))
        h2_runs.append(facts)
        if h2_arrays is None:
            h2_arrays = unit_arrays
        print(f"H2 seed {seed}: gain {facts['gain_bits_per_spike']:.4f} bits/spike, predicted/recorded "
              f"{facts['predicted_over_recorded']:.4f}", flush=True)
    values = [f["gain_bits_per_spike"] for f in h2_runs]
    h2 = dict(h2_runs[0], runs=h2_runs, gain_range_across_seeds=float(max(values)-min(values)))

    evaluation = dict(selected_seed=chosen, bins=V, units=int(y.shape[1]), spikes=spikes,
                      valid_steps=[left, right], generation=generation, H1=h1, H2=h2,
                      seconds=time.monotonic()-started,
                      names="H1 and H2 are the A1 and A2 of the V4 analysis")
    out = dict(
        unit_ids=arrays["unit_ids"], folds=folds, recorded_rate_hz=recorded_rate, simulated_rate_hz=simulated_rates,
        recorded_counts=recorded_counts, simulated_counts=np.stack(simulated_counts),
        recorded_burst_duration_sec=recorded_table["duration_sec"],
        recorded_burst_interval_sec=recorded_table["interval_sec"],
        recorded_burst_participation=recorded_table["participation"],
        recorded_burst_peak=recorded_table["peak_count"],
        simulated_burst_duration_sec=np.concatenate([t["duration_sec"] for t in tables]),
        simulated_burst_interval_sec=np.concatenate([t["interval_sec"] for t in tables]),
        simulated_burst_participation=np.concatenate([t["participation"] for t in tables]),
        simulated_burst_peak=np.concatenate([t["peak_count"] for t in tables]),
        simulated_burst_run=np.concatenate([np.full(len(t["start_sec"]), k) for k, t in enumerate(tables)]))
    for name, values in (("h1", h1_arrays), ("h2", h2_arrays)):
        for key, value in values.items():
            out[f"{name}_{key}"] = value
    metadata = dict(provenance(cfg, settings_record, inputs), kind="evaluation on the validation slice",
                    sample=cfg["sample"], cohort=cfg["cohort"], window=cfg["window_label"], evaluation=evaluation)
    sha = save(target, out, metadata)
    write_json(target.with_suffix(".json"), dict(archive=str(target), sha256=sha, evaluation=evaluation))
    print("EVALUATION WRITTEN", target)


if __name__ == "__main__":
    main()
