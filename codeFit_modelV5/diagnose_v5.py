#!/usr/bin/env python
"""Diagnostics of the selected fit that separate two questions (fit document, Section 7.1).

  1. Given the inferred latent trajectory, does the model reproduce the recorded
     spike counts?  (Expected count of each unit under the Gaussian approximation.)
  2. Does the inferred latent trajectory look like a draw from the model, that
     is, stationary and Gaussian with covariance Sigma?

Reads the summary to find the selected start; refits nothing.  Writes
<results>/summary/<cohort>_<window>_d<D>.diagnostics.npz.
"""
import argparse
import sys

import numpy as np
import torch

from fit_v5 import training_data
from io_v5 import load, load_settings, provenance, read_json, results_layout, save, write_json
from model_v5 import smooth, stationary
from simulate_v5 import population_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", required=True)
    parser.add_argument("--settings", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    cfg, settings_record = load_settings(args.settings)
    layout = results_layout(args.results, cfg)
    d = cfg["latent_dim"]
    target = layout["diagnostics"]
    if target.exists():
        sys.exit(f"{target} exists; never overwritten.")
    receipt = read_json(layout["summary"].with_suffix(".json"))
    chosen = int(receipt["summary"]["selected_seed"])
    directory = layout["fit_dir"](d, chosen)
    fit_sha = read_json(directory/"completed.json")["sha256"]
    fitted, _ = load(directory/"fit.npz", expect_sha256=fit_sha)
    model = {k: fitted[k] for k in ("A", "C", "beta", "gamma")}
    start, _ = load(directory/"posterior.npz")
    data, data_record = training_data(layout, cfg, args.device)

    post = smooth(data, model, x0=start["x"], max_newton=5*cfg["state_max_steps"],
                  tol=cfg["state_tolerance"], tol_v=cfg["state_variance_tolerance"],
                  order=cfg["quadrature_nodes"], chunk=cfg["state_chunk_bins"])
    print(f"inference converged: {post['converged']}, lower bound {post['evidence']:.2f} "
          f"(fit recorded {float(fitted['evidence'][-1]):.2f})", flush=True)

    # 1. Expected spike count of every unit in every bin under the Gaussian approximation.
    ten = data.ten
    C, beta, gamma, x = map(ten, (model["C"], model["beta"], model["gamma"], post["x"]))
    nodes, weights = np.polynomial.hermite.hermgauss(cfg["quadrature_nodes"])
    weights = weights/np.sqrt(np.pi)
    T, N = data.T, data.N
    window = int(round(cfg["check_count_window_ms"]/cfg["time_step_ms"]))
    expected_unit = torch.zeros(N, dtype=torch.float64, device=data.device)
    expected_bin = torch.zeros(T, dtype=torch.float64, device=data.device)
    chunk = cfg["state_chunk_bins"]
    for left in range(0, T, chunk):
        right = min(T, left+chunk)
        mean = beta+x[left:right]@C.T-data.r[left:right]*gamma
        width = torch.sqrt(2*post["v"][left:right].clamp_min(0.))
        probability = torch.zeros_like(mean)
        for node, weight in zip(nodes.tolist(), weights.tolist()):
            probability += weight*(-torch.expm1(-data.dt_lambda*torch.exp(mean+width*node)))
        probability = torch.where(data.gate[left:right], probability, torch.zeros_like(probability))
        expected_unit += probability.sum(axis=0)
        expected_bin[left:right] = probability.sum(axis=1)
    expected_unit = expected_unit.cpu().numpy()
    expected_bin = expected_bin.cpu().numpy()
    recorded_unit = data.spike_count.astype(float)
    recorded_counts = population_counts(data.y_np, window)
    usable = len(recorded_counts)*window
    expected_counts = expected_bin[:usable].reshape(-1, window).sum(axis=1)
    burst = recorded_counts >= cfg["burst_min_spikes"]
    unit_ratio = expected_unit/recorded_unit

    # 2. Is the inferred trajectory a plausible draw from x ~ N(0, Sigma)?
    sigma = stationary(model["A"])
    second = (post["x"].T@post["x"]+post["P"].sum(axis=0))/T
    root = np.linalg.cholesky(sigma)
    whitened = np.linalg.solve(root, np.linalg.solve(root, second).T).T
    variance_ratio = np.sort(np.linalg.eigvalsh((whitened+whitened.T)/2))[::-1]
    mean_drive = model["C"].mean(axis=0)                      # population-average projection
    scale = float(np.sqrt(mean_drive@sigma@mean_drive))
    z = post["x"]@mean_drive/scale                            # standardized population log drive
    centred = z-z.mean()
    edges = np.linspace(-6, 10, 161)
    in_burst = np.repeat(burst, window)
    z_usable = z[:usable]
    facts = dict(
        inference_converged=bool(post["converged"]), lower_bound=float(post["evidence"]),
        recorded_spikes=int(recorded_unit.sum()), expected_spikes=float(expected_unit.sum()),
        expected_over_recorded_total=float(expected_unit.sum()/recorded_unit.sum()),
        expected_over_recorded_unit=dict(min=float(unit_ratio.min()), median=float(np.median(unit_ratio)),
                                         max=float(unit_ratio.max())),
        burst_windows=int(burst.sum()), windows=int(len(burst)),
        recorded_spikes_in_burst_windows=int(recorded_counts[burst].sum()),
        expected_spikes_in_burst_windows=float(expected_counts[burst].sum()),
        recorded_spikes_outside_burst_windows=int(recorded_counts[~burst].sum()),
        expected_spikes_outside_burst_windows=float(expected_counts[~burst].sum()),
        count_correlation=float(np.corrcoef(recorded_counts, expected_counts)[0, 1]),
        latent_second_moment_over_stationary=variance_ratio,
        population_drive=dict(
            definition="z_n = cbar x_n / sqrt(cbar Sigma cbar^T), cbar = mean row of C; model: z ~ N(0, 1)",
            mean=float(z.mean()), sd=float(z.std()), skewness=float((centred**3).mean()/z.std()**3),
            excess_kurtosis=float((centred**4).mean()/z.std()**4-3),
            median=float(np.median(z)), fraction_above_2=float((z > 2).mean()), fraction_above_3=float((z > 3).mean()),
            gaussian_fraction_above_2=0.02275, gaussian_fraction_above_3=0.00135,
            mean_in_burst_windows=float(z_usable[in_burst].mean()),
            mean_outside_burst_windows=float(z_usable[~in_burst].mean()),
            sd_outside_burst_windows=float(z_usable[~in_burst].std()),
            fraction_of_time_in_burst_windows=float(in_burst.mean()),
            note="posterior mean only; the posterior variance of z is not added"))
    arrays = dict(expected_unit=expected_unit, recorded_unit=recorded_unit, expected_counts=expected_counts,
                  recorded_counts=recorded_counts, z_edges=edges, z_histogram=np.histogram(z, bins=edges)[0],
                  z_histogram_burst=np.histogram(z_usable[in_burst], bins=edges)[0],
                  latent_second_moment=second, stationary_covariance=sigma)
    sha = save(target, arrays, dict(provenance(cfg, settings_record, {str(directory/"fit.npz"): fit_sha,
                                                                     data_record["selection"]: data_record["selection_sha256"]}),
                                    kind="diagnostics of the selected fit", selected_seed=chosen, diagnostics=facts))
    write_json(target.with_suffix(".json"), dict(archive=str(target), sha256=sha, selected_seed=chosen, diagnostics=facts))
    print("DIAGNOSTICS WRITTEN", target)
    for key in ("expected_over_recorded_total", "expected_over_recorded_unit", "recorded_spikes_in_burst_windows",
                "expected_spikes_in_burst_windows", "recorded_spikes_outside_burst_windows",
                "expected_spikes_outside_burst_windows", "count_correlation", "latent_second_moment_over_stationary",
                "population_drive"):
        print(" ", key, facts[key])


if __name__ == "__main__":
    main()
