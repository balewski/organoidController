#!/usr/bin/env python
"""Select among the starts, express the result in V5 coordinates, measure the
spread across starts and compare free-running generation with the training
slice (fit document, Sections 6 and 7.2).

Nothing here refits.  Conditions under which the PI asked to stop and report
are evaluated and written into the summary; they do not change any number.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import schur

from io_v5 import derived, digest, load, load_settings, provenance, read_json, results_layout, save, write_json
from model_v5 import stationary
from simulate_v5 import burst_starts, population_counts, simulate


# ---------------------------------------------------------------------------
# Coordinates of V5 (fit document Eq. canon)

def ordered_schur(A):
    """Orthogonal O with A' = O A O^T upper triangular up to 2 x 2 blocks, |eigenvalue| decreasing."""
    d = len(A)
    Z = np.eye(d)
    T = np.array(A, dtype=float)
    start = 0
    while start < d:
        block = T[start:, start:]
        target = np.max(np.abs(np.linalg.eigvals(block)))
        Tb, Zb, selected = schur(block, output="real",
                                 sort=lambda re, im: np.hypot(re, im) >= target*(1-1e-9))
        if selected < 1:
            raise RuntimeError("Schur ordering selected no eigenvalue.")
        full = np.eye(d)
        full[start:, start:] = Zb
        T = full.T@T@full
        Z = Z@full
        start += selected
    return T, Z.T


def diagonal_blocks(T, tol=1e-12):
    """Start index and size of each diagonal block of a real Schur form."""
    blocks = []
    q = 0
    d = len(T)
    while q < d:
        size = 2 if q+1 < d and abs(T[q+1, q]) > tol*max(1., np.abs(T).max()) else 1
        blocks.append((q, size))
        q += size
    return blocks


def canonical(A, C):
    """A and C in V5 coordinates: ordered Schur form, each column of C with nonnegative sum."""
    T, O = ordered_schur(A)
    sign = np.where((C@O.T).sum(axis=0) < 0, -1., 1.)
    O = sign[:, None]*O
    Ap = O@A@O.T
    for q, size in diagonal_blocks(T):
        Ap[q+size:, q:q+size] = 0.                      # exact zeros below the diagonal blocks
    return Ap, C@O.T, O


def procrustes(C, target):
    """Orthogonal U that minimizes ||C U^T - target||_F."""
    left, _, right = np.linalg.svd(C.T@target)
    return (left@right).T


# ---------------------------------------------------------------------------
# Quantities that do not depend on coordinates

def largest_power_norm(A, rho):
    """Largest ||A^k||_2 over k >= 1 and the k where it occurs."""
    limit = int(min(2_000_000, np.ceil(30./max(1.-rho, 1e-9))))
    power = np.eye(len(A))
    best, where = 0., 0
    for k in range(1, limit+1):
        power = power@A
        norm = np.linalg.norm(power, 2)
        if norm > best:
            best, where = float(norm), k
    return best, where, limit


def invariants(A, C, dt):
    values = np.linalg.eigvals(A)
    order = np.argsort(-np.abs(values), kind="stable")
    values = values[order]
    rho = float(np.abs(values).max())
    sigma = stationary(A)
    peak, where, searched = largest_power_norm(A, rho)
    commutator = A@A.T-A.T@A
    drive = np.sqrt(np.einsum("ni,ij,nj->n", C, sigma, C))
    shared = C@sigma@C.T
    spectrum = np.linalg.eigvalsh(shared)[::-1]
    return dict(eigenvalue_real=values.real, eigenvalue_imag=values.imag, eigenvalue_abs=np.abs(values),
                decay_time_sec=-dt/np.log(np.abs(values)),
                frequency_hz=np.abs(np.angle(values))/(2*np.pi*dt),
                rho=rho, norm2=float(np.linalg.norm(A, 2)),
                largest_power_norm=peak, largest_power_norm_at_bin=where, power_norm_bins_searched=searched,
                nonnormality=float(np.linalg.norm(commutator)/np.linalg.norm(A)**2),
                stationary_sd=np.sqrt(np.diag(sigma)), drive_sd=drive,
                shared_variance_fraction=spectrum[:len(A)]/spectrum[:len(A)].sum(),
                same_sign_fraction_leading_direction=float(same_sign(shared)))


def same_sign(shared):
    """Fraction of units whose loading on the leading direction of C Sigma C^T has the majority sign."""
    _, vectors = np.linalg.eigh(shared)
    leading = vectors[:, -1]
    return max((leading > 0).mean(), (leading < 0).mean())


def spread(stack, selected_index):
    """Selected value, minimum, maximum and sample standard deviation over the starts."""
    stack = np.asarray(stack, dtype=float)
    return dict(selected=stack[selected_index], min=stack.min(axis=0), max=stack.max(axis=0),
                sd=stack.std(axis=0, ddof=1) if len(stack) > 1 else np.zeros_like(stack[0]))


def brief(values):
    values = np.asarray(values, dtype=float)
    return dict(min=float(values.min()), p10=float(np.percentile(values, 10)), median=float(np.median(values)),
                p90=float(np.percentile(values, 90)), max=float(values.max()), mean=float(values.mean()))


def count_facts(counts, threshold):
    burst = counts >= threshold
    return dict(spikes_in_burst_windows=int(counts[burst].sum()), spikes_outside_burst_windows=int(counts[~burst].sum()),
                share_of_spikes_in_burst_windows=float(counts[burst].sum()/max(counts.sum(), 1)),
                mean_count_outside_burst_windows=float(counts[~burst].mean()) if (~burst).any() else None,
                mean_count_in_burst_windows=float(counts[burst].mean()) if burst.any() else None,
                mean=float(counts.mean()), median=float(np.median(counts)),
                p90=float(np.percentile(counts, 90)), p99=float(np.percentile(counts, 99)),
                max=int(counts.max()), fano=float(counts.var()/counts.mean()) if counts.mean() > 0 else None,
                windows=int(len(counts)), windows_at_threshold=int((counts >= threshold).sum()),
                bursts=int(len(burst_starts(counts, threshold))), total_spikes=int(counts.sum()))


# ---------------------------------------------------------------------------

def read_fit(directory):
    """A finished fit: arrays, metadata, its summary and whether it converged."""
    directory = Path(directory)
    receipt = directory/"completed.json" if (directory/"completed.json").exists() else directory/"failure.json"
    if not receipt.exists():
        sys.exit(f"{directory} holds no finished fit (neither completed.json nor failure.json).")
    record = read_json(receipt)
    arrays, meta = load(directory/"fit.npz", expect_sha256=record["sha256"])
    return arrays, meta, read_json(directory/"fit_summary.json"), record


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", required=True)
    parser.add_argument("--settings", default=None)
    args = parser.parse_args()

    cfg, settings_record = load_settings(args.settings)
    timing = derived(cfg)
    dt = timing["dt"]
    layout = results_layout(args.results, cfg)
    d = cfg["latent_dim"]
    seeds = [int(s) for s in cfg["seeds"]]
    if layout["summary"].exists():
        sys.exit(f"{layout['summary']} exists; a summary is never overwritten.")

    receipt = read_json(layout["preprocessing_receipt"])
    selection, selection_meta = load(layout["selection"], expect_sha256=receipt["sha256"])
    inputs = {str(layout["selection"]): receipt["sha256"]}
    left, right = [int(v) for v in selection["train_steps"]]
    recorded = selection["y"][left:right]
    K = int(selection_meta["refractory_bins"])
    alpha = float(np.exp(-dt/(selection_meta["history_ms"]/1000.)))

    reference, reference_meta, reference_summary, reference_record = read_fit(layout["fit_dir"](0, cfg["reference_seed"]))
    inputs[str(layout["fit_dir"](0, cfg["reference_seed"])/"fit.npz")] = reference_record["sha256"]

    fits = {}
    for seed in seeds:
        directory = layout["fit_dir"](d, seed)
        arrays, meta, summary, record = read_fit(directory)
        if meta["data"]["selection_sha256"] != receipt["sha256"]:
            raise ValueError(f"The fit of seed {seed} used a different selection archive.")
        inputs[str(directory/"fit.npz")] = record["sha256"]
        fits[seed] = dict(arrays=arrays, meta=meta, summary=summary, directory=str(directory))

    # Conditions under which to stop and report (fit document, Section 5.5).  Evaluated, never acted on.
    flags = []
    per_start = {}
    for seed in seeds:
        f = fits[seed]
        info = f["meta"]["fit"]
        facts = invariants(f["arrays"]["A"], f["arrays"]["C"], dt)
        evidence = np.asarray(info["evidence"])
        gains = np.diff(evidence)
        on_cap = bool(facts["rho"] > cfg["max_rho"]-cfg["cap_margin"])
        amplifies = bool(facts["norm2"] > 1.)
        at_rule = None
        first = info["agreed_rule_first_met"]
        if first is not None and first >= 2:
            # Evidence number `first` belongs to the parameters written after update first-1.
            early, _ = load(Path(f["directory"])/f"checkpoint_{first-1:03d}.npz")
            early_facts = invariants(early["A"], early["C"], dt)
            at_rule = dict(iteration=first, evidence=float(evidence[first-1]),
                           evidence_below_final=float(evidence[-1]-evidence[first-1]),
                           gain_at_that_iteration=float(evidence[first-1]-evidence[first-2]),
                           decay_time_sec=early_facts["decay_time_sec"], frequency_hz=early_facts["frequency_hz"],
                           rho=early_facts["rho"], norm2=early_facts["norm2"],
                           largest_power_norm=early_facts["largest_power_norm"],
                           beta_median=float(np.median(early["beta"])), gamma_median=float(np.median(early["gamma"])),
                           drive_sd_median=float(np.median(early_facts["drive_sd"])),
                           beta_max_abs_change_to_final=float(np.abs(early["beta"]-f["arrays"]["beta"]).max()),
                           gamma_max_abs_change_to_final=float(np.abs(early["gamma"]-f["arrays"]["gamma"]).max()))
        per_start[seed] = dict(
            at_agreed_rule=at_rule,
            converged=bool(info["converged"]), stopping_reason=info["stopping_reason"],
            iterations=int(info["iterations"]), agreed_rule_first_met=info["agreed_rule_first_met"],
            strict_rule_met=bool(info["strict_rule_met"]), final_evidence=float(evidence[-1]),
            evidence_when_agreed_rule_first_met=(None if info["agreed_rule_first_met"] is None
                                                 else float(evidence[info["agreed_rule_first_met"]-1])),
            mean_gain_last_window=float(gains[-cfg["em_window"]:].mean()) if len(gains) else None,
            evidence_decreases=int((gains < -1e-7*np.abs(evidence[:-1])).sum()),
            largest_evidence_decrease=float(-gains.min()) if len(gains) and gains.min() < 0 else 0.,
            eigenvalue_on_cap=on_cap, transient_amplification=amplifies,
            fit_seconds=float(np.sum(info["seconds"])), invariants=facts,
            gamma_at_zero=int((f["arrays"]["gamma"] <= cfg["gamma_min"]+1e-10).sum()),
            start=f["meta"]["start"])
        if not info["converged"]:
            flags.append(dict(rule=2, seed=seed, text=f"The fit of seed {seed} ended unconverged "
                                                      f"({info['stopping_reason']} after {info['iterations']} iterations)."))
        if info["converged"] and not info["strict_rule_met"]:
            flags.append(dict(rule="2 (stricter rule)", seed=seed,
                              text=f"The fit of seed {seed} met the agreed stopping rule at iteration "
                                   f"{info['agreed_rule_first_met']} but its evidence was still rising at the "
                                   f"limit of {info['iterations']} iterations "
                                   f"({float(np.mean(gains[-cfg['em_window']:])):.3f} per iteration)."))
        if info["converged"] and on_cap:
            flags.append(dict(rule=3, seed=seed, text=f"The slowest eigenvalue of seed {seed} sits on the cap: "
                                                      f"rho = {facts['rho']:.7f}, cap {cfg['max_rho']}."))
        if info["converged"] and not amplifies:
            flags.append(dict(rule=4, seed=seed, text=f"The fit of seed {seed} lacks transient amplification: "
                                                      f"norm2 = {facts['norm2']:.6f}."))

    converged = [s for s in seeds if per_start[s]["converged"]]
    candidates = converged if converged else seeds
    chosen = max(candidates, key=lambda s: per_start[s]["final_evidence"])
    index = seeds.index(chosen)
    selection_rule = ("highest final training evidence among the converged starts" if converged else
                      "no start converged; highest final training evidence among all starts")

    # V5 coordinates of the selected fit; every other start rotated onto it.
    A_sel, C_sel, O_sel = canonical(fits[chosen]["arrays"]["A"], fits[chosen]["arrays"]["C"])
    aligned_A, aligned_C, rotations, own_A = [], [], [], []
    alignment = {}
    for seed in seeds:
        A, C = fits[seed]["arrays"]["A"], fits[seed]["arrays"]["C"]
        if seed == chosen:
            U = O_sel
        else:
            U = procrustes(C, C_sel)
        aligned_A.append(U@A@U.T)
        aligned_C.append(C@U.T)
        rotations.append(U)
        own_A.append(canonical(A, C)[0])
        sigma = stationary(A)
        shared = C@sigma@C.T
        alignment[seed] = dict(
            loading_residual=float(np.linalg.norm(aligned_C[-1]-C_sel)/np.linalg.norm(C_sel)),
            recurrence_residual=float(np.linalg.norm(aligned_A[-1]-A_sel)/np.linalg.norm(A_sel)),
            shared_covariance_residual=None, shared=shared)
    shared_sel = alignment[chosen]["shared"]
    for seed in seeds:
        shared = alignment[seed].pop("shared")
        alignment[seed]["shared_covariance_residual"] = float(np.linalg.norm(shared-shared_sel)/np.linalg.norm(shared_sel))

    beta_all = np.stack([fits[s]["arrays"]["beta"] for s in seeds])
    gamma_all = np.stack([fits[s]["arrays"]["gamma"] for s in seeds])
    drive_all = np.stack([per_start[s]["invariants"]["drive_sd"] for s in seeds])
    sigma_sel = stationary(A_sel)
    blocks = diagonal_blocks(A_sel)
    above = np.zeros((d, d), dtype=bool)
    for q, size in blocks:
        above[q:q+size, q+size:] = True

    spreads = dict(A=spread(aligned_A, index), C=spread(aligned_C, index), beta=spread(beta_all, index),
                   gamma=spread(gamma_all, index), drive_sd=spread(drive_all, index),
                   decay_time_sec=spread([per_start[s]["invariants"]["decay_time_sec"] for s in seeds], index),
                   eigenvalue_abs=spread([per_start[s]["invariants"]["eigenvalue_abs"] for s in seeds], index),
                   frequency_hz=spread([per_start[s]["invariants"]["frequency_hz"] for s in seeds], index),
                   norm2=spread([per_start[s]["invariants"]["norm2"] for s in seeds], index),
                   rho=spread([per_start[s]["invariants"]["rho"] for s in seeds], index),
                   largest_power_norm=spread([per_start[s]["invariants"]["largest_power_norm"] for s in seeds], index),
                   final_evidence=spread([per_start[s]["final_evidence"] for s in seeds], index))

    # Checks on the training slice: idle V5 with clipping and the absolute refractory time.
    model = dict(A=A_sel, C=C_sel, beta=fits[chosen]["arrays"]["beta"], gamma=fits[chosen]["arrays"]["gamma"])
    T = right-left
    window = int(round(cfg["check_count_window_ms"]/cfg["time_step_ms"]))
    warmup = int(round(cfg["check_warmup_sec"]/dt))
    threshold = cfg["burst_min_spikes"]
    recorded_rate = recorded.mean(axis=0)/dt
    recorded_counts = population_counts(recorded, window)

    def training_checks(parameters, name, clip=True):
        """Simulate the idle V5 model and compare with the recorded training spikes."""
        rates, counts, clips, totals = [], [], [], []
        example = None
        for seed in cfg["check_simulation_seeds"]:
            sim = simulate(parameters, T, seed, dt=dt, K=K, alpha=alpha, lambda_ref=cfg["lambda_ref_hz"],
                           eta_min=cfg["eta_min"], eta_max=cfg["eta_max"], clip=clip, warmup_bins=warmup)
            rates.append(sim["y"].mean(axis=0)/dt)
            counts.append(population_counts(sim["y"], window))
            clips.append(dict(sim["clip"], seed=int(seed)))
            totals.append(int(sim["y"].sum()))
            if example is None:
                example = sim
            print(f"{name}, simulation seed {seed}: {totals[-1]} spikes (recorded {int(recorded.sum())})", flush=True)
        rates, counts = np.stack(rates), np.stack(counts)
        unit_ratio = rates.mean(axis=0)/recorded_rate
        record = dict(
            simulations=len(totals), bins=T, warmup_bins=warmup,
            recorded_spikes=int(recorded.sum()), simulated_spikes=totals,
            total_spike_ratio=[t/int(recorded.sum()) for t in totals],
            rate_ratio_per_unit=brief(unit_ratio),
            units_with_ratio_outside_0p5_to_2=int(((unit_ratio < .5) | (unit_ratio > 2.)).sum()),
            population_counts_recorded=count_facts(recorded_counts, threshold),
            population_counts_simulated=[count_facts(c, threshold) for c in counts],
            clip=clips,
            clip_fraction_changed_mean=float(np.mean([c["fraction_changed"] for c in clips])),
            clip_fraction_below_mean=float(np.mean([c["fraction_below"] for c in clips])),
            clip_fraction_above_mean=float(np.mean([c["fraction_above"] for c in clips])))
        return record, rates, counts, unit_ratio, example

    checks, simulated_rates, simulated_counts, ratio, first_simulation = training_checks(model, f"seed {chosen}")
    edges = np.arange(0, max(int(recorded_counts.max()), int(simulated_counts.max()))+2)
    # The same runs without clipping, to see what the limits change (fit document, Section 7.2).
    checks_unclipped, _, unclipped_counts, _, _ = training_checks(model, f"seed {chosen}, no clipping", clip=False)

    facts = per_start[chosen]["invariants"]
    reference_ll = float(reference_meta["fit"]["log_likelihood"])
    spikes = int(recorded.sum())
    summary = dict(
        stop_and_report=flags, any_stop_and_report=bool(flags),
        selected_seed=chosen, selection_rule=selection_rule, converged_seeds=converged,
        latent_dim=d, units=int(recorded.shape[1]), train_bins=T, train_spikes=spikes,
        max_rho=cfg["max_rho"], inference="variational Gaussian",
        reference_log_likelihood=reference_ll,
        evidence_gain_over_reference=per_start[chosen]["final_evidence"]-reference_ll,
        evidence_gain_over_reference_bits_per_spike=(per_start[chosen]["final_evidence"]-reference_ll)/spikes/np.log(2),
        selected=dict(A=A_sel, diagonal_blocks=blocks, entries_above_diagonal_blocks=A_sel[above],
                      largest_entry_above_diagonal_blocks=float(np.abs(A_sel[above]).max()) if above.any() else 0.,
                      beta=brief(model["beta"]), gamma=brief(model["gamma"]), drive_sd=brief(facts["drive_sd"]),
                      loading_column_norm=np.linalg.norm(C_sel, axis=0),
                      loading_column_positive_fraction=(C_sel > 0).mean(axis=0)),
        starts=per_start, alignment=alignment, checks=checks, checks_unclipped=checks_unclipped,
        spread_summary=dict(
            A_max_sd=float(spreads["A"]["sd"].max()), A_max_range=float((spreads["A"]["max"]-spreads["A"]["min"]).max()),
            C_median_sd=float(np.median(spreads["C"]["sd"])), C_max_sd=float(spreads["C"]["sd"].max()),
            C_median_abs_selected=float(np.median(np.abs(C_sel))),
            beta_median_sd=float(np.median(spreads["beta"]["sd"])), beta_max_sd=float(spreads["beta"]["sd"].max()),
            gamma_median_sd=float(np.median(spreads["gamma"]["sd"])), gamma_max_sd=float(spreads["gamma"]["sd"].max()),
            drive_sd_median_sd=float(np.median(spreads["drive_sd"]["sd"])),
            note="sample standard deviation (n-1) over the starts; all starts use the same spikes"))

    arrays = dict(
        A=A_sel, C=C_sel, beta=model["beta"], gamma=model["gamma"], stationary_covariance=sigma_sel,
        rotation_from_fit_coordinates=O_sel, unit_ids=selection["unit_ids"], neuron_xy_um=selection["neuron_xy_um"],
        seeds=np.asarray(seeds), selected_index=np.asarray(index),
        A_starts_aligned=np.stack(aligned_A), C_starts_aligned=np.stack(aligned_C),
        A_starts_own_coordinates=np.stack(own_A), rotations_to_selected=np.stack(rotations),
        beta_starts=beta_all, gamma_starts=gamma_all, drive_sd_starts=drive_all,
        eigenvalue_real_starts=np.stack([per_start[s]["invariants"]["eigenvalue_real"] for s in seeds]),
        eigenvalue_imag_starts=np.stack([per_start[s]["invariants"]["eigenvalue_imag"] for s in seeds]),
        final_evidence_starts=np.asarray([per_start[s]["final_evidence"] for s in seeds]),
        reference_beta=reference["beta"], reference_gamma=reference["gamma"],
        recorded_rate_hz=recorded_rate, simulated_rate_hz=simulated_rates, rate_ratio=ratio,
        count_edges=edges, recorded_count_histogram=np.histogram(recorded_counts, bins=edges)[0],
        simulated_count_histogram=np.stack([np.histogram(c, bins=edges)[0] for c in simulated_counts]),
        recorded_counts=recorded_counts, simulated_counts=simulated_counts,
        simulated_counts_unclipped=unclipped_counts,
        example_simulated_spikes=first_simulation["y"], example_simulated_latent=first_simulation["x"].astype(np.float32))
    for seed in seeds:
        arrays[f"rho_trace_s{seed}"] = np.asarray([r["radius"] for r in fits[seed]["meta"]["fit"]["dynamics"]])
        arrays[f"evidence_s{seed}"] = np.asarray(fits[seed]["meta"]["fit"]["evidence"])
    for name, value in spreads.items():
        for key in ("min", "max", "sd"):
            arrays[f"{name}_{key}"] = np.asarray(value[key])

    metadata = dict(provenance(cfg, settings_record, inputs), kind="initial values for V5",
                    sample=cfg["sample"], cohort=cfg["cohort"], window=cfg["window_label"],
                    coordinates="V5: A upper triangular up to 2x2 blocks, eigenvalue magnitudes decreasing; "
                                "identity noise covariance; each column of C has a nonnegative sum",
                    time_step_ms=selection_meta["time_step_ms"], tau_abs_ms=selection_meta["tau_abs_ms"],
                    history_ms=selection_meta["history_ms"], lambda_ref_hz=cfg["lambda_ref_hz"],
                    summary=summary)
    sha = save(layout["summary"], arrays, metadata)
    write_json(layout["summary"].with_suffix(".json"), dict(archive=str(layout["summary"]), sha256=sha, summary=summary))
    print("SUMMARY WRITTEN", layout["summary"])
    print("selected seed", chosen, "| stop-and-report conditions:", len(flags))
    for flag in flags:
        print("  rule", flag["rule"], "-", flag["text"])


if __name__ == "__main__":
    main()
