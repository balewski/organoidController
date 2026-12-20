#!/usr/bin/env python
"""Numbers and tables for the report of the idle V5 fit, as LaTeX input files.

Reads the summary archive and the fit archives; computes nothing new.  Writes
<results>/report/values.tex (one macro per number), table bodies tab_*.tex and
units.csv (one row per unit).  The prose of the report inputs these files, so
no number is typed by hand.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from io_v5 import load, load_settings, read_json, results_layout


def integer(value):
    return f"{int(round(value)):,}".replace(",", "{,}")


def fixed(value, digits):
    if round(float(value), digits) == 0:
        value = 0.                                   # no "-0.00"
    text = f"{value:,.{digits}f}".replace(",", "{,}")
    return text.replace("-", "$-$") if text.startswith("-") else text


def signed(value, digits):
    return fixed(value, digits)


def sig(value, digits=3):
    if value == 0:
        return "0"
    text = f"{value:.{digits}g}"
    if "e" in text:
        mantissa, exponent = text.split("e")
        return f"${mantissa}\\times10^{{{int(exponent)}}}$"
    return text.replace("-", "$-$") if text.startswith("-") else text


def seconds(value):
    """A decay time with a sensible unit."""
    return f"{value*1000:.0f} ms" if value < .9995 else f"{value:.2f} s"


class Values:
    def __init__(self):
        self.items = []

    def add(self, name, text):
        if not name.isalpha():
            raise ValueError(f"Macro name {name} must be letters only.")
        self.items.append((name, str(text)))

    def write(self, path):
        lines = ["% Written by report_v5.py from the summary archive. Do not edit."]
        lines += [f"\\newcommand{{\\v{name}}}{{{text}}}" for name, text in self.items]
        Path(path).write_text("\n".join(lines)+"\n")


def write(path, rows):
    Path(path).write_text("\n".join(rows)+"\n")
    print("wrote", path)


def receipt_selection(layout):
    return read_json(layout["preprocessing_receipt"])["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", required=True)
    parser.add_argument("--settings", default=None)
    args = parser.parse_args()

    cfg, _ = load_settings(args.settings)
    layout = results_layout(args.results, cfg)
    out = Path(args.results)/"report"
    out.mkdir(parents=True, exist_ok=True)
    receipt = read_json(layout["summary"].with_suffix(".json"))
    S, meta = load(layout["summary"], expect_sha256=receipt["sha256"])
    summary = meta["summary"]
    selection, selection_meta = load(layout["selection"])
    prep = selection_meta["summary"]
    seeds = [int(s) for s in S["seeds"]]
    chosen = int(summary["selected_seed"])
    index = seeds.index(chosen)
    starts = summary["starts"]
    d = cfg["latent_dim"]
    dt = cfg["time_step_ms"]/1000.
    v = Values()

    # ---------------------------------------------------------------- preprocessing
    v.add("UnitsExport", integer(prep["units_in_export"]))
    v.add("Units", integer(prep["units_kept"]))
    v.add("SpikesBefore", integer(prep["spikes_before_filter"]))
    v.add("SpikesAfter", integer(prep["spikes_after_filter"]))
    v.add("SpikesDeleted", integer(prep["spikes_deleted"]))
    v.add("FractionDeleted", fixed(100*prep["fraction_deleted"], 1))
    v.add("UnitsLosing", integer(prep["units_losing_a_spike"]))
    v.add("UnitsLosingFive", integer(prep["units_losing_more_than_5_percent"]))
    v.add("LargestDeleted", fixed(100*prep["largest_fraction_deleted"], 0))
    v.add("UnitsBelowOne", integer(prep["units_below_1hz_after_filter"]))
    v.add("RateMin", fixed(prep["rate_hz_after_filter"]["min"], 2))
    v.add("RateMedian", fixed(prep["rate_hz_after_filter"]["median"], 2))
    v.add("RateMax", fixed(prep["rate_hz_after_filter"]["max"], 1))
    v.add("VfourDiffer", integer(prep["agreement_with_v4"]["differing_bins"]))
    for name, key in (("Train", "train"), ("Valid", "valid")):
        part = prep["slices"][key]
        v.add(name+"Before", integer(part["spikes_before_filter"]))
        v.add(name+"After", integer(part["spikes_after_filter"]))
        v.add(name+"Deleted", integer(part["deleted"]))
        v.add(name+"Bursts", integer(part["bursts_after_filter"]))
    v.add("TrainBins", integer(summary["train_bins"]))

    # ---------------------------------------------------------------- selection and evidence
    sel = starts[str(chosen)]
    facts = sel["invariants"]
    v.add("SelectedSeed", str(chosen))
    v.add("ConvergedCount", str(len(summary["converged_seeds"])))
    v.add("StartCount", str(len(seeds)))
    v.add("FlagCount", str(len(summary["stop_and_report"])))
    v.add("ReferenceLL", fixed(summary["reference_log_likelihood"], 1))
    v.add("SelectedEvidence", fixed(sel["final_evidence"], 1))
    v.add("GainNats", integer(summary["evidence_gain_over_reference"]))
    v.add("GainBits", fixed(summary["evidence_gain_over_reference_bits_per_spike"], 2))
    evidences = np.asarray([starts[str(s)]["final_evidence"] for s in seeds])
    v.add("EvidenceRange", fixed(evidences.max()-evidences.min(), 1))
    v.add("EvidenceRangeBits", sig((evidences.max()-evidences.min())/summary["train_spikes"]/np.log(2), 2))

    # ---------------------------------------------------------------- the recurrence
    v.add("Rho", fixed(facts["rho"], 5))
    v.add("RhoTime", seconds(-dt/np.log(facts["rho"])))
    v.add("CapTime", seconds(-dt/np.log(cfg["max_rho"])))
    v.add("NormTwo", fixed(facts["norm2"], 4))
    v.add("PowerNorm", fixed(facts["largest_power_norm"], 3))
    v.add("PowerNormAt", seconds(facts["largest_power_norm_at_bin"]*dt))
    v.add("Nonnormality", sig(facts["nonnormality"], 2))
    v.add("LargestAbove", sig(summary["selected"]["largest_entry_above_diagonal_blocks"], 2))
    norms = [starts[str(s)]["invariants"]["norm2"] for s in seeds]
    rhos = [starts[str(s)]["invariants"]["rho"] for s in seeds]
    v.add("NormTwoMin", fixed(min(norms), 4))
    v.add("NormTwoMax", fixed(max(norms), 4))
    v.add("RhoMin", fixed(min(rhos), 5))
    v.add("RhoMax", fixed(max(rhos), 5))
    powers = [starts[str(s)]["invariants"]["largest_power_norm"] for s in seeds]
    v.add("PowerNormMin", fixed(min(powers), 3))
    v.add("PowerNormMax", fixed(max(powers), 3))
    share = np.asarray(facts["shared_variance_fraction"])
    v.add("LeadingShare", fixed(100*share[0], 0))
    v.add("SameSign", fixed(100*facts["same_sign_fraction_leading_direction"], 0))

    A = S["A"]
    rows = []
    for p in range(d):
        rows.append(" & ".join(fixed(A[p, q], 5) if A[p, q] != 0 else "0" for q in range(d))+r"\\")
    write(out/"tab_A.tex", rows)

    rows = []
    for p in range(d):
        for q in range(d):
            if A[p, q] == 0 and S["A_min"][p, q] == 0 and S["A_max"][p, q] == 0:
                continue
            rows.append(f"$A'_{{{p+1}{q+1}}}$ & {fixed(A[p, q], 5)} & {fixed(S['A_min'][p, q], 5)} & "
                        f"{fixed(S['A_max'][p, q], 5)} & {fixed(S['A_sd'][p, q], 5)}\\\\")
    write(out/"tab_A_spread.tex", rows)

    # ---------------------------------------------------------------- one row per start
    rows = []
    for k, seed in enumerate(seeds):
        r = starts[str(seed)]
        start_tau = ", ".join(seconds(t) for t in sorted(r["start"]["decay_time_sec"], reverse=True))
        mark = r"$\bullet$" if seed == chosen else ""
        first = "--" if r["agreed_rule_first_met"] is None else str(r["agreed_rule_first_met"])
        reason = {"evidence_flat": "flat", "iteration_limit": "limit",
                  "state_solver_failure": "inference failed"}.get(r["stopping_reason"], r["stopping_reason"])
        rows.append(f"{seed} {mark} & {start_tau} & {first} & {r['iterations']} & {reason} & "
                    f"{fixed(r['final_evidence'], 1)} & {fixed(r['final_evidence']-evidences.max(), 1)} & "
                    f"{fixed(r['mean_gain_last_window'], 3)} & {fixed(r['fit_seconds']/60, 1)}\\\\")
    write(out/"tab_starts.tex", rows)

    rows = []
    for seed in seeds:
        r = starts[str(seed)]["invariants"]
        tau, freq = np.asarray(r["decay_time_sec"]), np.asarray(r["frequency_hz"])
        modes, q = [], 0
        while q < d:
            if freq[q] > 1e-9 and q+1 < d:
                modes.append(f"{seconds(tau[q])} at {freq[q]:.2f} Hz")
                q += 2
            else:
                modes.append(seconds(tau[q]))
                q += 1
        mark = r"$\bullet$" if seed == chosen else ""
        rows.append(f"{seed} {mark} & {'; '.join(modes)} & {fixed(r['rho'], 5)} & {fixed(r['norm2'], 4)} & "
                    f"{fixed(r['largest_power_norm'], 3)} & {seconds(r['largest_power_norm_at_bin']*dt)}\\\\")
    write(out/"tab_modes.tex", rows)

    # ---------------------------------------------------------------- per-unit quantities
    rows = []
    quantities = (("Baseline $\\beta_i$", "beta", S["beta"], 2),
                  ("Suppression $\\gamma_i$", "gamma", S["gamma"], 2),
                  ("Shared log drive sd", "drive_sd", S["drive_sd_starts"][index], 2))
    for name, key, values, digits in quantities:
        sd = S[key+"_sd"]
        rows.append(f"{name} & {fixed(values.min(), digits)} & {fixed(np.percentile(values, 10), digits)} & "
                    f"{fixed(np.median(values), digits)} & {fixed(np.percentile(values, 90), digits)} & "
                    f"{fixed(values.max(), digits)} & {fixed(np.median(sd), 3)} & {fixed(sd.max(), 3)}\\\\")
    write(out/"tab_units.tex", rows)
    v.add("GammaZero", str(sel["gamma_at_zero"]))
    v.add("BetaMedian", fixed(np.median(S["beta"]), 2))
    v.add("GammaMedian", fixed(np.median(S["gamma"]), 2))
    v.add("GammaMax", fixed(S["gamma"].max(), 1))
    v.add("DriveMedian", fixed(np.median(S["drive_sd_starts"][index]), 2))
    v.add("ReferenceBetaMedian", fixed(np.median(S["reference_beta"]), 2))
    v.add("ReferenceGammaMedian", fixed(np.median(S["reference_gamma"]), 2))

    C = S["C"]
    rows = []
    for q in range(d):
        column = C[:, q]
        rows.append(f"{q+1} & {fixed(np.linalg.norm(column), 3)} & {fixed(100*(column > 0).mean(), 0)} & "
                    f"{fixed(np.median(column), 4)} & {fixed(np.abs(column).max(), 3)} & "
                    f"{fixed(np.sqrt(S['stationary_covariance'][q, q]), 1)} & {fixed(np.median(S['C_sd'][:, q]), 4)}\\\\")
    write(out/"tab_C.tex", rows)
    spread = summary["spread_summary"]
    v.add("CMedianAbs", sig(spread["C_median_abs_selected"], 2))
    v.add("CMedianSd", sig(spread["C_median_sd"], 2))
    v.add("CMaxSd", sig(spread["C_max_sd"], 2))
    v.add("AMaxSd", sig(spread["A_max_sd"], 2))
    others = [summary["alignment"][str(s)] for s in seeds if s != chosen]
    v.add("SharedResidual", fixed(100*max((a["shared_covariance_residual"] for a in others), default=0.), 0))
    v.add("LoadingResidual", fixed(100*max((a["loading_residual"] for a in others), default=0.), 0))
    v.add("RecurrenceResidual", fixed(100*max((a["recurrence_residual"] for a in others), default=0.), 1))

    # ---------------------------------------------------------------- checks on the training slice
    checks = summary["checks"]
    recorded = checks["population_counts_recorded"]
    rows = [f"Recorded & {integer(checks['recorded_spikes'])} & 1 & {fixed(recorded['mean'], 1)} & "
            f"{fixed(recorded['median'], 0)} & {fixed(recorded['p99'], 0)} & {recorded['max']} & "
            f"{fixed(recorded['fano'], 0)} & {recorded['bursts']}\\\\", "\\midrule"]
    for k, sim in enumerate(checks["population_counts_simulated"]):
        rows.append(f"Simulated run {k+1} & {integer(checks['simulated_spikes'][k])} & "
                    f"{fixed(checks['total_spike_ratio'][k], 2)} & {fixed(sim['mean'], 1)} & "
                    f"{fixed(sim['median'], 0)} & {fixed(sim['p99'], 0)} & {sim['max']} & "
                    f"{fixed(sim['fano'], 0)} & {sim['bursts']}\\\\")
    write(out/"tab_checks.tex", rows)
    ratios = np.asarray(checks["total_spike_ratio"])
    v.add("SpikeRatioMin", fixed(ratios.min(), 2))
    v.add("SpikeRatioMax", fixed(ratios.max(), 2))
    v.add("SpikeRatioMean", fixed(ratios.mean(), 2))
    unit = checks["rate_ratio_per_unit"]
    v.add("UnitRatioMedian", fixed(unit["median"], 2))
    v.add("UnitRatioLow", fixed(unit["p10"], 2))
    v.add("UnitRatioHigh", fixed(unit["p90"], 2))
    v.add("UnitRatioMin", fixed(unit["min"], 2))
    v.add("UnitRatioMax", fixed(unit["max"], 2))
    v.add("UnitRatioOutside", str(checks["units_with_ratio_outside_0p5_to_2"]))
    v.add("ClipChanged", sig(100*checks["clip_fraction_changed_mean"], 2))
    v.add("ClipBelow", sig(100*checks["clip_fraction_below_mean"], 2))
    v.add("ClipAbove", sig(100*checks["clip_fraction_above_mean"], 2))
    v.add("RecordedBursts", str(recorded["bursts"]))
    sim_bursts = [s["bursts"] for s in checks["population_counts_simulated"]]
    v.add("SimulatedBurstsMin", str(min(sim_bursts)))
    v.add("SimulatedBurstsMax", str(max(sim_bursts)))
    v.add("RecordedFano", fixed(recorded["fano"], 0))
    sim_fano = [s["fano"] for s in checks["population_counts_simulated"]]
    v.add("SimulatedFanoMin", fixed(min(sim_fano), 0))
    v.add("SimulatedFanoMax", fixed(max(sim_fano), 0))
    v.add("RecordedCountMax", str(recorded["max"]))
    v.add("SimulatedCountMaxMin", str(min(s["max"] for s in checks["population_counts_simulated"])))
    v.add("SimulatedCountMaxMax", str(max(s["max"] for s in checks["population_counts_simulated"])))
    v.add("CheckRuns", str(checks["simulations"]))

    # ---------------------------------------------------------------- bursts and spikes outside bursts
    sims = checks["population_counts_simulated"]
    window_ms = cfg["check_count_window_ms"]
    v.add("RecordedBurstShare", fixed(100*recorded["share_of_spikes_in_burst_windows"], 0))
    v.add("SimulatedBurstShareMin", fixed(100*min(k["share_of_spikes_in_burst_windows"] for k in sims), 0))
    v.add("SimulatedBurstShareMax", fixed(100*max(k["share_of_spikes_in_burst_windows"] for k in sims), 0))
    v.add("RecordedBurstWindows", str(recorded["windows_at_threshold"]))
    v.add("SimulatedBurstWindowsMin", str(min(k["windows_at_threshold"] for k in sims)))
    v.add("SimulatedBurstWindowsMax", str(max(k["windows_at_threshold"] for k in sims)))
    v.add("RecordedBurstMs", fixed(window_ms*recorded["windows_at_threshold"]/recorded["bursts"], 0))
    lengths = [window_ms*k["windows_at_threshold"]/k["bursts"] for k in sims]
    v.add("SimulatedBurstMsMin", fixed(min(lengths), 0))
    v.add("SimulatedBurstMsMax", fixed(max(lengths), 0))
    v.add("RecordedInBurst", integer(recorded["spikes_in_burst_windows"]))
    v.add("RecordedOutBurst", integer(recorded["spikes_outside_burst_windows"]))
    v.add("SimulatedInBurstMin", integer(min(k["spikes_in_burst_windows"] for k in sims)))
    v.add("SimulatedInBurstMax", integer(max(k["spikes_in_burst_windows"] for k in sims)))
    v.add("SimulatedOutBurstMin", integer(min(k["spikes_outside_burst_windows"] for k in sims)))
    v.add("SimulatedOutBurstMax", integer(max(k["spikes_outside_burst_windows"] for k in sims)))
    v.add("InBurstRatioMin", fixed(min(k["spikes_in_burst_windows"] for k in sims)/recorded["spikes_in_burst_windows"], 2))
    v.add("InBurstRatioMax", fixed(max(k["spikes_in_burst_windows"] for k in sims)/recorded["spikes_in_burst_windows"], 2))
    v.add("OutBurstRatioMin", fixed(min(k["spikes_outside_burst_windows"] for k in sims)/recorded["spikes_outside_burst_windows"], 2))
    v.add("OutBurstRatioMax", fixed(max(k["spikes_outside_burst_windows"] for k in sims)/recorded["spikes_outside_burst_windows"], 2))
    rows = [f"Recorded & {integer(recorded['spikes_in_burst_windows'])} & {integer(recorded['spikes_outside_burst_windows'])} & "
            f"{fixed(100*recorded['share_of_spikes_in_burst_windows'], 0)} & {recorded['bursts']} & "
            f"{fixed(window_ms*recorded['windows_at_threshold']/recorded['bursts'], 0)} & {recorded['max']}\\\\", "\\midrule"]
    for k, sim in enumerate(sims):
        rows.append(f"Simulated run {k+1} & {integer(sim['spikes_in_burst_windows'])} & "
                    f"{integer(sim['spikes_outside_burst_windows'])} & "
                    f"{fixed(100*sim['share_of_spikes_in_burst_windows'], 0)} & {sim['bursts']} & "
                    f"{fixed(window_ms*sim['windows_at_threshold']/sim['bursts'], 0)} & {sim['max']}\\\\")
    write(out/"tab_bursts.tex", rows)
    unclipped = np.asarray(summary["checks_unclipped"]["total_spike_ratio"])
    v.add("UnclippedRatioMin", fixed(unclipped.min(), 2))
    v.add("UnclippedRatioMax", fixed(unclipped.max(), 2))

    # ---------------------------------------------------------------- diagnostics of the selected fit
    diagnostics_file = layout["diagnostics"].with_suffix(".json")
    if diagnostics_file.exists():
        g = read_json(diagnostics_file)["diagnostics"]
        drive = g["population_drive"]
        v.add("ExpectedRatio", fixed(g["expected_over_recorded_total"], 3))
        v.add("ExpectedUnitMin", fixed(g["expected_over_recorded_unit"]["min"], 3))
        v.add("ExpectedUnitMax", fixed(g["expected_over_recorded_unit"]["max"], 3))
        v.add("ExpectedInBurst", integer(g["expected_spikes_in_burst_windows"]))
        v.add("ExpectedOutBurst", integer(g["expected_spikes_outside_burst_windows"]))
        v.add("CountCorrelation", fixed(g["count_correlation"], 3))
        moments = np.asarray(g["latent_second_moment_over_stationary"])
        v.add("MomentMin", fixed(moments.min(), 3))
        v.add("MomentMax", fixed(moments.max(), 3))
        v.add("DriveSkew", fixed(drive["skewness"], 2))
        v.add("DriveSd", fixed(drive["sd"], 2))
        v.add("DriveAboveTwo", fixed(100*drive["fraction_above_2"], 1))
        v.add("GaussAboveTwo", fixed(100*drive["gaussian_fraction_above_2"], 1))
        v.add("DriveInBurst", fixed(drive["mean_in_burst_windows"], 2))
        v.add("DriveOutBurst", fixed(drive["mean_outside_burst_windows"], 2))
        v.add("TimeInBurst", fixed(100*drive["fraction_of_time_in_burst_windows"], 1))

    # ---------------------------------------------------------------- state when the agreed rule first held
    rows = []
    for seed in seeds:
        r = starts[str(seed)]
        early = r["at_agreed_rule"]
        if early is None:
            continue
        final = r["invariants"]
        mark = r"$\bullet$" if seed == chosen else ""
        rows.append(f"{seed} {mark} & {early['iteration']} & {fixed(early['evidence_below_final'], 1)} & "
                    f"{fixed(early['gain_at_that_iteration'], 1)} & "
                    f"{seconds(max(early['decay_time_sec']))} & {seconds(max(final['decay_time_sec']))} & "
                    f"{fixed(early['norm2'], 4)} & {fixed(final['norm2'], 4)} & "
                    f"{fixed(early['largest_power_norm'], 2)} & {fixed(final['largest_power_norm'], 2)}\\\\")
    write(out/"tab_rule.tex", rows)
    early_all = [starts[str(s)]["at_agreed_rule"] for s in seeds if starts[str(s)]["at_agreed_rule"]]
    if early_all:
        v.add("RuleBelowMin", integer(min(e["evidence_below_final"] for e in early_all)))
        v.add("RuleBelowMax", integer(max(e["evidence_below_final"] for e in early_all)))
        v.add("RuleIterMin", str(min(e["iteration"] for e in early_all)))
        v.add("RuleIterMax", str(max(e["iteration"] for e in early_all)))
    # ---------------------------------------------------------------- earlier endings of continued fits
    rows = []
    for seed in seeds:
        directory = layout["fit_dir"](d, seed)
        final_arrays, final_meta = load(directory/"fit.npz")
        for record in final_meta.get("previous_endings", []):
            _, before = load(Path(record["directory"])/"fit.npz", expect_sha256=record["fit_sha256"])
            m0, m1 = before["matrix"], final_meta["matrix"]
            mark = r"$\bullet$" if seed == chosen else ""
            rows.append(f"{seed} {mark} & {record['ended_at']} & {final_meta['fit']['iterations']} & "
                        f"{fixed(final_meta['fit']['evidence'][-1]-record['final_evidence'], 1)} & "
                        f"{seconds(max(m0['decay_time_sec']))} & {seconds(max(m1['decay_time_sec']))} & "
                        f"{fixed(m0['norm2'], 4)} & {fixed(m1['norm2'], 4)}\\\\")
    if rows:
        write(out/"tab_extension.tex", rows)
    v.add("IterMin", str(min(starts[str(s)]["iterations"] for s in seeds)))
    v.add("IterMax", str(max(starts[str(s)]["iterations"] for s in seeds)))
    v.add("FlatCount", str(sum(bool(starts[str(s)]["strict_rule_met"]) for s in seeds)))
    v.add("DecreaseCount", str(sum(starts[str(s)]["evidence_decreases"] for s in seeds)))
    v.add("FitMinutes", fixed(sum(starts[str(s)]["fit_seconds"] for s in seeds)/60, 0))

    # ---------------------------------------------------------------- evaluation on the validation slice
    evaluation_file = layout["evaluation"].with_suffix(".json")
    if evaluation_file.exists():
        E = read_json(evaluation_file)["evaluation"]
        G = E["generation"]
        rec, sims = G["recorded"], G["simulated"]

        def span(values, digits, scale=1.):
            values = [scale*x for x in values]
            return f"{fixed(min(values), digits)} to {fixed(max(values), digits)}"

        def pick(key, sub=None):
            return [s[key] if sub is None else s[key][sub] for s in sims]

        quantities = (
            ("Spikes", integer(rec["spikes"]), span(pick("spikes"), 0),
             span(pick("spikes_over_recorded"), 2)),
            ("Bursts", str(rec["bursts"]), span(pick("bursts"), 0), span([b/rec["bursts"] for b in pick("bursts")], 2)),
            ("Burst duration, mean (ms)", fixed(rec["duration_ms"]["mean"], 0), span(pick("duration_ms", "mean"), 0),
             span([x/rec["duration_ms"]["mean"] for x in pick("duration_ms", "mean")], 2)),
            ("Interval between bursts, median (s)", fixed(rec["interval_sec"]["median"], 2),
             span(pick("interval_sec", "median"), 2),
             span([x/rec["interval_sec"]["median"] for x in pick("interval_sec", "median")], 2)),
            ("Units active in a burst, mean (\\%)", fixed(100*rec["participation"]["mean"], 0),
             span(pick("participation", "mean"), 0, 100.),
             span([x/rec["participation"]["mean"] for x in pick("participation", "mean")], 2)),
            ("Largest count in a burst, mean", fixed(rec["peak_count"]["mean"], 0), span(pick("peak_count", "mean"), 0),
             span([x/rec["peak_count"]["mean"] for x in pick("peak_count", "mean")], 2)),
            ("Largest count in the slice", str(rec["largest_count"]), span(pick("largest_count"), 0),
             span([x/rec["largest_count"] for x in pick("largest_count")], 2)),
            ("Spikes in burst windows (\\%)", fixed(100*rec["share_of_spikes_in_burst_windows"], 0),
             span(pick("share_of_spikes_in_burst_windows"), 0, 100.),
             span([x/rec["share_of_spikes_in_burst_windows"] for x in pick("share_of_spikes_in_burst_windows")], 2)),
            ("Time in burst windows (\\%)", fixed(100*rec["time_in_burst_windows"], 1),
             span(pick("time_in_burst_windows"), 1, 100.),
             span([x/rec["time_in_burst_windows"] for x in pick("time_in_burst_windows")], 2)))
        write(out/"tab_generation.tex", [f"{a} & {b} & {c} & {e}\\\\" for a, b, c, e in quantities])
        unit = G["rate_ratio_per_unit"]
        v.add("EvalSpikes", integer(E["spikes"]))
        v.add("EvalBins", integer(E["bins"]))
        v.add("EvalRuns", str(G["simulations"]))
        v.add("EvalSpikeRatio", span(pick("spikes_over_recorded"), 2))
        v.add("EvalUnitRatioMedian", fixed(unit["median"], 2))
        v.add("EvalUnitRatioMin", fixed(unit["min"], 2))
        v.add("EvalUnitRatioMax", fixed(unit["max"], 2))
        v.add("EvalUnitRatioOutside", str(G["units_with_ratio_outside_0p5_to_2"]))
        v.add("EvalBurstMsRecorded", fixed(rec["duration_ms"]["mean"], 0))
        v.add("EvalBurstMs", span(pick("duration_ms", "mean"), 0))
        v.add("EvalBurstMsRatio", span([x/rec["duration_ms"]["mean"] for x in pick("duration_ms", "mean")], 2))
        v.add("EvalBurstShareRecorded", fixed(100*rec["share_of_spikes_in_burst_windows"], 0))
        v.add("EvalBurstShare", span(pick("share_of_spikes_in_burst_windows"), 0, 100.))
        v.add("EvalBurstsRecorded", str(rec["bursts"]))
        v.add("EvalBursts", span(pick("bursts"), 0))

        h1, h2 = E["H1"], E["H2"]
        other = h2["runs"][1] if len(h2["runs"]) > 1 else None

        def score_row(name, r):
            return (f"{name} & {fixed(r['gain_bits_per_spike'], 3)} & {fixed(r['gain_from_bins_with_a_spike'], 3)} & "
                    f"{fixed(r['gain_from_bins_without_a_spike'], 3)} & "
                    f"{fixed(r['gain_in_burst_windows_bits_per_spike'], 3)} & "
                    f"{fixed(r['gain_outside_burst_windows_bits_per_spike'], 3)} & "
                    f"{fixed(r['predicted_over_recorded'], 3)} & "
                    f"{fixed(r['predicted_over_recorded_in_burst_windows'], 3)} & "
                    f"{fixed(r['predicted_over_recorded_outside_burst_windows'], 3)} & "
                    f"{r['units_with_positive_gain']}\\\\")
        rows = [score_row("H1, held-out neurons", h1)]
        rows += [score_row(f"H2, forecast, seed {r['seed']}", r) for r in h2["runs"]]
        write(out/"tab_scores.tex", rows)
        v.add("HoneGain", fixed(h1["gain_bits_per_spike"], 2))
        v.add("HoneRatio", fixed(h1["predicted_over_recorded"], 3))
        v.add("HoneValid", "yes" if h1["valid"] else "no")
        v.add("HonePositive", str(h1["units_with_positive_gain"]))
        v.add("HoneCorrelation", fixed(h1["count_correlation"], 3))
        v.add("HoneFolds", ", ".join(str(n) for n in h1["fold_sizes"]))
        v.add("HoneBoundaryEvidence", fixed(h1["boundary_prior"]["evidence"], 1))
        v.add("HoneBoundaryRecorded", fixed(h1["boundary_prior"]["evidence_recorded_by_the_fit"], 1))
        v.add("HtwoGain", fixed(h2["gain_bits_per_spike"], 2))
        v.add("HtwoRatio", fixed(h2["predicted_over_recorded"], 3))
        v.add("HtwoPositive", str(h2["units_with_positive_gain"]))
        v.add("HtwoCorrelation", fixed(h2["count_correlation"], 3))
        v.add("HtwoSeedRange", fixed(h2["gain_range_across_seeds"], 3))
        v.add("HtwoValid", "yes" if all(r["valid"] for r in h2["runs"]) else "no")
        v.add("HtwoCloudEss", fixed(h2["cloud_ess"]["median"], 0))
        v.add("HtwoCloudEssLow", fixed(h2["cloud_ess"]["p01"], 0))
        v.add("HtwoPathEss", fixed(h2["path_ess"]["median"], 0))
        v.add("HtwoPathEssLow", fixed(h2["path_ess"]["p01"], 0))
        v.add("HtwoParticles", str(h2["particles"]))
        v.add("HtwoLead", str(h2["lead_bins"]))
        v.add("ReferenceRatio", fixed(h1["reference_predicted_over_recorded"], 3))
        v.add("UnitCount", str(h1["units"]))

    # ---------------------------------------------------------------- which code made the fits?
    from io_v5 import digest
    snapshot = Path(args.results)/"calibration"/"code_as_fitted_codeV5"
    core = ("model_v5.py", "observations_v5.py", "banded_v5.py", "convergence_v5.py")
    differs = set()
    commits = set()
    matches = set()
    for seed in seeds:
        _, fit_meta = load(layout["fit_dir"](d, seed)/"fit.npz")
        commits.add(str(fit_meta["git"]["commit"])[:7])
        matches.add(fit_meta["git"]["code_matches_commit"])
        for name in core:
            if fit_meta["code_sha256"].get(name) != digest(snapshot/name):
                differs.add(name)
    v.add("FitCodeIsSnapshot", "yes" if not differs else "no ("+", ".join(sorted(differs)).replace("_", "\\_")+")")
    v.add("GitCommit", ", ".join(sorted(commits)))
    v.add("CodeCommitted", "yes" if matches == {True} else "no")
    v.add("SelectionHash", receipt_selection(layout)[:12])
    v.add("SummaryHash", receipt["sha256"][:12])

    # ---------------------------------------------------------------- node-hours
    ledger = Path(args.results)/"slurm"/"node_hours.txt"
    if ledger.exists():
        groups = {}
        total = 0.
        for line in ledger.read_text().splitlines():
            parts = line.split()
            if line.startswith("TOTAL"):
                total = float(parts[1])
            elif len(parts) >= 3 and parts[-1] == "node-h":
                name = parts[1].replace("v5_", "")
                kind = ("fits" if name.startswith(("fits", "extend")) else
                        "evaluation" if name.startswith("eval") else
                        "tests" if name.startswith(("selftest", "trace", "pipeline", "queue", "profile", "plan")) else
                        "other")
                groups[kind] = groups.get(kind, 0.)+float(parts[-2])
        v.add("NodeHours", fixed(total, 2))
        v.add("NodeHoursFits", fixed(groups.get("fits", 0.), 2))
        v.add("NodeHoursEvaluation", fixed(groups.get("evaluation", 0.), 2))
        v.add("NodeHoursTests", fixed(groups.get("tests", 0.), 2))
        v.add("NodeHoursOther", fixed(groups.get("other", 0.), 2))
        v.add("Budget", fixed(cfg["budget_node_hours"], 0))

    v.write(out/"values.tex")
    print("wrote", out/"values.tex")

    # ---------------------------------------------------------------- one row per unit
    with open(out/"units.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["unit_id", "x_um", "y_um", "rate_hz_train", "beta", "beta_sd_starts", "gamma",
                         "gamma_sd_starts", "drive_sd", "drive_sd_sd_starts"]
                        +[f"C_mode{q+1}" for q in range(d)]+[f"C_mode{q+1}_sd_starts" for q in range(d)]
                        +["simulated_over_recorded_rate"])
        for i, unit in enumerate(S["unit_ids"]):
            writer.writerow([str(unit), f"{S['neuron_xy_um'][i, 0]:.1f}", f"{S['neuron_xy_um'][i, 1]:.1f}",
                             f"{S['recorded_rate_hz'][i]:.4f}", f"{S['beta'][i]:.6f}", f"{S['beta_sd'][i]:.6f}",
                             f"{S['gamma'][i]:.6f}", f"{S['gamma_sd'][i]:.6f}",
                             f"{S['drive_sd_starts'][index, i]:.6f}", f"{S['drive_sd_sd'][i]:.6f}"]
                            +[f"{C[i, q]:.6f}" for q in range(d)]+[f"{S['C_sd'][i, q]:.6f}" for q in range(d)]
                            +[f"{S['rate_ratio'][i]:.4f}"])
    print("wrote", out/"units.csv")


if __name__ == "__main__":
    main()
