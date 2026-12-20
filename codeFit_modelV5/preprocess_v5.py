#!/usr/bin/env python
"""Preprocessing for the idle V5 fit (fit document, Section 2).

Reads the sorter export, keeps the frozen unit list, bins the spikes, checks
that the bins reproduce the V4 archive, deletes spikes that violate the
absolute refractory time, and writes one selection archive.

The sealed end of the recording is never used: every spike at or after the end
of the selection interval is discarded directly after the file is read, before
any count is taken.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

from io_v5 import (CODE_DIR, derived, digest, load, load_settings, provenance,
                   read_json, results_layout, save, steps, write_json)


def unit_key(x):
    """Unit identifier as a string, as in the V4 conversion."""
    try:
        number = float(x)
        if np.isfinite(number) and number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return str(x)


def bin_index(times_sec, dt):
    """Bin n = floor(t / dt).  ``nextafter`` protects times that sit on a bin edge, as in V4."""
    return np.floor(np.nextafter(np.asarray(times_sec, dtype=float)/dt, np.inf)).astype(np.int64)


def refractory_filter(bins, K):
    """Greedy filter of fit document Eq. (keep).

    ``bins`` holds the sorted distinct spike bins of one unit.  A spike is kept
    if it lies at least K bins after the last kept spike.  Returns a mask.
    """
    keep = np.zeros(len(bins), dtype=bool)
    last = None
    for j, n in enumerate(bins.tolist()):
        if last is None or n-last >= K:
            keep[j] = True
            last = n
    return keep


def close_pairs(y, gaps=(1, 2, 3)):
    """Number of same-unit spike pairs exactly ``gap`` bins apart, per unit."""
    return {int(g): (y[g:] & y[:-g]).sum(axis=0).astype(np.int64) for g in gaps}


def slice_counts(y, bounds):
    return int(y[bounds[0]:bounds[1]].sum())


def population_bursts(y, bounds, window_bins, threshold):
    """Bursts in a slice: runs of consecutive windows whose population count reaches the threshold.

    Returns the number of bursts and the number of windows at or above the threshold.
    """
    part = y[bounds[0]:bounds[1]]
    usable = len(part)//window_bins*window_bins
    counts = part[:usable].reshape(-1, window_bins, part.shape[1]).sum(axis=(1, 2))
    above = counts >= threshold
    starts = int(above[0])+int((above[1:] & ~above[:-1]).sum()) if len(above) else 0
    return starts, int(above.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", required=True, help="results directory")
    parser.add_argument("--settings", default=None, help="settings JSON (default: the one beside the code)")
    args = parser.parse_args()

    settings, settings_record = load_settings(args.settings)
    der = derived(settings)
    dt, K = der["dt"], der["K"]
    layout = results_layout(args.results, settings)
    if layout["selection"].exists():
        sys.exit(f"{layout['selection']} exists; preprocessing is never repeated in place.")

    source = Path(settings["input_path"])
    spike_path = source/settings["spike_file"]
    metrics_path = source/settings["metrics_file"]
    unit_path = CODE_DIR/settings["unit_list"]
    v4_path = Path(settings["v4_selection_archive"])
    inputs = {str(p): digest(p) for p in (spike_path, metrics_path, unit_path, v4_path)}

    frozen = read_json(unit_path)
    unit_ids = [str(u) for u in frozen["unit_ids"]]
    N = len(unit_ids)
    if frozen["source_archive_sha256"] != inputs[str(v4_path)]:
        raise ValueError("The V4 archive differs from the one the unit list was frozen from.")

    left, right = steps(settings["selection_sec"], settings)
    sealed = steps(settings["sealed_sec"], settings)
    if right > sealed[0]:
        raise ValueError("The selection interval reaches into the sealed interval.")
    T = right-left

    # The only place where pickle is enabled: a trusted sorter export supplied by the PI.
    exported = np.load(spike_path, allow_pickle=True).item()
    if not isinstance(exported, dict) or not exported:
        raise ValueError("Expected a dictionary unit -> spike times in seconds.")
    by_key = {}
    for unit, times in exported.items():
        key = unit_key(unit)
        if key in by_key:
            raise ValueError(f"Ambiguous unit identifier {key}.")
        by_key[key] = times
    n_exported_units = len(by_key)
    exported_order = sorted(by_key)
    missing = [u for u in unit_ids if u not in by_key]
    if missing:
        raise ValueError(f"Units of the frozen list absent from the export: {missing}")

    end_sec = settings["selection_sec"][1]
    y_raw = np.zeros((T, N), dtype=np.uint8)
    multiple = np.zeros(N, dtype=np.int64)
    for i, unit in enumerate(unit_ids):
        times = np.asarray(by_key[unit], dtype=float)
        if times.ndim != 1 or not np.all(np.isfinite(times)):
            raise ValueError(f"Invalid spike times for unit {unit}.")
        times = np.sort(times[times < end_sec])       # the sealed end is dropped here
        if np.any(times < settings["selection_sec"][0]):
            raise ValueError(f"Spike before the start of the recording for unit {unit}.")
        bins = bin_index(times, dt)-left
        bins = bins[bins < T]
        distinct = np.unique(bins)
        multiple[i] = len(bins)-len(distinct)
        y_raw[distinct, i] = 1
    del exported, by_key

    # Stop-and-report rule 1: the bins must reproduce the V4 archive exactly.
    v4, v4_meta = load(v4_path)
    agreement = dict(same_shape=bool(v4["y"].shape == y_raw.shape),
                     same_units=bool(list(v4["unit_ids"].astype(str)) == unit_ids))
    agreement["identical_bins"] = bool(agreement["same_shape"] and np.array_equal(v4["y"], y_raw))
    agreement["differing_bins"] = int((v4["y"] != y_raw).sum()) if agreement["same_shape"] else None
    agreement["spikes_v4"] = int(v4["y"].sum())
    agreement["spikes_v5_before_filter"] = int(y_raw.sum())
    if not (agreement["same_units"] and agreement["identical_bins"]):
        write_json(layout["selection"].with_suffix(".failure.json"),
                   dict(provenance(settings, settings_record, inputs), rule=1,
                        reason="The binned spikes do not reproduce the V4 archive.", agreement=agreement))
        sys.exit("STOP AND REPORT (rule 1): the binned spikes do not reproduce the V4 archive. "+str(agreement))

    # Unit positions from the metrics table; checked against the V4 archive.
    import pandas as pd
    table = pd.read_excel(metrics_path)
    id_column = "MEA_idx" if "MEA_idx" in table else table.columns[0]
    table.index = [unit_key(v) for v in table[id_column]]
    if table.index.has_duplicates:
        raise ValueError("Duplicate unit identifiers in the metrics table.")
    xy = table.reindex(unit_ids)[["loc_x", "loc_y"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    agreement["positions_max_abs_difference_um"] = float(np.max(np.abs(xy-v4["neuron_xy_um"])))
    if not np.allclose(xy, v4["neuron_xy_um"], atol=1e-6):
        raise ValueError("Unit positions differ from the V4 archive.")

    # Absolute refractory time: delete spikes closer than K bins to the last kept spike.
    y = np.zeros_like(y_raw)
    for i in range(N):
        bins = np.flatnonzero(y_raw[:, i])
        y[bins[refractory_filter(bins, K)], i] = 1
    before = y_raw.sum(axis=0).astype(np.int64)
    after = y.sum(axis=0).astype(np.int64)
    deleted = before-after
    pairs_before = close_pairs(y_raw, range(1, K))
    pairs_after = close_pairs(y, range(1, K))
    if any(int(v.sum()) for v in pairs_after.values()):
        raise RuntimeError("The refractory filter left a spike in a blocked bin.")

    train = steps(settings["train_sec"], settings)
    valid = steps(settings["valid_sec"], settings)
    for name, bounds in (("train", train), ("valid", valid)):
        if not left <= bounds[0] < bounds[1] <= right:
            raise ValueError(f"The {name} slice lies outside the selection interval.")
    if train[1] > valid[0] and valid[1] > train[0]:
        raise ValueError("Training and validation slices overlap.")
    window_bins = int(round(settings["check_count_window_ms"]/settings["time_step_ms"]))
    slices = {}
    for name, bounds in (("train", train), ("valid", valid)):
        bursts_before, windows_before = population_bursts(y_raw, bounds, window_bins, settings["burst_min_spikes"])
        bursts_after, windows_after = population_bursts(y, bounds, window_bins, settings["burst_min_spikes"])
        slices[name] = dict(
            steps=bounds, seconds=settings[name+"_sec"],
            spikes_before_filter=slice_counts(y_raw, bounds), spikes_after_filter=slice_counts(y, bounds),
            bursts_before_filter=bursts_before, bursts_after_filter=bursts_after,
            burst_windows_before_filter=windows_before, burst_windows_after_filter=windows_after)
        slices[name]["deleted"] = slices[name]["spikes_before_filter"]-slices[name]["spikes_after_filter"]

    duration = T*dt
    fraction = deleted/np.maximum(before, 1)
    summary = dict(
        units_in_export=n_exported_units, units_kept=N, bins=T, selection_steps=[left, right],
        sealed_steps=sealed, spikes_before_filter=int(before.sum()), spikes_after_filter=int(after.sum()),
        spikes_deleted=int(deleted.sum()), fraction_deleted=float(deleted.sum()/before.sum()),
        same_unit_same_bin_spikes_merged=int(multiple.sum()),
        close_pairs_before_filter={str(g): int(v.sum()) for g, v in pairs_before.items()},
        units_losing_a_spike=int((deleted > 0).sum()),
        units_losing_more_than_1_percent=int((fraction > .01).sum()),
        units_losing_more_than_5_percent=int((fraction > .05).sum()),
        largest_fraction_deleted=float(fraction.max()),
        unit_with_largest_fraction_deleted=unit_ids[int(fraction.argmax())],
        rate_hz_before_filter=dict(min=float((before/duration).min()), median=float(np.median(before/duration)),
                                   max=float((before/duration).max())),
        rate_hz_after_filter=dict(min=float((after/duration).min()), median=float(np.median(after/duration)),
                                  max=float((after/duration).max())),
        units_below_1hz_after_filter=int((after/duration < 1.).sum()),
        slices=slices, agreement_with_v4=agreement)

    metadata = dict(provenance(settings, settings_record, inputs),
                    kind="selection", sample=settings["sample"], cohort=settings["cohort"],
                    time_step_ms=settings["time_step_ms"], tau_abs_ms=settings["tau_abs_ms"],
                    refractory_bins=K, history_ms=settings["history_ms"],
                    refractory_filter="keep a spike in bin n if n - n_last >= tau_abs/dt, "
                                      "n_last = bin of the last kept spike of the unit; whole selection interval",
                    count_policy="several spikes of one unit in one bin count as one",
                    unit_screening="frozen V4 list; screening not repeated",
                    exported_unit_order_sha256=__import__("hashlib").sha256(
                        "\n".join(exported_order).encode()).hexdigest(),
                    v4_archive_version=v4_meta.get("version"), summary=summary)
    arrays = dict(y=y, unit_ids=np.asarray(unit_ids), neuron_xy_um=xy,
                  train_steps=np.asarray(train, dtype=np.int64), valid_steps=np.asarray(valid, dtype=np.int64),
                  selection_steps=np.asarray([left, right], dtype=np.int64),
                  sealed_steps=np.asarray(sealed, dtype=np.int64),
                  spikes_before_filter=before, spikes_after_filter=after, deleted_spikes=deleted,
                  rate_hz_before_filter=before/duration, rate_hz_after_filter=after/duration,
                  close_pairs_before_filter=np.stack([pairs_before[g] for g in range(1, K)]))
    sha = save(layout["selection"], arrays, metadata)
    write_json(layout["preprocessing_receipt"],
               dict(selection=str(layout["selection"]), sha256=sha, created_utc=metadata["created_utc"],
                    tau_abs_ms=settings["tau_abs_ms"], time_step_ms=settings["time_step_ms"], summary=summary))
    print("PREPROCESSING COMPLETE", layout["selection"])
    print(__import__("json").dumps(summary, indent=1))


if __name__ == "__main__":
    main()
