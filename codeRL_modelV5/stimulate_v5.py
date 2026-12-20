"""Stimulate phase on the synthetic organoid (Robbins et al. 2026, STAR Methods).

1. Record: a spontaneous run gives the rate of every unit; the candidates are
   the units with the highest rate (the paper's score without the amplitude term).
2. Stimulate: every unit in turn is a stimulation channel.  Each gets
   ``stim_repetitions`` single pulses at ``stim_rate_hz``.  The same run is made
   for every input scale chi and alignment zeta of the scan, with identical
   spontaneous fluctuations, and once without stimulation (chi = 0).

For every repetition the spike count of every unit is stored for three
windows relative to the pulse: the 10 ms before it, the first 10 ms after it
and 10 to 200 ms after it.  select_v5.py turns these into the connectivity
measures of the paper.

    python stimulate_v5.py --results RES
"""
import argparse
from pathlib import Path
import time

import numpy as np

from io_v5 import load, load_settings, provenance, save, write_json
from organoid_v5 import Organoid, baseline_map, input_directions, perpendicular, unit_rows


def spontaneous(fit, cfg):
    """Spikes of an unstimulated run after a 2 s warm-up; shape (bins, N)."""
    rng = np.random.default_rng(cfg["spontaneous_seed"])
    organoid = Organoid(fit, np.zeros((0, 2, fit["A"].shape[0])), cfg, rng)
    warm, bins = 2000, int(round(cfg["spontaneous_sec"]*1000/cfg["time_step_ms"]))
    y = np.zeros((bins, organoid.N), dtype=bool)
    for n in range(warm+bins):
        s = organoid.step()
        if n >= warm:
            y[n-warm] = s
    return y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--settings", default=None)
    args = parser.parse_args()
    cfg, record = load_settings(args.settings)
    out = Path(args.results)/"stimulate"/"scan.npz"
    if out.exists():
        raise SystemExit(f"{out} exists; move it aside first")
    arrays, _ = load(cfg["fit_archive"], cfg["fit_archive_sha256"])
    fit = {k: arrays[k] for k in ("A", "C", "beta", "gamma")}
    N, D = fit["C"].shape
    ms = cfg["time_step_ms"]

    t0 = time.time()
    y = spontaneous(fit, cfg)
    rate = y.mean(axis=0)*1000/ms
    order = np.argsort(-rate, kind="stable")
    candidates = np.sort(order[:cfg["candidates"]])
    counts50 = y[:len(y)//50*50].reshape(-1, 50, N).sum(axis=(1, 2))
    print(f"spontaneous {cfg['spontaneous_sec']:.0f} s in {time.time()-t0:.0f} s: rate median {np.median(rate):.2f} Hz, "
          f"candidates above {rate[order[cfg['candidates']-1]]:.2f} Hz", flush=True)

    # Scan configurations: index 0 is the run without stimulation.
    configs = [(0., 0.)]+[(chi, zeta) for zeta in cfg["zeta_scan"] for chi in cfg["chi_scan"] if chi > 0]
    chi = np.array([c[0] for c in configs]); zeta = np.array([c[1] for c in configs])
    Kc = len(configs)
    perp = perpendicular(np.repeat(unit_rows(fit["C"])[:, None, :], 2, axis=1), np.random.default_rng(cfg["direction_seed"]))
    omega = (cfg["omega_fast"], cfg["omega_slow"])
    B0 = np.stack([baseline_map(input_directions(fit["C"], z, perp), c, omega) for c, z in configs])   # (Kc, N, 2, D)
    B0 = B0[:, :, None, :, :]                                                                           # one channel per copy

    rng = np.random.default_rng(cfg["stim_seed"])
    organoid = Organoid(fit, B0, cfg, rng, shape=(Kc, N), shared=(1, N))
    period = int(round(1000/cfg["stim_rate_hz"]/ms))
    reps = cfg["stim_repetitions"]
    warm = int(round(cfg["stim_warmup_sec"]*1000/ms))
    first = int(round(cfg["first_order_ms"]/ms))
    last = int(round(cfg["multi_order_ms"][1]/ms))
    if last+first >= period:
        raise ValueError("response window does not fit between two pulses")
    pulse_bins = warm+period*np.arange(reps)
    total = warm+period*reps
    pre = np.zeros((reps, Kc, N, N), dtype=np.uint8)       # [repetition, configuration, stimulated unit, recorded unit]
    early = np.zeros_like(pre)
    late = np.zeros_like(pre)
    lags = np.arange(-50, 250)
    psth = np.zeros((Kc, N, len(lags)), dtype=np.int32)    # population count per bin around the pulse
    own = np.zeros((Kc, N, len(lags)), dtype=np.int32)     # spikes of the stimulated unit itself
    diag = np.arange(N)
    one = np.ones((1, 1, 1))
    t0 = time.time()
    for n in range(total):
        r = (n-warm)//period                               # repetition whose pulse was the latest
        lag = n-warm-r*period if n >= warm else None
        spike = organoid.step(one if (lag == 0) else None)
        if n >= warm:
            if 1 <= lag <= first:
                early[r] += spike
            elif first < lag <= last:
                late[r] += spike
            if lag < 250:
                psth[:, :, lag+50] += spike.sum(axis=-1)
                own[:, :, lag+50] += spike[:, diag, diag]
        nxt = r+1 if n >= warm else 0                       # window before the next pulse
        if nxt < reps:
            ahead = pulse_bins[nxt]-n
            if 1 <= ahead <= first:
                pre[nxt] += spike
            if 1 <= ahead <= 50:
                psth[:, :, 50-ahead] += spike.sum(axis=-1)
                own[:, :, 50-ahead] += spike[:, diag, diag]
        if n % 5000 == 0:
            print(f"bin {n}/{total}  {time.time()-t0:.0f} s", flush=True)
    print(f"stimulation scan: {Kc} configurations x {N} channels x {reps} pulses in {time.time()-t0:.0f} s", flush=True)

    summary = dict(units=N, latent_modes=D, configurations=Kc, repetitions=reps, period_bins=period,
                   spontaneous_rate_hz=dict(median=float(np.median(rate)), min=float(rate.min()), max=float(rate.max())),
                   candidate_rate_min_hz=float(rate[candidates].min()),
                   spontaneous_windows_50ms_with_60_spikes=float((counts50 >= 60).mean()),
                   row_norm_C=dict(median=float(np.median(np.linalg.norm(fit["C"], axis=1)))))
    meta = dict(provenance(cfg, record, {cfg["fit_archive"]: cfg["fit_archive_sha256"]}),
                kind="stimulate phase scan", summary=summary,
                axes="pre/early/late: [repetition, configuration, stimulated unit, recorded unit]")
    sha = save(out, dict(chi=chi, zeta=zeta, spontaneous_rate_hz=rate, candidates=candidates, unit_ids=arrays["unit_ids"],
                         neuron_xy_um=arrays["neuron_xy_um"], perpendicular=perp, pre=pre, early=early, late=late,
                         lags=lags, population_psth=psth, own_psth=own, spontaneous_counts_50ms=counts50), meta)
    write_json(out.with_suffix(".json"), dict(archive=str(out), sha256=sha, summary=summary))
    print("WROTE", out)


if __name__ == "__main__":
    main()
