#!/usr/bin/env python
"""Fit the idle V5 model to the training slice (fit document, Sections 3 to 5).

One call fits one start: ``--latent-dim 0`` is the reference without latent
modes, ``--latent-dim D --seed S`` is one latent fit.  A latent fit writes a
checkpoint after every iteration and a later call continues from the last one.
A fit ends when the evidence is flat, at the iteration limit, or when the
trajectory inference fails.  ``--minutes`` and ``--pause-after`` only interrupt it.
``--extend`` continues an ended fit when the settings allow more iterations;
its earlier final files are kept in ended_at_NNN/.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time

import numpy as np

from io_v5 import derived, digest, load, load_settings, provenance, read_json, results_layout, save, write_json
from model_v5 import Data, fit, reference_fit, spectral_radius, start_model, stationary
from observations_v5 import histories

# Settings that may change between calls of one fit without changing its result.
OPERATIONAL = ("slurm_account_cpu", "slurm_account_gpu", "budget_node_hours", "checkpoint_trajectory_every",
               "state_chunk_bins", "observation_chunk_bins", "check_simulation_seeds", "check_warmup_sec",
               "check_count_window_ms", "burst_min_spikes", "cap_margin",
               "eval_warmup_sec", "eval_fold_count", "eval_lead_bins", "eval_particles", "eval_particle_seeds",
               "eval_quadrature_nodes", "eval_forecast_batch", "eval_simulation_seeds")


# Settings that decide only where a fit stops.  A continued fit may use other values.
STOPPING = ("em_max_iterations", "em_strict_absolute_tolerance")
FINAL_FILES = ("fit.npz", "posterior.npz", "fit_summary.json", "completed.json", "failure.json")


def previous_endings(out):
    """Earlier endings of this fit that --extend set aside, oldest first."""
    records = []
    for directory in sorted(Path(out).glob("ended_at_[0-9]*")):
        _, meta = load(directory/"fit.npz")
        info = meta["fit"]
        records.append(dict(directory=str(directory), ended_at=int(info["iterations"]),
                            stopping_reason=info["stopping_reason"], final_evidence=float(info["evidence"][-1]),
                            fit_sha256=digest(directory/"fit.npz"),
                            em_max_iterations=meta["settings"]["em_max_iterations"],
                            em_strict_absolute_tolerance=meta["settings"]["em_strict_absolute_tolerance"]))
    return records


def retire_final(out, cfg):
    """Set the final files of an ended fit aside so that it can continue under the current stopping settings.

    Nothing is deleted: the files move into ended_at_NNN/ inside the fit directory.
    """
    _, meta = load(out/"fit.npz")
    info = meta["fit"]
    if info["stopping_reason"] not in ("iteration_limit", "evidence_flat"):
        sys.exit(f"A fit that ended with {info['stopping_reason']} cannot be extended.")
    if cfg["em_max_iterations"] <= info["iterations"]:
        sys.exit("The iteration limit in the settings does not exceed the iterations already done.")
    keep = out/f"ended_at_{info['iterations']:03d}"
    keep.mkdir()
    for name in FINAL_FILES:
        if (out/name).exists():
            (out/name).rename(keep/name)
    print(f"Earlier ending after {info['iterations']} iterations ({info['stopping_reason']}) kept in {keep.name}/.")


def open_selection(layout, cfg):
    """The selection archive, its metadata and the timing constants it carries."""
    receipt = read_json(layout["preprocessing_receipt"])
    arrays, meta = load(layout["selection"], expect_sha256=receipt["sha256"])
    for key in ("time_step_ms", "tau_abs_ms", "history_ms"):
        if meta[key] != cfg[key]:
            raise ValueError(f"{key} is {meta[key]} in the selection archive and {cfg[key]} in the settings.")
    # The refractory time comes from the archive, never from a later step.
    K = int(meta["refractory_bins"])
    timing = derived(dict(cfg, tau_abs_ms=meta["tau_abs_ms"], time_step_ms=meta["time_step_ms"],
                          history_ms=meta["history_ms"]))
    if timing["K"] != K:
        raise ValueError("Refractory bins in the archive disagree with its refractory time.")
    return arrays, meta, timing, receipt["sha256"]


def segment(arrays, timing, cfg, left, right):
    """Spikes, history R and eligibility E of bins left:right.

    The history is built from ``history_prehistory_sec`` of spikes before
    ``left``.  No bin at or after ``right`` is read.
    """
    begin = max(0, left-int(round(cfg["history_prehistory_sec"]/timing["dt"])))
    y = arrays["y"][begin:right]
    r, gate = histories(y, timing["K"], timing["alpha"])
    offset = left-begin
    return y[offset:], r[offset:], gate[offset:], offset


def training_data(layout, cfg, device):
    """Spikes, history and eligibility of the training slice.  Nothing after its end is used."""
    arrays, meta, timing, sha = open_selection(layout, cfg)
    left, right = [int(v) for v in arrays["train_steps"]]
    y, r, gate, offset = segment(arrays, timing, cfg, left, right)
    data = Data(y, r, gate, timing["log_dt_lambda"], device)
    record = dict(selection=str(layout["selection"]), selection_sha256=sha,
                  tau_abs_ms=meta["tau_abs_ms"], time_step_ms=meta["time_step_ms"], history_ms=meta["history_ms"],
                  refractory_bins=timing["K"], train_steps=[left, right], prehistory_bins=offset,
                  bins=data.T, units=data.N, spikes=int(data.spike_count.sum()),
                  eligible_unit_bins=int(data.exposure.sum()), unit_ids=arrays["unit_ids"])
    return data, record


def matrix_facts(A, dt):
    """Coordinate-free facts about A used in logs and summaries."""
    if not len(A):
        return {}
    values = np.linalg.eigvals(A)
    values = values[np.argsort(-np.abs(values), kind="stable")]
    with np.errstate(divide="ignore"):
        decay = -dt/np.log(np.abs(values))
    return dict(eigenvalue_real=values.real, eigenvalue_imag=values.imag, eigenvalue_abs=np.abs(values),
                decay_time_sec=decay, frequency_hz=np.abs(np.angle(values))/(2*np.pi*dt),
                rho=spectral_radius(A), norm2=float(np.linalg.norm(A, 2)))


class Lock:
    """One process per fit directory."""

    def __init__(self, directory, takeover):
        self.path = Path(directory)/"running.lock"
        self.takeover = takeover

    def __enter__(self):
        if self.path.exists() and self.takeover:
            self.path.unlink()
        try:
            with self.path.open("x") as f:
                json.dump(dict(host=socket.gethostname(), pid=os.getpid(),
                               slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                               started_utc=datetime.now(timezone.utc).isoformat()), f)
        except FileExistsError:
            sys.exit(f"{self.path} exists: another process owns this fit ({self.path.read_text()}). "
                     "Use --takeover only if that process is gone.")
        return self

    def __exit__(self, *exc):
        if self.path.exists():
            self.path.unlink()


def terminate(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def latest(directory, stem):
    files = sorted(Path(directory).glob(stem+"_[0-9]*.npz"))
    return files[-1] if files else None


# Method switches of the first code version.  Their only supported values are now built in,
# so a checkpoint written with exactly these values is compatible.
RETIRED = dict(inference="variational", parameter_expansion=True, recentre=True, fit_tag="")


def comparable(settings):
    for key, value in RETIRED.items():
        if settings.get(key, value) != value:
            raise ValueError(f"The checkpoint was written with {key} = {settings[key]!r}, which this code does not support.")
    return {k: v for k, v in settings.items() if k not in OPERATIONAL and k not in STOPPING and k not in RETIRED}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", required=True)
    parser.add_argument("--settings", default=None)
    parser.add_argument("--latent-dim", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--minutes", type=float, default=None, help="interrupt after this many minutes")
    parser.add_argument("--pause-after", type=int, default=None, help="interrupt once this many iterations exist")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--takeover", action="store_true", help="remove a stale lock")
    parser.add_argument("--extend", action="store_true",
                        help="continue an ended latent fit under the stopping settings of the settings file")
    args = parser.parse_args()

    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    signal.signal(signal.SIGTERM, terminate)
    started = time.monotonic()
    deadline = None if args.minutes is None else started+60*args.minutes

    cfg, settings_record = load_settings(args.settings)
    layout = results_layout(args.results, cfg)
    d, seed = args.latent_dim, args.seed
    out = layout["fit_dir"](d, seed)
    out.mkdir(parents=True, exist_ok=True)
    if (out/"fit.npz").exists() and not (args.extend and d > 0):
        print(f"{out/'fit.npz'} exists; nothing to do.")
        return
    dt = cfg["time_step_ms"]/1000.

    with Lock(out, args.takeover):
        if (out/"fit.npz").exists():
            retire_final(out, cfg)
        data, data_record = training_data(layout, cfg, args.device)
        inputs = {data_record["selection"]: data_record["selection_sha256"]}
        base = provenance(cfg, settings_record, inputs)
        device_name = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu"
        common = dict(kind="fit", sample=cfg["sample"], cohort=cfg["cohort"], window=cfg["window_label"],
                      latent_dim=d, seed=seed, device=args.device, device_name=device_name,
                      torch=torch.__version__, data=data_record)

        def stamp():
            return dict(base, created_utc=datetime.now(timezone.utc).isoformat(), **common)

        receipt_name = f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{os.getpid()}.json"

        if d == 0:
            model, info = reference_fit(data, cfg, deadline)
            sha = save(out/"fit.npz", dict(model, log_likelihood_per_unit=info.pop("log_likelihood_per_unit"),
                                           unit_ids=data_record["unit_ids"]),
                       dict(stamp(), fit=info, start_kind="empirical rate, gamma 0.5"))
            summary = dict(latent_dim=0, seed=seed, converged=info["converged"], fit=info,
                           seconds=time.monotonic()-started, fit_sha256=sha)
            write_json(out/"fit_summary.json", summary)
            write_json(out/("completed.json" if info["converged"] else "failure.json"),
                       dict(fit=str(out/"fit.npz"), sha256=sha, converged=info["converged"],
                            reason=None if info["converged"] else "reference fit did not reach its optimum",
                            created_utc=datetime.now(timezone.utc).isoformat()))
            print("REFERENCE", json.dumps({k: v for k, v in summary["fit"].items()}, default=float))
            return

        # The latent fit starts beta and gamma from the completed reference fit.
        reference_dir = layout["fit_dir"](0, cfg["reference_seed"])
        if not (reference_dir/"completed.json").exists():
            sys.exit(f"No completed reference fit in {reference_dir}.")
        reference_sha = read_json(reference_dir/"completed.json")["sha256"]
        reference, reference_meta = load(reference_dir/"fit.npz", expect_sha256=reference_sha)
        if reference_meta["data"]["selection_sha256"] != data_record["selection_sha256"]:
            raise ValueError("The reference fit used a different selection archive.")
        endings = previous_endings(out)
        common["previous_endings"] = endings
        common["reference_fit"] = str(reference_dir/"fit.npz")
        common["reference_fit_sha256"] = reference_sha

        checkpoint_file = latest(out, "checkpoint")
        guess = None
        if checkpoint_file is None:
            model, start_record = start_model(data.y_np, reference, d, seed, cfg)
            history = None
            save(out/"start.npz", dict(A=model["A"], C=model["C"], beta=model["beta"], gamma=model["gamma"],
                                       rotation=start_record["rotation"],
                                       decay_factor=start_record["decay_factor"]),
                 dict(stamp(), start=start_record))
            resumed_from = None
        else:
            arrays, meta = load(checkpoint_file)
            if comparable(meta["settings"]) != comparable(cfg):
                raise ValueError(f"{checkpoint_file} was written with different settings.")
            if meta["data"]["selection_sha256"] != data_record["selection_sha256"]:
                raise ValueError(f"{checkpoint_file} used a different selection archive.")
            model = {k: arrays[k] for k in ("A", "C", "beta", "gamma")}
            history = {k: meta[k] for k in ("evidence", "states", "dynamics", "seconds",
                                            "agreed_rule_first_met")}
            start_record = meta["start"]
            trajectory = latest(out, "trajectory")
            if endings and endings[-1]["ended_at"] == meta["iteration"]+1:
                # The trajectory inferred for exactly this model when the fit last ended.
                trajectory = Path(endings[-1]["directory"])/"posterior.npz"
            if trajectory is not None:
                guess = load(trajectory)[0]["x"].astype(float)
            resumed_from = dict(checkpoint=str(checkpoint_file), sha256=digest(checkpoint_file),
                                iteration=meta["iteration"],
                                trajectory=None if trajectory is None else str(trajectory))
            print(f"Continuing from {checkpoint_file.name} with {len(history['evidence'])} iterations done.")
        common["start"] = start_record
        common["start_kind"] = "fresh start" if resumed_from is None else "continued from checkpoint"

        every = cfg["checkpoint_trajectory_every"]

        def checkpoint(iteration, current, state, x):
            save(out/f"checkpoint_{iteration:03d}.npz", current, dict(stamp(), iteration=iteration, **state))
            if iteration % every == 0:
                save(out/f"trajectory_{iteration:03d}.npz", dict(x=x.astype(np.float32)),
                     dict(iteration=iteration, note="most probable trajectory before the update of this iteration"))

        status = "interrupted"
        info = None
        try:
            model, post, info, guess = fit(data, model, cfg, history=history, guess=guess,
                                           pause_after=args.pause_after, deadline=deadline, checkpoint=checkpoint)
            status = info["stopping_reason"]
        finally:
            write_json(out/receipt_name,
                       dict(status=status, command=sys.argv, host=socket.gethostname(),
                            slurm_job_id=os.environ.get("SLURM_JOB_ID"), device=device_name,
                            resumed_from=resumed_from, seconds=time.monotonic()-started,
                            iterations=None if info is None else info["iterations"],
                            finished_utc=datetime.now(timezone.utc).isoformat()))

        facts = matrix_facts(model["A"], dt)
        if status in ("paused", "time_limit"):
            print(f"INTERRUPTED ({status}) after {info['iterations']} iterations; rerun to continue.")
            return

        # The fit has ended: converged, at the iteration limit, or with a failed trajectory search.
        on_cap = bool(facts["rho"] > cfg["max_rho"]-cfg["cap_margin"])
        sigma = stationary(model["A"])
        arrays = dict(model, evidence=np.asarray(info["evidence"]), seconds=np.asarray(info["seconds"]),
                      stationary_covariance=sigma, unit_ids=data_record["unit_ids"])
        sha = save(out/"fit.npz", arrays, dict(stamp(), fit=info, matrix=facts, converged=info["converged"]))
        save(out/"posterior.npz",
             dict(x=post["x"], variance=np.diagonal(post["P"], axis1=1, axis2=2).copy()),
             dict(stamp(), fit_sha256=sha, evidence=info["evidence"][-1], log_joint=post["log_joint"],
                  note="most probable latent trajectory of the training slice and its marginal variances, "
                       "in the coordinates of fit.npz"))
        summary = dict(latent_dim=d, seed=seed, converged=info["converged"], stopping_reason=status,
                       iterations=info["iterations"], final_evidence=info["evidence"][-1],
                       agreed_rule_first_met=info["agreed_rule_first_met"],
                       strict_rule_met=info["strict_rule_met"], inference=info["inference"],
                       convergence_assessment=info["convergence_assessment"], matrix=facts,
                       eigenvalue_on_cap=on_cap, transient_amplification=bool(facts["norm2"] > 1.),
                       max_rho=cfg["max_rho"], fit_seconds=float(np.sum(info["seconds"])), fit_sha256=sha,
                       gamma_at_zero=int((model["gamma"] <= cfg["gamma_min"]+1e-10).sum()))
        write_json(out/"fit_summary.json", summary)
        write_json(out/("completed.json" if info["converged"] else "failure.json"),
                   dict(fit=str(out/"fit.npz"), sha256=sha, converged=info["converged"],
                        reason=None if info["converged"] else status, iterations=info["iterations"],
                        created_utc=datetime.now(timezone.utc).isoformat()))
        print("FIT ENDED", json.dumps(dict(status=status, iterations=info["iterations"],
                                           evidence=info["evidence"][-1], rho=facts["rho"], norm2=facts["norm2"],
                                           on_cap=on_cap), default=float))


if __name__ == "__main__":
    main()
