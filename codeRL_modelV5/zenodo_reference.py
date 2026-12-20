"""Reference numbers from the data of Robbins et al. 2026 (Zenodo 10.5281/zenodo.17684862).

Reads aggregated_experiment_data.pkl with an unpickler that accepts only
plain containers and numpy arrays, and writes summary statistics of the
stimulus-evoked connectivity, of the spontaneous rates and of the cartpole
runs.  Used only as a guide for the input scale of the synthetic organoid.

    python zenodo_reference.py --results RES
"""
import argparse
import io
import json
import pickle
from pathlib import Path

import numpy as np

ALLOWED = {
    ("builtins", n) for n in ("dict", "list", "set", "tuple", "int", "float", "str", "bool", "complex",
                              "frozenset", "slice", "range", "bytes", "bytearray", "object")
} | {("collections", "OrderedDict"), ("collections", "defaultdict"),
     ("numpy", "ndarray"), ("numpy", "dtype"),
     ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
     ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
     ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer")}


class Plain(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused to load {module}.{name}")


def quantiles(values, q=(0, 10, 25, 50, 75, 90, 99, 100)):
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    return dict(n=int(len(v)), mean=float(v.mean()), **{f"p{p}": float(np.percentile(v, p)) for p in q})


def shape_of(x, depth=0):
    """Short description of a nested value."""
    if isinstance(x, np.ndarray):
        return f"array{x.shape} {x.dtype}"
    if isinstance(x, dict):
        if depth >= 2:
            return f"dict[{len(x)}]"
        return {str(k): shape_of(v, depth+1) for k, v in list(x.items())[:25]}
    if isinstance(x, (list, tuple)):
        return f"{type(x).__name__}[{len(x)}]" + (f" of {type(x[0]).__name__}" if len(x) else "")
    return f"{type(x).__name__}: {str(x)[:60]}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--settings", default=str(Path(__file__).with_name("settings_stim_P006640_w0_r1.json")))
    args = parser.parse_args()
    cfg = json.loads(Path(args.settings).read_text())
    source = Path(cfg["zenodo_dir"])/"aggregated_experiment_data.pkl"
    with source.open("rb") as f:
        data = Plain(io.BufferedReader(f)).load()
    out = dict(source=str(source), experiments=len(data))
    first = next(iter(data.values()))
    out["structure_first_experiment"] = shape_of(first)
    if first["cartpole"]["n_runs"]:
        out["structure_first_run"] = shape_of(first["cartpole"]["runs"][0])

    c1_all, cm_all, burst, rates, own, c1_sm, c1_ss, c1_max_per_stim, frac_high = [], [], [], [], [], [], [], [], []
    per_exp = []
    for key, exp in data.items():
        row = dict(exp=key, paradigm=exp["metadata"].get("paradigm"), organoid=exp["metadata"].get("organoid"),
                   n_sensory=len(exp["metadata"].get("sensory_electrodes") or []),
                   n_motor=len(exp["metadata"].get("motor_electrodes") or []),
                   n_training=len(exp["metadata"].get("training_electrodes") or []),
                   n_runs=exp["cartpole"]["n_runs"])
        base = exp.get("baseline") or {}
        if base.get("spikes_available"):
            rates.append(np.asarray(base["firing_rates_hz"], dtype=float))
            row.update(n_units=int(base["n_units"]), sensory_inds=list(map(int, base.get("sensory_inds") or [])),
                       motor_inds=list(map(int, base.get("motor_inds") or [])),
                       training_inds=list(map(int, base.get("training_inds") or [])))
        cau = exp.get("causal") or {}
        if cau.get("causal_available"):
            c1 = np.asarray(cau["first_order_connectivity"], dtype=float)
            cm = np.asarray(cau["multi_order_connectivity"], dtype=float)
            row.update(c1_shape=list(c1.shape), wind_ms=cau.get("wind_ms"), N=cau.get("N"),
                       react_inds=list(map(int, np.ravel(cau.get("react_inds") if cau.get("react_inds") is not None else []))),
                       burst_percent=np.round(np.asarray(cau["burst_percent"], dtype=float), 3).tolist())
            c1_all.append(c1.ravel()); cm_all.append(cm.ravel()); burst.append(np.ravel(cau["burst_percent"]))
            c1_max_per_stim.append(np.sort(c1, axis=1)[:, -2:].ravel())          # two largest per stimulated unit
            frac_high.append((c1 > 0.5).mean(axis=1))
            if c1.shape[0] == c1.shape[1]:
                own.append(np.diag(c1))
                s, m = row.get("sensory_inds"), row.get("motor_inds")
                if s and m and max(s+m) < c1.shape[0]:
                    block = c1[np.ix_(s, m)]
                    row["c1_sensory_to_motor"] = np.round(block, 3).tolist()
                    row["cm_sensory_to_motor"] = np.round(cm[np.ix_(s, m)], 3).tolist()
                    row["c1_sensory_to_sensory"] = np.round(c1[np.ix_(s, s)], 3).tolist()
                    c1_sm.append(block.ravel()); c1_ss.append(c1[np.ix_(s, s)][~np.eye(len(s), dtype=bool)])
        per_exp.append(row)
    cat = lambda parts: np.concatenate(parts) if parts else np.empty(0)
    out["first_order_all_pairs"] = quantiles(cat(c1_all))
    out["first_order_own_unit"] = quantiles(cat(own))
    out["first_order_two_largest_per_stimulated_unit"] = quantiles(cat(c1_max_per_stim))
    out["fraction_of_units_above_0.5_per_stimulated_unit"] = quantiles(cat(frac_high))
    out["first_order_sensory_to_motor"] = quantiles(cat(c1_sm))
    out["first_order_sensory_to_sensory"] = quantiles(cat(c1_ss))
    out["multi_order_all_pairs"] = quantiles(cat(cm_all))
    out["burst_percent"] = quantiles(cat(burst))
    out["baseline_rate_hz"] = quantiles(cat(rates))

    # Cartpole runs: reward per episode, motor counts per step and step timing, by condition.
    runs = {}
    for exp in data.values():
        for run in exp["cartpole"]["runs"]:
            kind = run.get("exp_type")
            slot = runs.setdefault(kind, dict(reward=[], count=[], dt=[], top=[], action=[], episodes=[]))
            if run.get("top_decile") is not None:
                slot["top"].append(float(run["top_decile"]))
            if not run.get("logs_available"):
                continue
            reward = run.get("reward_log") or {}
            if "reward" in reward:
                r = np.asarray(reward["reward"], dtype=float)
                slot["reward"].append(r); slot["episodes"].append(len(r))
            game = run.get("game_log") or {}
            if "time" in game and len(game["time"]) > 2:
                slot["dt"].append(np.diff(np.asarray(game["time"], dtype=float)))
            for name in ("spike_count_l", "spike_count_r"):
                if name in game:
                    try:
                        slot["count"].append(np.asarray(game[name], dtype=float).ravel())
                    except (TypeError, ValueError):
                        pass
            if "action" in game:
                try:
                    slot["action"].append(np.asarray(game["action"], dtype=float).ravel())
                except (TypeError, ValueError):
                    pass
    out["cartpole"] = {str(k): dict(runs=len(v["top"]), top_decile=quantiles(v["top"]),
                                    episode_reward=quantiles(cat(v["reward"])),
                                    episodes_per_run=quantiles(v["episodes"]),
                                    step_interval_sec=quantiles(cat(v["dt"])),
                                    motor_count_per_step=quantiles(cat(v["count"])),
                                    abs_action=quantiles(np.abs(cat(v["action"])))) for k, v in runs.items()}
    # One example trajectory for inferring the plant: pole angle and action of the first logged run.
    for exp in data.values():
        for run in exp["cartpole"]["runs"]:
            game = run.get("game_log") or {}
            if run.get("logs_available") and "pole_angle" in game and len(game["pole_angle"]) > 60:
                out["example_trajectory"] = dict(
                    exp_type=run.get("exp_type"), columns=list(game.keys()),
                    time=[float(v) for v in game["time"][:60]],
                    pole_angle=[float(v) for v in game["pole_angle"][:60]],
                    action=[float(np.ravel(v)[0]) for v in game["action"][:60]])
                break
        if "example_trajectory" in out:
            break
    out["experiments_table"] = per_exp
    target = Path(args.results)/"zenodo"/"reference.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as f:
        json.dump(out, f, indent=1, default=str)
    brief = {k: v for k, v in out.items() if k not in ("experiments_table", "example_trajectory")}
    print(json.dumps(brief, indent=1, default=str))
    print("WROTE", target)


if __name__ == "__main__":
    main()
