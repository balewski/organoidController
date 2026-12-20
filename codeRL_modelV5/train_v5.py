"""Closed-loop runs of the synthetic organoid on the cartpole.

    python train_v5.py --results RES --experiment gainmap    --replicas 4 --part 0
    python train_v5.py --results RES --experiment cycled     --copies 32 --rounds 4 --order none,random,pairs,adaptive
    python train_v5.py --results RES --experiment continuous --copies 32 --rounds 12 --order adaptive
    python train_v5.py --results RES --experiment patterns   --replicas 20
    python train_v5.py --results RES --experiment random_controller

gainmap     fixed multipliers of the two encoders on a grid, no plasticity, one cycle
cycled      cycles in the order of ``--order``, repeated ``rounds`` times, a rest before every cycle but the first
continuous  the same with one condition (default adaptive)
patterns    every ordered pair delivered once to a resting organoid with zero weights; multipliers afterwards
--delta 0 switches plasticity off.  One process handles ``copies`` organoid copies;
parts differ in their random numbers.  Output: RES/train/<experiment><tag>_part<k>.npz

The random numbers of a process are set by (--seed, --part, experiment), not by --tag or
--order.  Two sets that are to be compared as independent samples need different --seed.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from io_v5 import load, load_settings, provenance, save
from loop_v5 import CONDITION_CODES, NONE, ClosedLoop, random_controller
from organoid_v5 import Organoid, baseline_map, input_directions, plasticity_draws

DEFAULT = Path(__file__).with_name("settings_rl_P006640_w0_r1.json")


def build(cfg, copies, rng, plastic):
    """Organoid copies with the chosen roles; returns organoid, decoders, role record."""
    arrays, _ = load(cfg["fit_archive"], cfg["fit_archive_sha256"])
    fit = {k: arrays[k] for k in ("A", "C", "beta", "gamma")}
    scan, _ = load(cfg["scan_archive"])
    chosen = json.loads(Path(cfg["selection_file"]).read_text())["chosen"]
    if abs(chosen["chi"]-cfg["chi_selection"]) > 1e-9 or abs(chosen["zeta"]-cfg["zeta"]) > 1e-9:
        raise ValueError("roles were selected at another working point")
    encoders, decoders = chosen["configuration"]["encoders"], chosen["configuration"]["decoders"]
    training = list(chosen["training_units"])[:cfg["training_pool_size"]]
    channels = list(encoders)+training
    directions = input_directions(fit["C"][channels], cfg["zeta"], scan["perpendicular"][channels])
    omega = (cfg["omega_fast"], cfg["omega_slow"])
    B0 = baseline_map(directions, cfg["chi"], omega)
    M, D = len(channels), fit["A"].shape[0]
    spec = None
    draws = {}
    if plastic:
        org0 = Organoid(fit, B0, cfg, np.random.default_rng(0))
        r, l, kappa = plasticity_draws(M, D, org0.sigma, np.random.default_rng(cfg["plasticity_seed"]))
        bbar = omega[0]*directions[:, 0]+omega[1]*directions[:, 1]
        spec = dict(r=r, l=l, kappa=kappa, bbar=bbar, delta=cfg["delta"], rho_g=cfg["rho_g"], psi=cfg["psi"])
        draws = dict(plastic_r=r, plastic_l=l, plastic_kappa=kappa, plastic_bbar=bbar)
    organoid = Organoid(fit, B0, cfg, rng, shape=(copies,), plastic=spec)
    roles = dict(encoders=encoders, decoders=decoders, training_units=training, channels=channels,
                 unit_ids=[int(arrays["unit_ids"][c]) for c in channels])
    return organoid, decoders, roles, draws


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--experiment", required=True, choices=("gainmap", "cycled", "continuous", "patterns", "random_controller"))
    parser.add_argument("--settings", default=str(DEFAULT))
    parser.add_argument("--copies", type=int, default=16)
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--delta", type=float, default=None)
    parser.add_argument("--rho-g", type=float, default=None)
    parser.add_argument("--cycle-sec", type=float, default=None)
    parser.add_argument("--normalization", type=float, default=None)
    parser.add_argument("--tag", default="")
    parser.add_argument("--grid", default=None, help="comma-separated multipliers for the gain map")
    parser.add_argument("--chi", type=float, default=None, help="baseline input scale chi_0 (roles unchanged)")
    parser.add_argument("--pool", type=int, default=None, help="number of training units")
    parser.add_argument("--order", default=None, help="comma-separated conditions of one round: none, random, pairs, adaptive, always")
    parser.add_argument("--plasticity-seed", type=int, default=None)
    args = parser.parse_args()
    cfg, record = load_settings(args.settings)
    for key, value in (("delta", args.delta), ("rho_g", args.rho_g), ("cycle_sec", args.cycle_sec),
                       ("decode_normalization", args.normalization), ("chi", args.chi), ("training_pool_size", args.pool),
                       ("plasticity_seed", args.plasticity_seed)):
        if value is not None:
            cfg[key] = value
    out = Path(args.results)/"train"/f"{args.experiment}{args.tag}_part{args.part}.npz"
    if out.exists():
        raise SystemExit(f"{out} exists")
    rng = np.random.default_rng([args.seed, args.part, len(args.experiment)])
    meta = dict(provenance(cfg, record, {cfg["fit_archive"]: cfg["fit_archive_sha256"]}), kind=args.experiment,
                part=args.part, seed=args.seed)
    t0 = time.time()

    if args.experiment == "random_controller":
        arrays = {}
        for mean in cfg["random_controller_means"]:
            cycles = random_controller(mean, cfg["random_controller_cycles"], cfg, rng)
            arrays[f"q90_mean{mean:g}"] = np.array([np.percentile(c, 90) for c in cycles])
            arrays[f"lengths_mean{mean:g}"] = np.concatenate(cycles)
            print(f"random controller, mean count {mean:g}: episode median {np.median(arrays[f'lengths_mean{mean:g}']):.0f}, "
                  f"Q90 mean {arrays[f'q90_mean{mean:g}'].mean():.1f} sd {arrays[f'q90_mean{mean:g}'].std(ddof=1):.1f}", flush=True)
        save(out, arrays, meta)
        print("WROTE", out)
        return

    log = {k: [] for k in ("copy", "cycle", "condition", "episode", "length", "start_window", "end_window", "change",
                           "pattern", "m1", "m2", "z")}
    extra = {}
    if args.experiment == "gainmap":
        if args.grid:
            cfg["gain_grid"] = [float(v) for v in args.grid.split(",")]
        grid = np.asarray(cfg["gain_grid"])
        g1, g2 = [v.ravel() for v in np.meshgrid(grid, grid, indexing="ij")]
        g1, g2 = np.tile(g1, args.replicas), np.tile(g2, args.replicas)
        organoid, decoders, roles, draws = build(cfg, len(g1), rng, plastic=False)
        organoid.gain[:, 0], organoid.gain[:, 1] = g1, g2
        loop = ClosedLoop(organoid, decoders, cfg, rng, range(2, organoid.M))
        loop.run_cycle(np.full(len(g1), NONE), 0, log)
        extra = dict(gain1=g1, gain2=g2)
    elif args.experiment == "patterns":
        pool = cfg["training_pool_size"]
        P = pool*(pool-1)
        B = P*args.replicas
        organoid, decoders, roles, draws = build(cfg, B, rng, plastic=True)
        loop = ClosedLoop(organoid, decoders, cfg, rng, range(2, organoid.M))
        index = np.tile(np.arange(P), args.replicas)
        sched = np.stack([loop.schedule(pair) for pair in loop.pairs])[index]
        rows = np.arange(B)
        for k in range(sched.shape[1]):
            ok = sched[:, k] >= 0
            if ok.any():
                u = np.zeros((B, organoid.M))
                u[rows[ok], sched[ok, k]] = 1
                organoid.step(u)
            else:
                organoid.step(None)
        save(out, dict(pattern=index, pairs=np.asarray(loop.pairs), weights=organoid.w.copy(),
                       multipliers=organoid.multipliers().copy(), slow_state=organoid.z.copy(), **draws),
             dict(meta, roles=roles))
        m = organoid.multipliers()[:, :2]
        mean = np.array([m[index == i].mean(axis=0) for i in range(P)])
        print(f"patterns: {P} pairs x {args.replicas}; mean multipliers after one pattern: both encoders above 1.3 for "
              f"{int(((mean > 1.3).all(axis=1)).sum())} pairs, both below 0.7 for {int(((mean < 0.7).all(axis=1)).sum())}")
        print("WROTE", out)
        return
    else:
        plastic = cfg["delta"] > 0
        organoid, decoders, roles, draws = build(cfg, args.copies, rng, plastic=True)
        loop = ClosedLoop(organoid, decoders, cfg, rng, range(2, organoid.M))
        names = (args.order or ("none,random,adaptive" if args.experiment == "cycled" else "adaptive")).split(",")
        order = [CONDITION_CODES[name] for name in names]*args.rounds
        value_log = dict(copies=set(range(args.copies)), rows=[], values=[])
        trace = dict(copies=[0], rows=[])
        for c, cond in enumerate(order):
            if c:
                organoid.rest(cfg["rest_sec"], cfg)
            loop.run_cycle(np.full(args.copies, cond), c, log, value_log, trace)
            done = np.asarray(log["cycle"]) == c
            print(f"cycle {c} condition {cond}: {int(done.sum())} episodes, median length "
                  f"{np.median(np.asarray(log['length'])[done]):.0f}, {time.time()-t0:.0f} s", flush=True)
        extra = dict(cycle_condition=np.asarray(order), value_rows=np.asarray(value_log["rows"], dtype=np.int64).reshape(-1, 4),
                     values=np.asarray(value_log["values"], dtype=np.float32).reshape(-1, len(loop.pairs)),
                     pairs=np.asarray(loop.pairs), trace=np.asarray(trace["rows"], dtype=np.float32).reshape(-1, 10), **draws)
        meta["plastic"] = bool(plastic)
    meta["roles"] = roles
    arrays = {k: np.asarray(v) for k, v in log.items()}
    arrays.update(extra)
    save(out, arrays, meta)
    L = arrays["length"]
    print(f"{args.experiment} part {args.part}: {len(L)} episodes, median {np.median(L):.0f}, mean {L.mean():.1f}, "
          f"max {L.max()}, {time.time()-t0:.0f} s")
    print("WROTE", out)


if __name__ == "__main__":
    main()
