"""Tables of closed-loop runs: loaders shared by the report tools, and short text summaries.

    python summarize_rl_v5.py --results RES --gainmap gainmap_main     (prefix of the part files)
    python summarize_rl_v5.py --results RES --runs cycled_main

An "organoid" is one draw of the plasticity vectors (the part number of a
training run), an "experiment" one copy of it, a "cycle" 15 minutes of episodes.
"""
import argparse
from pathlib import Path

import numpy as np

from io_v5 import load

NAMES = {0: "none", 1: "random", 2: "adaptive", 3: "pairs", 4: "always"}
LOG_KEYS = ("copy", "cycle", "condition", "episode", "length", "start_window", "end_window", "change", "pattern", "m1", "m2", "z")


def parts(results, prefix):
    files = sorted(Path(results, "train").glob(f"{prefix}_part*.npz"))
    if not files:
        raise SystemExit(f"no files for {prefix}")
    return [load(f) for f in files]


def load_gainmap(results, prefix):
    """Grid and the tables mean, median, Q90, episodes of a gain map; rows m1, columns m2."""
    g1, g2, L = [], [], []
    for arrays, _ in parts(results, prefix):
        g1.append(arrays["gain1"][arrays["copy"]]); g2.append(arrays["gain2"][arrays["copy"]]); L.append(arrays["length"])
    g1, g2, L = np.concatenate(g1), np.concatenate(g2), np.concatenate(L)
    grid = np.unique(g1)
    cell = lambda f: np.array([[f(L[(g1 == a) & (g2 == b)]) for b in grid] for a in grid])
    return grid, dict(mean=cell(np.mean), median=cell(np.median), q90=cell(lambda x: np.percentile(x, 90)), episodes=cell(len))


def load_runs(results, prefix):
    """Episode log of all parts, with the column ``organoid`` (part number); also the per-part extras."""
    log = {k: [] for k in LOG_KEYS+("organoid",)}
    extras = {}
    for arrays, meta in parts(results, prefix):
        for k in LOG_KEYS:
            log[k].append(arrays[k])
        log["organoid"].append(np.full(len(arrays["copy"]), meta["part"]))
        extras[meta["part"]] = dict(arrays={k: v for k, v in arrays.items() if k not in LOG_KEYS}, meta=meta)
    return {k: np.concatenate(v) for k, v in log.items()}, extras


CYCLE_COLUMNS = ("organoid", "copy", "cycle", "condition", "q90", "median", "mean", "episodes", "delivered",
                 "m1", "m2", "first_third", "last_third")


def cycle_table(log):
    """One row per (organoid, experiment, cycle); columns CYCLE_COLUMNS, lengths in read windows."""
    key = (log["organoid"].astype(np.int64)*1000+log["copy"])*1000+log["cycle"]
    order = np.argsort(key, kind="stable")
    bounds = np.flatnonzero(np.diff(key[order]))+1
    rows = []
    for idx in np.split(order, bounds):
        L = log["length"][idx]
        third = max(len(L)//3, 1)
        rows.append((log["organoid"][idx[0]], log["copy"][idx[0]], log["cycle"][idx[0]], log["condition"][idx[0]],
                     np.percentile(L, 90), np.median(L), L.mean(), len(L), (log["pattern"][idx] != -1).mean(),
                     log["m1"][idx].mean(), log["m2"][idx].mean(), L[:third].mean(), L[-third:].mean()))
    table = np.array(rows, dtype=float)
    return {name: table[:, i] for i, name in enumerate(CYCLE_COLUMNS)}


def proficiency_threshold(results, prefix):
    """Mean + 3 sd of the cycle Q90 of the best of the random controllers (read windows)."""
    arrays, _ = parts(results, prefix)[0]
    stats = {k[len("q90_mean"):]: (v.mean(), v.std(ddof=1)) for k, v in arrays.items() if k.startswith("q90_mean")}
    best = max(stats, key=lambda k: stats[k][0])
    return stats[best][0]+3*stats[best][1], best, stats


def gainmap(results, prefix):
    grid, tables = load_gainmap(results, prefix)
    for name, key in (("mean episode length", "mean"), ("median", "median"), ("90% quantile", "q90"), ("episodes", "episodes")):
        print(f"\n{name}: rows m1 (encoder a1), columns m2 (encoder a2)")
        print("      "+" ".join(f"{b:7.2f}" for b in grid))
        for a, row in zip(grid, tables[key]):
            print(f"{a:5.2f} "+" ".join(f"{v:7.1f}" for v in row))


def runs(results, prefix):
    log, _ = load_runs(results, prefix)
    t = cycle_table(log)
    print("condition  cycles   Q90 mean   Q90 median   median len   mean len   m1 mean   m2 mean   delivered   episodes/cycle   last third - first third")
    for cond in np.unique(t["condition"]):
        s = t["condition"] == cond
        print(f"{NAMES[int(cond)]:9s} {int(s.sum()):6d} {t['q90'][s].mean():10.1f} {np.median(t['q90'][s]):12.1f} {np.median(t['median'][s]):12.1f} "
              f"{t['mean'][s].mean():10.1f} {t['m1'][s].mean():9.3f} {t['m2'][s].mean():9.3f} {t['delivered'][s].mean():11.2f} "
              f"{t['episodes'][s].mean():12.1f} {(t['last_third'][s]-t['first_third'][s]).mean():14.1f}")
    print("by cycle index: condition, Q90 mean")
    for c in np.unique(t["cycle"]):
        s = t["cycle"] == c
        print(f"  cycle {int(c):2d} {NAMES[int(t['condition'][s][0])]:9s} Q90 {t['q90'][s].mean():6.1f}  mean len {t['mean'][s].mean():6.1f}  "
              f"m1 {t['m1'][s].mean():.3f} m2 {t['m2'][s].mean():.3f}")
    print("by organoid: mean Q90 per condition")
    for o in np.unique(t["organoid"]):
        print(f"  organoid {int(o):3d} "+"  ".join(
            f"{NAMES[int(cond)]} {t['q90'][(t['organoid'] == o) & (t['condition'] == cond)].mean():6.1f}" for cond in np.unique(t["condition"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--gainmap", default=None)
    parser.add_argument("--runs", default=None)
    args = parser.parse_args()
    if args.gainmap:
        gainmap(args.results, args.gainmap)
    if args.runs:
        runs(args.results, args.runs)
