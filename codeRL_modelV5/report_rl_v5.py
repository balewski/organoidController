#!/usr/bin/env python
"""Numbers and tables of the training report, from the closed-loop archives.

    python report_rl_v5.py --results RES

Writes RES/report/summary_rl.npz (everything the figures need), values.tex (one
macro per number) and table bodies tab_*.tex.  The prose of the report inputs
these files, so no number is typed by hand.  Episode lengths are reported as
time balanced in seconds: read windows times the window length (0.2 s).
"""
import argparse
from pathlib import Path

import numpy as np
from scipy import stats

from io_v5 import load, load_settings, provenance, read_json, save
from summarize_rl_v5 import CYCLE_COLUMNS, NAMES, cycle_table, load_gainmap, load_runs, parts, proficiency_threshold

DEFAULT = Path(__file__).with_name("settings_rl_P006640_w0_r1.json")
GROUPS = ("none", "random", "pairs", "adaptive", "cont_pairs", "cont_adaptive")
LABELS = {"none": "none", "random": "random (5 units)", "pairs": "random pairs", "adaptive": "adaptive",
          "cont_pairs": "random pairs, continuous", "cont_adaptive": "adaptive, continuous"}
MACRO = {"none": "None", "random": "Random", "pairs": "Pairs", "adaptive": "Adaptive", "cont_pairs": "ContPairs",
         "cont_adaptive": "ContAdaptive"}


def fixed(value, digits):
    if round(float(value), digits) == 0:
        value = 0.
    text = f"{value:,.{digits}f}".replace(",", "{,}")
    return text.replace("-", "$-$") if text.startswith("-") else text


def integer(value):
    return f"{int(round(value)):,}".replace(",", "{,}")


def pvalue(p):
    if p < 1e-300:
        return "$<10^{-300}$"
    if p >= 0.001:
        return f"{p:.3f}"
    mantissa, exponent = f"{p:.1e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


class Values:
    def __init__(self):
        self.items = []

    def add(self, name, text):
        assert name.isalpha(), name
        self.items.append((name, str(text)))

    def write(self, path):
        Path(path).write_text("".join(f"\\newcommand{{\\v{n}}}{{{t}}}\n" for n, t in self.items))
        print("wrote", path)


def write(path, rows):
    Path(path).write_text("\n".join(rows)+"\n")
    print("wrote", path)


def dunn_holm(samples):
    """Kruskal-Wallis H test and Dunn's pairwise tests with Holm correction.

    ``samples``: dictionary name -> values.  Returns (H, p), {(a, b): corrected p}.
    """
    names = list(samples)
    data = np.concatenate([samples[n] for n in names])
    ranks = stats.rankdata(data)
    N = len(data)
    _, counts = np.unique(data, return_counts=True)
    ties = (counts**3-counts).sum()
    variance = N*(N+1)/12-ties/(12*(N-1))
    mean_rank, size, start = {}, {}, 0
    for n in names:
        k = len(samples[n])
        mean_rank[n], size[n] = ranks[start:start+k].mean(), k
        start += k
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i+1:]]
    raw = np.array([2*stats.norm.sf(abs(mean_rank[a]-mean_rank[b])/np.sqrt(variance*(1/size[a]+1/size[b]))) for a, b in pairs])
    order = np.argsort(raw)
    adjusted = np.empty(len(raw))
    running = 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., (len(raw)-rank)*raw[i]))
        adjusted[i] = running
    return stats.kruskal(*[samples[n] for n in names]), dict(zip(pairs, adjusted))


def bilinear(grid, table, m1, m2):
    """Gain-map value at multipliers (m1, m2), clipped to the grid."""
    m1, m2 = np.clip(m1, grid[0], grid[-1]), np.clip(m2, grid[0], grid[-1])
    i = np.clip(np.searchsorted(grid, m1)-1, 0, len(grid)-2)
    j = np.clip(np.searchsorted(grid, m2)-1, 0, len(grid)-2)
    a, b = (m1-grid[i])/(grid[i+1]-grid[i]), (m2-grid[j])/(grid[j+1]-grid[j])
    return (1-a)*(1-b)*table[i, j]+a*(1-b)*table[i+1, j]+(1-a)*b*table[i, j+1]+a*b*table[i+1, j+1]


def scan_diagonal(results, prefixes, sec):
    """Mean time balanced at equal multipliers (m, m), by decoder normalization, pooled over the scan sets.

    Returns {sigma_r: {m: seconds}} and the input scale of the scans."""
    acc, chi = {}, set()
    for prefix in prefixes:
        settings = parts(results, prefix)[0][1]["settings"]
        chi.add(settings["chi"])
        grid, tables = load_gainmap(results, prefix)
        slot = acc.setdefault(float(settings["decode_normalization"]), {})
        for i, m in enumerate(grid):
            a = slot.setdefault(round(float(m), 3), [0., 0])
            a[0] += tables["mean"][i, i]*tables["episodes"][i, i]
            a[1] += tables["episodes"][i, i]
    if len(chi) != 1:
        raise ValueError("scan sets use different input scales")
    return {sigma: {m: sec*total/n for m, (total, n) in slot.items()} for sigma, slot in acc.items()}, chi.pop()


def arrays_random(results, prefix, key):
    return parts(results, prefix)[0][0][f"lengths_mean{key}"]


def by_organoid(t, select, column="q90"):
    organoids = np.unique(t["organoid"])
    return organoids, np.array([t[column][select & (t["organoid"] == o)].mean() for o in organoids])


def after_decision(log, sec):
    """Time balanced of the episode that follows a delivery decision, by condition.

    Returns condition -> (mean after Delta R <= 0, mean after Delta R > 0, share with Delta R <= 0).
    With patterns, Delta R <= 0 is followed by a pattern; without, nothing happens in either case.
    """
    key = ((log["organoid"].astype(np.int64)*1000+log["copy"])*1000+log["cycle"])*1000+log["episode"]
    order = np.argsort(key)
    same = np.diff(key[order]//1000) == 0                    # consecutive episodes of one cycle
    prev, nxt = order[:-1][same], order[1:][same]
    out = {}
    for cond in np.unique(log["condition"]):
        s = log["condition"][prev] == cond
        stalled = log["change"][prev][s] <= 0
        L = log["length"][nxt][s]*sec
        out[int(cond)] = (L[stalled].mean(), L[~stalled].mean(), stalled.mean())
    return out


def time_course(log, cfg, edges_sec):
    """Mean episode length by condition and by the time in the cycle at which the episode started."""
    start = log["start_window"]*cfg["read_window_ms"]/1000.
    out = {}
    for cond in np.unique(log["condition"]):
        s = log["condition"] == cond
        out[int(cond)] = np.array([log["length"][s & (start >= a) & (start < b)].mean()*cfg["read_window_ms"]/1000.
                                   for a, b in zip(edges_sec[:-1], edges_sec[1:])])
    return out


def policy(extras, cfg, edges_deg):
    """Mean force against the pole angle at the start of the window, by condition (traced experiments)."""
    slope = 4*cfg["encode_scale"]**2*cfg["encode_bias"]
    total, count = {}, {}
    for part in extras.values():
        trace, order = part["arrays"]["trace"], part["arrays"]["cycle_condition"]
        if not len(trace):
            continue
        cond = order[trace[:, 0].astype(int)]
        theta = np.rad2deg(np.arcsin(np.clip((trace[:, 9]-trace[:, 8])/slope, -1, 1)))
        which = np.digitize(theta, edges_deg)-1
        ok = (which >= 0) & (which < len(edges_deg)-1)
        for c in np.unique(cond):
            s = ok & (cond == c)
            total.setdefault(int(c), np.zeros(len(edges_deg)-1))
            count.setdefault(int(c), np.zeros(len(edges_deg)-1))
            np.add.at(total[int(c)], which[s], trace[s, 5])
            np.add.at(count[int(c)], which[s], 1)
    return {c: total[c]/np.maximum(count[c], 1) for c in total}, count


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", required=True)
    parser.add_argument("--settings", default=str(DEFAULT))
    args = parser.parse_args()
    cfg, record = load_settings(args.settings)
    sets = cfg["report_sets"]
    out = Path(args.results)/"report"
    out.mkdir(parents=True, exist_ok=True)
    sec = cfg["read_window_ms"]/1000.
    v = Values()
    A = {}                                                    # arrays of the summary archive

    # ---------------------------------------------------------------- working point
    for name, key, digits in (("ChiZero", "chi", 0), ("ChiSelection", "chi_selection", 0), ("Zeta", "zeta", 1),
                              ("SigmaR", "decode_normalization", 0), ("RhoG", "rho_g", 1), ("Delta", "delta", 0),
                              ("Psi", "psi", 1), ("TauW", "tau_w_sec", 0), ("TauE", "tau_e_ms", 0), ("RestSec", "rest_sec", 0),
                              ("CycleSec", "cycle_sec", 0), ("ForceMax", "force_max_N", 0), ("ThetaMax", "theta_max_deg", 0)):
        v.add(name, fixed(cfg[key], digits))
    v.add("TauZHours", fixed(cfg["tau_z_sec"]/3600, 0))
    v.add("RestMin", fixed(cfg["rest_sec"]/60, 0))
    v.add("CycleMin", fixed(cfg["cycle_sec"]/60, 0))
    v.add("Pool", integer(cfg["training_pool_size"]))
    v.add("PairCount", integer(cfg["training_pool_size"]*(cfg["training_pool_size"]-1)))
    v.add("PauseSec", fixed(cfg["pause_windows"]*sec, 1))
    v.add("WindowMs", fixed(cfg["read_window_ms"], 0))

    # ---------------------------------------------------------------- random controller, threshold
    threshold, best, rstats = proficiency_threshold(args.results, sets["random"])
    threshold *= sec
    v.add("RandomBestMeanLen", fixed(arrays_random(args.results, sets["random"], best).mean()*sec, 1))
    v.add("RandomBestMedianLen", fixed(np.median(arrays_random(args.results, sets["random"], best))*sec, 1))
    rstats = {k: (m*sec, sd*sec) for k, (m, sd) in rstats.items()}
    arrays, _ = parts(args.results, sets["random"])[0]
    rows = []
    for mean in cfg["random_controller_means"]:
        key = f"{mean:g}"
        L = arrays[f"lengths_mean{key}"]
        rows.append(f"{key} & {fixed(np.median(L)*sec, 1)} & {fixed(rstats[key][0], 2)} & {fixed(rstats[key][1], 2)} & "
                    f"{fixed(rstats[key][0]+3*rstats[key][1], 2)} \\\\")
    write(out/"tab_random.tex", rows)
    v.add("Threshold", fixed(threshold, 1))
    v.add("ThresholdWindows", fixed(threshold/sec, 0))
    v.add("RandomBestCount", best)
    v.add("RandomBestMean", fixed(rstats[best][0], 2))
    v.add("RandomBestSd", fixed(rstats[best][1], 2))
    v.add("RandomCycles", integer(cfg["random_controller_cycles"]))
    first_threshold, _, _ = proficiency_threshold(args.results, sets["random_first"])
    v.add("ThresholdSigmaOne", fixed(first_threshold*sec, 1))
    A["threshold"] = np.array(threshold)

    # ---------------------------------------------------------------- gain map
    grid, tables = load_gainmap(args.results, sets["gainmap"])
    for key in ("mean", "median", "q90"):
        tables[key] = tables[key]*sec
    A["gain_grid"] = grid
    for key, table in tables.items():
        A[f"gain_{key}"] = table
    rows = [f"{a:.1f} & "+" & ".join(fixed(x, 1) for x in row)+" \\\\" for a, row in zip(grid, tables["mean"])]
    write(out/"tab_gainmap.tex", rows)
    centre = int(np.argmin(np.abs(grid-1)))
    v.add("GainCentre", fixed(tables["mean"][centre, centre], 1))
    v.add("GainCentreQ", fixed(tables["q90"][centre, centre], 1))
    v.add("GainBest", fixed(tables["mean"].max(), 1))
    i, j = np.unravel_index(np.argmax(tables["mean"]), tables["mean"].shape)
    v.add("GainBestMOne", fixed(grid[i], 1))
    v.add("GainBestMTwo", fixed(grid[j], 1))
    v.add("GainWorst", fixed(tables["mean"].min(), 1))
    v.add("GainLowLow", fixed(tables["mean"][0, 0], 1))
    v.add("GainEpisodes", integer(tables["episodes"].mean()))

    # ---------------------------------------------------------------- scans that fixed the working point
    diagonal, chi_scan = scan_diagonal(args.results, sets["scans"], sec)
    columns = (0., 0.25, 0.4, 0.5, 1.0, 1.5, 2.0)
    rows = []
    for sigma in sorted(diagonal):
        cells = [fixed(diagonal[sigma][m], 1) if m in diagonal[sigma] else "--" for m in columns]
        rows.append(f"{sigma:g} & "+" & ".join(cells)+" \\\\")
    write(out/"tab_scan.tex", rows)
    v.add("ScanChi", fixed(chi_scan, 0))
    first_grid, first_tables = load_gainmap(args.results, sets["scans"][0])
    inner = (first_grid >= 0.6-1e-9) & (first_grid <= 1.4+1e-9)
    block = first_tables["mean"][np.ix_(inner, inner)]*sec
    v.add("ScanFlatMin", fixed(block.min(), 1))
    v.add("ScanFlatMax", fixed(block.max(), 1))
    v.add("ScanOneZero", fixed(diagonal[1.0][0.], 1))
    v.add("ScanOneOne", fixed(diagonal[1.0][1.0], 1))
    v.add("ScanSixteenOne", fixed(diagonal[16.0][1.0], 1))
    v.add("ScanSixteenHalf", fixed(diagonal[16.0][0.5], 1))

    # ---------------------------------------------------------------- runs
    cycled, cycled_extra = load_runs(args.results, sets["cycled"])
    adaptive, adaptive_extra = load_runs(args.results, sets["adaptive"])
    pairs, _ = load_runs(args.results, sets["pairs"])
    noplast, noplast_extra = load_runs(args.results, sets["noplast"])
    T = dict(cycled=cycle_table(cycled), cont_adaptive=cycle_table(adaptive), cont_pairs=cycle_table(pairs),
             noplast=cycle_table(noplast))
    for t in T.values():
        for column in ("q90", "median", "mean", "first_third", "last_third"):
            t[column] = t[column]*sec
    for name, t in T.items():
        A[f"cycles_{name}"] = np.stack([t[c] for c in CYCLE_COLUMNS], axis=1)
    codes = {name: code for code, name in NAMES.items()}
    group = {name: (T["cycled"], T["cycled"]["condition"] == codes[name]) for name in ("none", "random", "pairs", "adaptive")}
    group["cont_pairs"] = (T["cont_pairs"], np.ones(len(T["cont_pairs"]["q90"]), bool))
    group["cont_adaptive"] = (T["cont_adaptive"], np.ones(len(T["cont_adaptive"]["q90"]), bool))
    organoids = np.unique(T["cycled"]["organoid"])
    # second threshold: the organoid with fixed weights (no plasticity), all conditions pooled
    q_fixed = T["noplast"]["q90"]
    threshold_fixed = q_fixed.mean()+3*q_fixed.std(ddof=1)
    A["threshold_fixed"] = np.array(threshold_fixed)
    v.add("ThresholdFixed", fixed(threshold_fixed, 1))
    v.add("FixedQMean", fixed(q_fixed.mean(), 1))
    v.add("FixedQSd", fixed(q_fixed.std(ddof=1), 1))
    v.add("FixedMeanLen", fixed(T["noplast"]["mean"].mean(), 1))
    v.add("FixedMedianLen", fixed(np.median(T["noplast"]["median"]), 1))
    logs = dict(none=cycled, random=cycled, pairs=cycled, adaptive=cycled, cont_pairs=pairs, cont_adaptive=adaptive)
    v.add("Organoids", integer(len(organoids)))
    v.add("Copies", integer(len(np.unique(T["cycled"]["copy"]))))
    v.add("Rounds", integer(len(np.unique(T["cycled"]["cycle"]))/4))
    v.add("ContCycles", integer(len(np.unique(T["cont_adaptive"]["cycle"]))))
    v.add("EpisodesTotal", integer(len(cycled["length"])+len(adaptive["length"])+len(pairs["length"])))

    rows, per_organoid = [], {}
    for name in GROUPS:
        t, s = group[name]
        q = t["q90"][s]
        _, per_organoid[name] = by_organoid(t, s)
        prof = 100*(q > threshold).mean()
        prof_fixed = 100*(q > threshold_fixed).mean()
        log = logs[name]
        mine = log["condition"] == codes[name] if name in codes else np.ones(len(log["length"]), bool)
        predicted_len = bilinear(grid, tables["mean"], log["m1"][mine], log["m2"][mine]).mean()
        m = MACRO[name]
        v.add(f"ProficientFixed{m}", fixed(prof_fixed, 1))
        v.add(f"PredictedLen{m}", fixed(predicted_len, 1))
        v.add(f"PredictedAtMean{m}", fixed(float(bilinear(grid, tables["mean"], log["m1"][mine].mean(), log["m2"][mine].mean())), 1))
        v.add(f"SdMOne{m}", fixed(log["m1"][mine].std(), 2))
        v.add(f"SdMTwo{m}", fixed(log["m2"][mine].std(), 2))
        v.add(f"Cycles{m}", integer(len(q)))
        v.add(f"Q{m}", fixed(q.mean(), 1))
        v.add(f"QMedian{m}", fixed(np.median(q), 1))
        v.add(f"Proficient{m}", fixed(prof, 1))
        v.add(f"MeanLen{m}", fixed(t["mean"][s].mean(), 1))
        v.add(f"MedianLen{m}", fixed(np.median(t["median"][s]), 1))
        v.add(f"Delivered{m}", fixed(100*t["delivered"][s].mean(), 0))
        v.add(f"Within{m}", fixed((t["last_third"][s]-t["first_third"][s]).mean(), 2))
        v.add(f"MOne{m}", fixed(t["m1"][s].mean(), 2))
        v.add(f"MTwo{m}", fixed(t["m2"][s].mean(), 2))
        lo, hi = np.percentile(q, [25, 75])
        rows.append(f"{LABELS[name]} & {integer(len(q))} & {fixed(t['mean'][s].mean(), 1)} & {fixed(predicted_len, 1)} & {fixed(q.mean(), 1)} & "
                    f"{fixed(np.median(q), 1)} ({fixed(lo, 1)}--{fixed(hi, 1)}) & {fixed(prof, 1)} & {fixed(prof_fixed, 1)} & "
                    f"{fixed(100*t['delivered'][s].mean(), 0)} \\\\")
        A[f"organoid_q90_{name}"] = per_organoid[name]
    write(out/"tab_conditions.tex", rows)
    A["organoids"] = organoids

    # single experiments: mean Q90 of the cycles of one condition within one experiment (one copy of one organoid)
    t = T["cycled"]
    experiment = t["organoid"].astype(np.int64)*1000+t["copy"].astype(np.int64)
    ids = np.unique(experiment)
    single = {name: np.array([t["q90"][(experiment == e) & (t["condition"] == codes[name])].mean() for e in ids])
              for name in ("none", "random", "pairs", "adaptive")}
    v.add("Experiments", integer(len(ids)))
    for a, b in (("adaptive", "none"), ("adaptive", "pairs"), ("adaptive", "random"), ("pairs", "none")):
        diff = single[a]-single[b]
        key = MACRO[a]+"Vs"+MACRO[b]
        v.add(f"SingleWins{key}", fixed(100*(diff > 0).mean(), 0))
        v.add(f"SingleSd{key}", fixed(diff.std(ddof=1), 1))
    winner = np.argmax(np.stack([single[n] for n in ("none", "random", "pairs", "adaptive")]), axis=0)
    for k, name in enumerate(("none", "random", "pairs", "adaptive")):
        v.add(f"SingleBest{MACRO[name]}", fixed(100*(winner == k).mean(), 0))
    v.add("CyclesPerCondition", integer(len(np.unique(t["cycle"]))/4))

    # tests on cycles (the paper's analysis) and on organoids (independent units)
    (H, pH), dunn = dunn_holm({name: group[name][0]["q90"][group[name][1]] for name in GROUPS})
    v.add("KruskalH", fixed(H, 0))
    v.add("KruskalP", pvalue(pH))
    rows = []
    for a, b in (("random", "none"), ("pairs", "none"), ("adaptive", "none"), ("adaptive", "random"), ("adaptive", "pairs"),
                 ("cont_adaptive", "none"), ("cont_adaptive", "cont_pairs"), ("cont_adaptive", "adaptive")):
        p_cycles = dunn[(a, b)] if (a, b) in dunn else dunn[(b, a)]
        diff = per_organoid[a]-per_organoid[b]
        w = stats.wilcoxon(diff)
        wins = int((diff > 0).sum())
        key = MACRO[a]+"Vs"+MACRO[b]
        v.add(f"Diff{key}", fixed(diff.mean(), 2))
        v.add(f"Wins{key}", integer(wins))
        v.add(f"PCycles{key}", pvalue(p_cycles))
        v.add(f"POrganoids{key}", pvalue(w.pvalue))
        rows.append(f"{LABELS[a]} & {LABELS[b]} & {fixed(diff.mean(), 2)} & {wins} of {len(diff)} & {pvalue(w.pvalue)} & {pvalue(p_cycles)} \\\\")
    write(out/"tab_tests.tex", rows)

    rows = []
    for k, o in enumerate(organoids):
        rows.append(f"{int(o)} & "+" & ".join(fixed(per_organoid[name][k], 1) for name in GROUPS)+" \\\\")
    rows.append("\\midrule")
    rows.append("mean & "+" & ".join(fixed(per_organoid[name].mean(), 1) for name in GROUPS)+" \\\\")
    write(out/"tab_organoids.tex", rows)

    # no plasticity
    t = T["noplast"]
    rows = []
    for code in np.unique(t["condition"]):
        s = t["condition"] == code
        name = NAMES[int(code)]
        v.add(f"NoPlastQ{MACRO[name]}", fixed(t["q90"][s].mean(), 1))
        rows.append(f"{LABELS[name]} & {int(s.sum())} & {fixed(t['mean'][s].mean(), 1)} & {fixed(t['q90'][s].mean(), 1)} & "
                    f"{fixed(t['q90'][s].std(ddof=1)/np.sqrt(s.sum()), 1)} & {fixed(100*(t['q90'][s] > threshold).mean(), 1)} \\\\")
    write(out/"tab_noplast.tex", rows)
    v.add("NoPlastKruskalP", pvalue(stats.kruskal(*[t["q90"][t["condition"] == c] for c in np.unique(t["condition"])]).pvalue))
    v.add("NoPlastQAll", fixed(t["q90"].mean(), 1))
    v.add("NoPlastCycles", integer(len(t["q90"])))
    v.add("NoPlastProficient", fixed(100*(t["q90"] > threshold).mean(), 1))
    v.add("NoPlastProficientFixed", fixed(100*(t["q90"] > threshold_fixed).mean(), 1))
    v.add("NoneOrganoidMin", fixed(per_organoid["none"].min(), 1))
    v.add("NoneOrganoidMax", fixed(per_organoid["none"].max(), 1))
    v.add("ContAdaptiveOrganoidMin", fixed(per_organoid["cont_adaptive"].min(), 1))
    v.add("ContAdaptiveOrganoidMax", fixed(per_organoid["cont_adaptive"].max(), 1))
    v.add("RestFactor", f"{np.exp(-cfg['rest_sec']/cfg['tau_w_sec']):.0e}".replace("e-0", r"\times10^{-")+"}")

    # the episode after a delivery decision
    rows = []
    decision = after_decision(cycled, sec)
    for name in ("none", "random", "pairs", "adaptive"):
        a, b, share = decision[codes[name]]
        m = MACRO[name]
        v.add(f"AfterStalled{m}", fixed(a, 2))
        v.add(f"AfterImproving{m}", fixed(b, 2))
        rows.append(f"{LABELS[name]} & {fixed(100*share, 0)} & {fixed(a, 2)} & {fixed(b, 2)} & {fixed(b-a, 2)} \\\\")
    fixed_decision = after_decision(dict(noplast, condition=np.zeros_like(noplast["condition"])), sec)[0]
    rows.append("\\midrule")
    rows.append(f"no plasticity, all conditions & {fixed(100*fixed_decision[2], 0)} & {fixed(fixed_decision[0], 2)} & "
                f"{fixed(fixed_decision[1], 2)} & {fixed(fixed_decision[1]-fixed_decision[0], 2)} \\\\")
    write(out/"tab_after.tex", rows)
    v.add("AfterStalledFixed", fixed(fixed_decision[0], 2))
    v.add("AfterImprovingFixed", fixed(fixed_decision[1], 2))
    v.add("SelectionNextEpisode", fixed(decision[codes["adaptive"]][0]-decision[codes["pairs"]][0], 2))

    # how much of the possible improvement is realized
    fixed_mean = T["noplast"]["mean"].mean()
    best_mean = tables["mean"].max()
    cont = T["cont_adaptive"]["mean"].mean()
    v.add("CapturedPercent", fixed(100*(cont-fixed_mean)/(best_mean-fixed_mean), 0))
    qc = T["cont_adaptive"]["q90"].mean()
    v.add("GainOverRandomController", fixed(100*(qc/rstats[best][0]-1), 0))
    v.add("GainOverFixed", fixed(100*(qc/q_fixed.mean()-1), 0))
    v.add("GainOverContPairs", fixed(100*(qc/T["cont_pairs"]["q90"].mean()-1), 0))
    v.add("FixedOverRandomController", fixed(100*(q_fixed.mean()/rstats[best][0]-1), 0))

    # ---------------------------------------------------------------- further sets
    # replicates of the continuous sets with independent random numbers; random pairs after every episode
    extra_rows = []
    for name, key, label, macro in (("cont_adaptive_rep", "adaptive_rep", "adaptive, continuous (replicate)", "ContAdaptiveRep"),
                                    ("cont_pairs_rep", "pairs_rep", "random pairs, continuous (replicate)", "ContPairsRep"),
                                    ("always", "always", "random pairs after every episode", "Always")):
        log, _ = load_runs(args.results, sets[key])
        t = cycle_table(log)
        for column in ("q90", "median", "mean", "first_third", "last_third"):
            t[column] = t[column]*sec
        T[name] = t
        A[f"cycles_{name}"] = np.stack([t[c] for c in CYCLE_COLUMNS], axis=1)
        everything = np.ones(len(t["q90"]), bool)
        _, per_organoid[name] = by_organoid(t, everything)
        A[f"organoid_q90_{name}"] = per_organoid[name]
        cyc = np.unique(t["cycle"])
        A[f"rounds_{name}"] = np.array([t["q90"][t["cycle"] == c].mean() for c in cyc])
        predicted_len = bilinear(grid, tables["mean"], log["m1"], log["m2"]).mean()
        del log
        q = t["q90"]
        lo, hi = np.percentile(q, [25, 75])
        v.add(f"Cycles{macro}", integer(len(q)))
        v.add(f"Q{macro}", fixed(q.mean(), 1))
        v.add(f"MeanLen{macro}", fixed(t["mean"].mean(), 1))
        v.add(f"Delivered{macro}", fixed(100*t["delivered"].mean(), 0))
        v.add(f"Proficient{macro}", fixed(100*(q > threshold).mean(), 1))
        v.add(f"ProficientFixed{macro}", fixed(100*(q > threshold_fixed).mean(), 1))
        extra_rows.append(f"{label} & {integer(len(q))} & {fixed(t['mean'].mean(), 1)} & {fixed(predicted_len, 1)} & {fixed(q.mean(), 1)} & "
                          f"{fixed(np.median(q), 1)} ({fixed(lo, 1)}--{fixed(hi, 1)}) & {fixed(100*(q > threshold).mean(), 1)} & "
                          f"{fixed(100*(q > threshold_fixed).mean(), 1)} & {fixed(100*t['delivered'].mean(), 0)} \\\\")
    write(out/"tab_extra.tex", extra_rows)
    rows = []
    for a, b, la, lb, key in (("cont_adaptive_rep", "cont_pairs_rep", "adaptive, continuous (replicate)", "random pairs, continuous (replicate)", "RepAdaptiveVsRepPairs"),
                              ("cont_adaptive", "cont_pairs_rep", "adaptive, continuous", "random pairs, continuous (replicate)", "AdaptiveVsRepPairs"),
                              ("cont_adaptive_rep", "cont_pairs", "adaptive, continuous (replicate)", "random pairs, continuous", "RepAdaptiveVsPairs"),
                              ("cont_adaptive_rep", "cont_adaptive", "adaptive, continuous (replicate)", "adaptive, continuous", "RepAdaptiveVsAdaptive"),
                              ("cont_pairs_rep", "cont_pairs", "random pairs, continuous (replicate)", "random pairs, continuous", "RepPairsVsPairs"),
                              ("always", "cont_pairs", "random pairs after every episode", "random pairs, continuous", "AlwaysVsPairs"),
                              ("cont_adaptive", "always", "adaptive, continuous", "random pairs after every episode", "AdaptiveVsAlways")):
        diff = per_organoid[a]-per_organoid[b]
        w = stats.wilcoxon(diff)
        v.add(f"Diff{key}", fixed(diff.mean(), 2))
        v.add(f"Wins{key}", integer((diff > 0).sum()))
        v.add(f"POrganoids{key}", pvalue(w.pvalue))
        rows.append(f"{la} & {lb} & {fixed(diff.mean(), 2)} & {int((diff > 0).sum())} of {len(diff)} & {pvalue(w.pvalue)} \\\\")
    write(out/"tab_tests_extra.tex", rows)
    v.add("RepOrganoidCorrelation", fixed(np.corrcoef(per_organoid["cont_adaptive"]-per_organoid["cont_pairs"],
                                                      per_organoid["cont_adaptive_rep"]-per_organoid["cont_pairs_rep"])[0, 1], 2))
    def by_cycle(name):
        t = T[name]
        return np.array([t["q90"][t["cycle"] == c].mean() for c in np.unique(t["cycle"])])
    first, second = by_cycle("cont_adaptive"), by_cycle("cont_adaptive_rep")
    v.add("ContAdaptiveCycleOneBoth", fixed((first[0]+second[0])/2, 1))
    v.add("ContAdaptiveLateBoth", fixed((first[4:].mean()+second[4:].mean())/2, 1))
    v.add("ContPairsAllBoth", fixed((by_cycle("cont_pairs").mean()+by_cycle("cont_pairs_rep").mean())/2, 1))
    v.add("CycleScatter", fixed(np.std(np.concatenate([by_cycle("cont_pairs"), by_cycle("cont_pairs_rep")]), ddof=1), 2))
    v.add("PeakFirst", fixed(first[3:8].mean(), 1))                      # cycles 4 to 8
    v.add("PeakReplicate", fixed(second[3:8].mean(), 1))
    v.add("EndFirst", fixed(first[8:].mean(), 1))                        # cycles 9 to 12
    v.add("EndReplicate", fixed(second[8:].mean(), 1))
    v.add("CycleOneFirst", fixed(first[0], 1))
    v.add("CycleOneReplicate", fixed(second[0], 1))
    # per organoid, both sets averaged: cycle 1, cycles 4 to 8, cycles 9 to 12
    def spans(name):
        t = T[name]
        pick = lambda lo, hi: np.array([t["q90"][(t["organoid"] == o) & (t["cycle"] >= lo) & (t["cycle"] < hi)].mean() for o in organoids])
        return pick(0, 1), pick(3, 8), pick(8, 12)
    for label, pair in (("Adaptive", ("cont_adaptive", "cont_adaptive_rep")), ("Pairs", ("cont_pairs", "cont_pairs_rep"))):
        one, peak, end = (np.mean(x, axis=0) for x in zip(spans(pair[0]), spans(pair[1])))
        for key, diff in (("Rise", peak-one), ("LateChange", end-peak)):
            v.add(f"{key}{label}", fixed(diff.mean(), 2))
            v.add(f"{key}{label}Wins", integer((diff > 0).sum()))
            v.add(f"{key}{label}P", pvalue(stats.wilcoxon(diff).pvalue))
    # the split at cycle 9 was chosen on the first set; the replicate alone is the clean test
    one, peak, end = spans("cont_adaptive_rep")
    v.add("LateChangeReplicate", fixed((end-peak).mean(), 2))
    v.add("LateChangeReplicateWins", integer(((end-peak) > 0).sum()))
    v.add("LateChangeReplicateP", pvalue(stats.wilcoxon(end-peak).pvalue))
    one, peak, end = spans("cont_adaptive")
    v.add("LateChangeFirst", fixed((end-peak).mean(), 2))
    # standard error of the mean Q90 of one cycle index (384 cycles)
    t = T["cont_adaptive"]
    v.add("CycleMeanError", fixed(np.mean([t["q90"][t["cycle"] == c].std(ddof=1)/np.sqrt((t["cycle"] == c).sum())
                                           for c in np.unique(t["cycle"])]), 2))
    v.add("EpisodesExtra", integer(sum(T[n]["episodes"].sum() for n in ("cont_adaptive_rep", "cont_pairs_rep", "always"))))

    # ---------------------------------------------------------------- extension: further organoids, cycled experiment
    ext_log, _ = load_runs(args.results, sets["extension"])
    ext_episodes = len(ext_log["length"])
    t = cycle_table(ext_log)
    del ext_log
    for column in ("q90", "median", "mean", "first_third", "last_third"):
        t[column] = t[column]*sec
    A["cycles_extension"] = np.stack([t[c] for c in CYCLE_COLUMNS], axis=1)
    A["organoids_extension"] = np.unique(t["organoid"])
    ext = {name: by_organoid(t, t["condition"] == codes[name])[1] for name in ("none", "random", "pairs", "adaptive")}
    rows = []
    for a, b in (("random", "none"), ("pairs", "none"), ("adaptive", "none"), ("adaptive", "pairs"), ("adaptive", "random"),
                 ("random", "pairs")):
        cells = []
        for label, diff in (("First", per_organoid[a]-per_organoid[b]), ("New", ext[a]-ext[b]),
                            ("All", np.concatenate([per_organoid[a]-per_organoid[b], ext[a]-ext[b]]))):
            w = stats.wilcoxon(diff)
            key = f"{label}{MACRO[a]}Vs{MACRO[b]}"
            v.add(f"ExtDiff{key}", fixed(diff.mean(), 2))
            v.add(f"ExtWins{key}", integer((diff > 0).sum()))
            v.add(f"ExtP{key}", pvalue(w.pvalue))
            cells.append(f"{fixed(diff.mean(), 2)} & {int((diff > 0).sum())}/{len(diff)} & {pvalue(w.pvalue)}")
        rows.append(f"{LABELS[a]} & {LABELS[b]} & "+" & ".join(cells)+" \\\\")
    write(out/"tab_extension.tex", rows)
    for name in ("none", "random", "pairs", "adaptive"):
        A[f"organoid_q90_ext_{name}"] = ext[name]
        both = np.concatenate([per_organoid[name], ext[name]])
        v.add(f"QAll{MACRO[name]}", fixed(both.mean(), 1))
        v.add(f"QNew{MACRO[name]}", fixed(ext[name].mean(), 1))
        v.add(f"QAllMin{MACRO[name]}", fixed(both.min(), 1))
        v.add(f"QAllMax{MACRO[name]}", fixed(both.max(), 1))
    v.add("ExtOrganoids", integer(len(A["organoids_extension"])))
    v.add("AllOrganoids", integer(len(A["organoids_extension"])+len(organoids)))
    v.add("ExtCycles", integer(len(t["q90"])))
    v.add("ExtRounds", integer(len(np.unique(t["cycle"]))/4))
    v.add("EpisodesAll", integer(len(cycled["length"])+len(adaptive["length"])+len(pairs["length"])+len(noplast["length"])+ext_episodes
                                 + sum(T[n]["episodes"].sum() for n in ("cont_adaptive_rep", "cont_pairs_rep", "always"))))
    v.add("CyclesAll", integer(sum(len(T[n]["q90"]) for n in T)+len(t["q90"])))

    # ---------------------------------------------------------------- time courses
    edges = np.arange(0, cfg["cycle_sec"]-179, 180.)
    A["course_edges_sec"] = edges
    for name, log in (("cycled", cycled), ("cont_adaptive", adaptive), ("cont_pairs", pairs)):
        course = time_course(log, cfg, edges)
        A[f"course_{name}"] = np.stack([course[c] for c in sorted(course)])
        A[f"course_{name}_conditions"] = np.array(sorted(course))
    course = time_course(cycled, cfg, edges)
    for name in ("none", "random", "pairs", "adaptive"):
        v.add(f"CourseFirst{MACRO[name]}", fixed(course[codes[name]][0], 1))
        v.add(f"CourseLast{MACRO[name]}", fixed(course[codes[name]][-1], 1))
    # across cycles: none by round, continuous runs by cycle
    t = T["cycled"]
    for name in ("none", "random", "pairs", "adaptive"):
        s = t["condition"] == codes[name]
        cyc = np.unique(t["cycle"][s])
        A[f"rounds_{name}"] = np.array([t["q90"][s & (t["cycle"] == c)].mean() for c in cyc])
    for name in ("cont_adaptive", "cont_pairs"):
        t = T[name]
        cyc = np.unique(t["cycle"])
        A[f"rounds_{name}"] = np.array([t["q90"][t["cycle"] == c].mean() for c in cyc])
        A[f"rounds_{name}_first"] = np.array([t["first_third"][t["cycle"] == c].mean() for c in cyc])
    v.add("ContAdaptiveFirstCycle", fixed(A["rounds_cont_adaptive"][0], 1))
    v.add("ContAdaptiveLastCycles", fixed(A["rounds_cont_adaptive"][-4:].mean(), 1))
    v.add("ContPairsFirstCycle", fixed(A["rounds_cont_pairs"][0], 1))
    v.add("ContPairsLastCycles", fixed(A["rounds_cont_pairs"][-4:].mean(), 1))
    v.add("AdaptiveFirstRound", fixed(A["rounds_adaptive"][0], 1))
    v.add("AdaptiveLastRound", fixed(A["rounds_adaptive"][-1], 1))
    v.add("NoneFirstRound", fixed(A["rounds_none"][0], 1))
    v.add("NoneLastRound", fixed(A["rounds_none"][-1], 1))
    # start of a cycle after a rest: first three minutes of adaptive cycles, first cycle against later cycles
    start = adaptive["start_window"]*sec
    early = start < 180
    v.add("ContAdaptiveEarlyFirst", fixed(adaptive["length"][early & (adaptive["cycle"] == 0)].mean()*sec, 1))
    v.add("ContAdaptiveEarlyLater", fixed(adaptive["length"][early & (adaptive["cycle"] >= 6)].mean()*sec, 1))
    late = start >= 540
    v.add("ContAdaptiveLateFirst", fixed(adaptive["length"][late & (adaptive["cycle"] == 0)].mean()*sec, 1))
    v.add("ContAdaptiveLateLater", fixed(adaptive["length"][late & (adaptive["cycle"] >= 6)].mean()*sec, 1))

    # ---------------------------------------------------------------- what the values learn
    pattern_parts = {meta["part"]: arrays for arrays, meta in parts(args.results, sets["patterns"])}
    P = cfg["training_pool_size"]*(cfg["training_pool_size"]-1)
    effect, predicted, share, value, rho = [], [], [], [], []
    for o in organoids:
        arrays = pattern_parts[int(o)]
        m = arrays["multipliers"][:, :2]
        mean = np.array([m[arrays["pattern"] == i].mean(axis=0) for i in range(P)])
        pred = bilinear(grid, tables["mean"], mean[:, 0], mean[:, 1])
        s = adaptive["organoid"] == o
        delivered = adaptive["pattern"][s]
        counts = np.bincount(delivered[delivered >= 0], minlength=P)
        extra = adaptive_extra[int(o)]["arrays"]
        rows_v, values = extra["value_rows"], extra["values"]
        last = np.array([values[np.flatnonzero(rows_v[:, 0] == b)[-1]] for b in np.unique(rows_v[:, 0])])
        effect.append(mean); predicted.append(pred); share.append(counts/counts.sum()); value.append(last.mean(axis=0))
        rho.append(stats.spearmanr(pred, counts).statistic)
    effect, predicted, share, value, rho = map(np.array, (effect, predicted, share, value, rho))
    A.update(pattern_effect=effect, pattern_predicted=predicted, pattern_share=share, pattern_value=value, pattern_spearman=rho)
    v.add("SpearmanMedian", fixed(np.median(rho), 2))
    v.add("SpearmanMin", fixed(rho.min(), 2))
    v.add("SpearmanMax", fixed(rho.max(), 2))
    v.add("SpearmanPositive", integer((rho > 0).sum()))
    top = np.argsort(-predicted, axis=1)[:, :P//10]                      # the best tenth of the pairs of each organoid
    top_share = np.take_along_axis(share, top, axis=1).sum(axis=1)
    A["pattern_top_share"] = top_share
    v.add("TopTenthShare", fixed(100*top_share.mean(), 0))
    v.add("TopTenthShareMin", fixed(100*top_share.min(), 0))
    v.add("TopTenthShareMax", fixed(100*top_share.max(), 0))
    v.add("TopTenthCount", integer(P//10))
    # the same share by cycle, for the first set and for the replicate
    replicate, _ = load_runs(args.results, sets["adaptive_rep"])
    by_cycle_share = []
    for log in (adaptive, replicate):
        cyc = np.unique(log["cycle"])
        share_c = np.zeros((len(organoids), len(cyc)))
        for k, o in enumerate(organoids):
            is_top = np.zeros(P, bool)
            is_top[top[k]] = True
            for c in cyc:
                d = log["pattern"][(log["organoid"] == o) & (log["cycle"] == c)]
                d = d[d >= 0]
                share_c[k, int(c)] = is_top[d].mean()
        by_cycle_share.append(share_c)
    del replicate
    A["pattern_top_share_by_cycle"] = np.stack(by_cycle_share)             # set, organoid, cycle
    mean_share = 100*A["pattern_top_share_by_cycle"].mean(axis=(0, 1))
    v.add("TopShareCycleOne", fixed(mean_share[0], 1))
    v.add("TopShareCycleTwo", fixed(mean_share[1], 1))
    v.add("TopSharePeak", fixed(mean_share[3:8].mean(), 1))
    v.add("TopShareEnd", fixed(mean_share[8:].mean(), 1))
    v.add("TopShareEqual", fixed(100*(P//10)/P, 1))
    # state of the values at the end of each cycle: never updated (still at the start value), at the floor, above the start
    cyc = np.unique(adaptive["cycle"]).astype(int)
    state = np.zeros((3, len(cyc)))
    for o in organoids:
        extra = adaptive_extra[int(o)]["arrays"]
        rows_v, values = extra["value_rows"], extra["values"]
        for c in cyc:
            in_cycle = rows_v[:, 1] == c
            copies = np.unique(rows_v[in_cycle, 0])
            last = np.array([values[np.flatnonzero(in_cycle & (rows_v[:, 0] == b))[-1]] for b in copies])
            state[0, c] += (last == cfg["value_start"]).mean()/len(organoids)
            state[1, c] += (last <= cfg["value_floor"]+1e-6).mean()/len(organoids)
            state[2, c] += (last > cfg["value_start"]).mean()/len(organoids)
    A["value_state_by_cycle"] = state
    write(out/"tab_values.tex", ["never updated & "+" & ".join(fixed(100*x, 0) for x in state[0])+" \\\\",
                                "at the floor & "+" & ".join(fixed(100*x, 0) for x in state[1])+" \\\\",
                                "above the start value & "+" & ".join(fixed(100*x, 1) for x in state[2])+" \\\\"])
    v.add("UntouchedCycleOne", fixed(100*state[0, 0], 0))
    v.add("UntouchedCycleFour", fixed(100*state[0, 3], 0))
    v.add("UntouchedCycleEight", fixed(100*state[0, 7], 0))
    v.add("UntouchedCycleTwelve", fixed(100*state[0, -1], 0))
    v.add("FloorCycleTwelve", fixed(100*state[1, -1], 0))
    v.add("ElevatedCycleTwelve", fixed(100*state[2, -1], 1))
    v.add("BetweenCycleTwelve", fixed(100*(1-state[:, -1].sum()), 0))
    write(out/"tab_topshare.tex", ["cycle & "+" & ".join(str(c+1) for c in range(len(mean_share)))+" \\\\", "\\midrule",
                                  "first set & "+" & ".join(fixed(x, 1) for x in 100*A["pattern_top_share_by_cycle"][0].mean(axis=0))+" \\\\",
                                  "replicate & "+" & ".join(fixed(x, 1) for x in 100*A["pattern_top_share_by_cycle"][1].mean(axis=0))+" \\\\"])
    good = (predicted > tables["mean"][centre, centre]*1.2)
    A["pattern_good_count"] = good.sum(axis=1)
    v.add("GoodPairsMedian", fixed(np.median(good.sum(axis=1)), 0))
    v.add("GoodPairsMin", integer(good.sum(axis=1).min()))
    v.add("GoodPairsMax", integer(good.sum(axis=1).max()))
    gain_adaptive = per_organoid["cont_adaptive"]-per_organoid["none"]
    A["organoid_best_predicted"] = predicted.max(axis=1)
    r = stats.spearmanr(predicted.max(axis=1), gain_adaptive)
    v.add("BestPairVsGainRho", fixed(r.statistic, 2))
    v.add("BestPairVsGainP", pvalue(r.pvalue))

    # ---------------------------------------------------------------- control policy
    edges_deg = np.linspace(-cfg["theta_max_deg"], cfg["theta_max_deg"], 17)
    force, count = policy(cycled_extra, cfg, edges_deg)
    A["policy_edges_deg"] = edges_deg
    A["policy_conditions"] = np.array(sorted(force))
    A["policy_force"] = np.stack([force[c] for c in sorted(force)])
    A["policy_count"] = np.stack([count[c] for c in sorted(force)])
    # the organoid without plasticity, its four conditions pooled
    for part in noplast_extra.values():
        part["arrays"]["cycle_condition"] = np.zeros_like(part["arrays"]["cycle_condition"])
    force_fixed, count_fixed = policy(noplast_extra, cfg, edges_deg)
    A["policy_force_fixed"], A["policy_count_fixed"] = force_fixed[0], count_fixed[0]
    centres_fixed = (edges_deg[:-1]+edges_deg[1:])/2
    v.add("PolicyGainFixed", fixed(np.rad2deg(np.polyfit(centres_fixed[np.abs(centres_fixed) < 6],
                                                         force_fixed[0][np.abs(centres_fixed) < 6], 1)[0]), 1))
    action_fixed = np.concatenate([np.abs(part["arrays"]["trace"][:, 5]) for part in noplast_extra.values()])/cfg["force_max_N"]
    v.add("FixedActionMedian", fixed(np.median(action_fixed), 2))
    v.add("FixedActionUpper", fixed(np.percentile(action_fixed, 75), 2))
    v.add("FixedSaturatedPercent", fixed(100*(action_fixed >= 1-1e-9).mean(), 1))
    centres = (edges_deg[:-1]+edges_deg[1:])/2
    inner = np.abs(centres) < 6
    for c in sorted(force):
        slope = np.polyfit(centres[inner], force[c][inner], 1)[0]
        v.add(f"PolicySlope{MACRO[NAMES[c]]}", fixed(slope, 2))
        v.add(f"PolicyGain{MACRO[NAMES[c]]}", fixed(np.rad2deg(slope), 1))
    v.add("CriticalGain", fixed(cfg["gravity"]*(cfg["mass_cart_kg"]+cfg["mass_pole_kg"]), 1))
    A["critical_gain"] = np.array(cfg["gravity"]*(cfg["mass_cart_kg"]+cfg["mass_pole_kg"]))
    kappa_plant = cfg["gravity"]/(cfg["half_length_m"]*(4/3-cfg["mass_pole_kg"]/(cfg["mass_cart_kg"]+cfg["mass_pole_kg"])))
    v.add("OmegaPlantSq", fixed(kappa_plant, 1))

    # ---------------------------------------------------------------- paper reference
    reference = read_json(Path(args.results)/"zenodo"/"reference.json")
    deposit = reference["cartpole"]
    v.add("PaperActionMedian", fixed(deposit["none"]["abs_action"]["p50"], 2))
    v.add("PaperActionQuarter", fixed(deposit["none"]["abs_action"]["p25"], 2))
    v.add("PaperActionUpper", fixed(deposit["none"]["abs_action"]["p75"], 2))
    v.add("PaperCountMean", fixed(deposit["none"]["motor_count_per_step"]["mean"], 1))
    # the same for the traced experiments of the cycled set (copy 0 of every organoid), condition none
    action = []
    for part in cycled_extra.values():
        trace, order = part["arrays"]["trace"], part["arrays"]["cycle_condition"]
        action.append(np.abs(trace[order[trace[:, 0].astype(int)] == codes["none"], 5])/cfg["force_max_N"])
    action = np.concatenate(action)
    v.add("OurActionMedian", fixed(np.median(action), 2))
    v.add("OurActionUpper", fixed(np.percentile(action, 75), 2))
    v.add("OurSaturatedPercent", fixed(100*(action >= 1-1e-9).mean(), 1))
    for name, key in (("None", "none"), ("Random", "random"), ("Adaptive", "rl")):
        top, episode = deposit[key]["top_decile"], deposit[key]["episode_reward"]
        v.add(f"PaperRuns{name}", integer(deposit[key]["runs"]))
        v.add(f"PaperQSteps{name}", fixed(top["p50"], 0))
        v.add(f"PaperEpisodeSteps{name}", fixed(episode["p50"], 0))
        v.add(f"PaperQ{name}", fixed(top["p50"]*sec, 1))
        v.add(f"PaperQMean{name}", fixed(top["mean"]*sec, 1))
        v.add(f"PaperEpisode{name}", fixed(episode["p50"]*sec, 1))
        v.add(f"PaperEpisodeMean{name}", fixed(episode["mean"]*sec, 1))
        v.add(f"PaperRatio{name}", fixed(top["p50"]/deposit["none"]["top_decile"]["p50"], 2))
        v.add(f"PaperRatioMean{name}", fixed(top["mean"]/deposit["none"]["top_decile"]["mean"], 2))
    q_none = group["none"][0]["q90"][group["none"][1]]
    for name, key in (("None", "none"), ("Random", "random"), ("Pairs", "pairs"), ("Adaptive", "adaptive")):
        q = group[key][0]["q90"][group[key][1]]
        v.add(f"OurRatio{name}", fixed(np.median(q)/np.median(q_none), 2))
        v.add(f"OurRatioMean{name}", fixed(q.mean()/q_none.mean(), 2))
    A["paper_proficient_percent"] = np.array([2.3, 4.5, 23.1, 46.4])      # null, random, adaptive, continuous adaptive (Fig. 6B)

    # ---------------------------------------------------------------- showcase experiment: the median organoid
    gain_cycled = per_organoid["adaptive"]-per_organoid["none"]
    median_organoid = int(organoids[np.argsort(gain_cycled)[len(organoids)//2]])
    best_organoid = int(organoids[np.argmax(gain_adaptive)])
    v.add("ShowOrganoid", integer(median_organoid))
    v.add("BestOrganoid", integer(best_organoid))
    A["show_organoid"] = np.array(median_organoid)
    A["best_organoid"] = np.array(best_organoid)

    budget = Path(args.results)/"slurm"/"budget.txt"
    if budget.exists():
        total = float(budget.read_text().strip().splitlines()[-1].split()[1])
        v.add("NodeHours", fixed(total, 2))
        v.add("Budget", fixed(cfg["budget_node_hours"], 0))
        v.add("Jobs", integer(len(budget.read_text().strip().splitlines())-1))
    meta = dict(provenance(cfg, record), kind="training summary", unit="time balanced in seconds", columns=list(CYCLE_COLUMNS), groups=list(GROUPS),
                sets=sets, zenodo_cartpole=reference.get("cartpole"))
    target = out/"summary_rl.npz"
    if target.exists():
        k = 1
        while (out/f"summary_rl.superseded{k}.npz").exists():
            k += 1
        target.rename(out/f"summary_rl.superseded{k}.npz")
    save(target, A, meta)
    print("wrote", target)
    v.write(out/"values.tex")


if __name__ == "__main__":
    main()
