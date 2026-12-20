#!/usr/bin/env python
"""Figures of the training report.  Reads RES/report/summary_rl.npz and the episode logs; computes nothing new.

    python figures_rl_v5.py --results RES

Writes PDF and PNG files into RES/report/figures.  Episode lengths are shown as
time balanced in seconds.  A condition keeps its colour in every figure.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from io_v5 import load, load_settings
from summarize_rl_v5 import CYCLE_COLUMNS, NAMES, load_runs

DEFAULT = Path(__file__).with_name("settings_rl_P006640_w0_r1.json")
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
# no training = the neutral reference; the three kinds of training pattern take the categorical slots in fixed order
COLOR = {"none": "#666666", "random": "#257de0", "pairs": "#f47230", "adaptive": "#00b894",
         "cont_pairs": "#f47230", "cont_adaptive": "#00b894"}
LABEL = {"none": "none", "random": "random (5 units)", "pairs": "random pairs", "adaptive": "adaptive",
         "cont_pairs": "random pairs, continuous", "cont_adaptive": "adaptive, continuous"}
TICK = {"none": "none", "random": "random\n(5 units)", "pairs": "random\npairs", "adaptive": "adaptive",
        "cont_pairs": "random pairs,\ncontinuous", "cont_adaptive": "adaptive,\ncontinuous"}
ORDER = ("none", "random", "pairs", "adaptive")
GROUPS = ("none", "random", "pairs", "adaptive", "cont_pairs", "cont_adaptive")
CODE = {name: code for code, name in NAMES.items()}
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#eef5fe", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": AXIS, "axes.linewidth": .8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "grid.linestyle": "-", "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2., "lines.solid_capstyle": "round",
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "figure.dpi": 150, "savefig.dpi": 200, "pdf.fonttype": 42})


def finish(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(out/(name+suffix), bbox_inches="tight")
    plt.close(fig)
    print("wrote", out/(name+".pdf"))


def reference_line(ax, value, text, end="right", below=False):
    """Dashed horizontal line in the secondary ink that ends in its name and number."""
    ax.axhline(value, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1.5)
    left = end == "left"
    ax.annotate(text, xy=(0 if left else 1, value), xycoords=("axes fraction", "data"),
                xytext=(3 if left else -3, -3 if below else 3), textcoords="offset points",
                ha="left" if left else "right", va="top" if below else "bottom", color=INK2, fontsize=7.5)


def trailing_mean(x, n=5):
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.))
    k = np.arange(1, len(x)+1)
    lo = np.maximum(k-n, 0)
    return (c[k]-c[lo])/(k-lo)


def one_experiment(log, organoid, copy=0):
    s = (log["organoid"] == organoid) & (log["copy"] == copy)
    return {k: v[s] for k, v in log.items()}


def fig_gainmap(S, out):
    grid, table = S["gain_grid"], S["gain_mean"]
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    im = ax.imshow(table, origin="lower", cmap=SEQUENTIAL, aspect="equal")
    ax.grid(False)
    ax.set_xticks(range(len(grid)), [f"{g:.1f}" for g in grid])
    ax.set_yticks(range(len(grid)), [f"{g:.1f}" for g in grid])
    dark = table.min()+0.55*(table.max()-table.min())
    for i in range(len(grid)):
        for j in range(len(grid)):
            ax.text(j, i, f"{table[i, j]:.1f}", ha="center", va="center", fontsize=7.5,
                    color="#ffffff" if table[i, j] > dark else INK)
    c = int(np.argmin(np.abs(grid-1)))
    ax.add_patch(plt.Rectangle((c-.5, c-.5), 1, 1, fill=False, ec=INK, lw=1.6))
    ax.set_xlabel("multiplier $m_2$ of encoder $a_2$")
    ax.set_ylabel("multiplier $m_1$ of encoder $a_1$")
    ax.set_title("Mean time balanced (s) at fixed multipliers; box: untrained", pad=8)
    bar = fig.colorbar(im, ax=ax, fraction=.046, pad=.03)
    bar.outline.set_visible(False)
    bar.ax.tick_params(size=0)
    finish(fig, out, "fig_gainmap")


def fig_experiment(log, organoid, cfg, out):
    """One cycled experiment: every episode and the trailing mean, and the mean per condition (paper Fig. 4C, D)."""
    sec = cfg["read_window_ms"]/1000.
    e = one_experiment(log, organoid)
    pitch = (cfg["cycle_sec"]+cfg["rest_sec"])/3600.
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10., 3.4), gridspec_kw=dict(width_ratios=[4.6, 1], wspace=.12), sharey=True)
    for c in np.unique(e["cycle"]):
        s = e["cycle"] == c
        name = NAMES[int(e["condition"][s][0])]
        t = c*pitch+e["start_window"][s]*sec/3600.
        y = e["length"][s]*sec
        ax.scatter(t, y, s=7, color=COLOR[name], alpha=.3, lw=0, zorder=2)
        ax.plot(t, trailing_mean(y), color=COLOR[name], lw=1.6, zorder=3)
    for name in ("none", "random", "pairs", "adaptive"):
        ax.plot([], [], color=COLOR[name], lw=2, label=LABEL[name])
    ax.legend(loc="upper left", ncol=4, handlelength=1.4, columnspacing=1.2, bbox_to_anchor=(0, 1.0))
    ax.set_xlabel(f"time since the start of the experiment (h); every cycle lasts {cfg['cycle_sec']/60:.0f} min and is followed by a rest")
    ax.set_ylabel("time balanced (s)")
    ax.set_title(f"One experiment, conditions alternating (organoid {organoid}, copy 0)")
    ax.set_xlim(-.3, (e["cycle"].max()+1)*pitch-.3)
    top = np.percentile(e["length"]*sec, 99.7)*1.25
    ax.set_ylim(0, top)
    for k, name in enumerate(("none", "random", "pairs", "adaptive")):
        y = e["length"][e["condition"] == CODE[name]]*sec
        lo, hi = np.percentile(y, [25, 75])
        bx.plot([k, k], [lo, hi], color=COLOR[name], lw=5, alpha=.35, solid_capstyle="butt")
        bx.scatter([k], [y.mean()], s=46, color=COLOR[name], zorder=3, edgecolor=SURFACE, lw=1.2)
        bx.annotate(f"{y.mean():.1f}", (k, hi), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
    bx.set_xticks(range(4), ["none", "random", "pairs", "adaptive"], rotation=30, ha="right")
    bx.set_xlim(-.6, 3.6)
    bx.set_title("Mean, quartiles")
    finish(fig, out, "fig_experiment")


def fig_cycles(log, organoid, cfg, out, round_index=2):
    """Single cycles: episodes, trailing mean, deliveries; below, the two encoder multipliers (paper Fig. 4F)."""
    sec = cfg["read_window_ms"]/1000.
    e = one_experiment(log, organoid)
    names = ("none", "random", "pairs", "adaptive")
    fig, axes = plt.subplots(2, 4, figsize=(10., 4.6), sharex=True, sharey="row",
                             gridspec_kw=dict(height_ratios=[1.6, 1], hspace=.16, wspace=.08))
    top = 0
    for k, name in enumerate(names):
        cycles = np.unique(e["cycle"][e["condition"] == CODE[name]])
        s = e["cycle"] == cycles[min(round_index, len(cycles)-1)]
        t = e["end_window"][s]*sec/60.
        y = e["length"][s]*sec
        top = max(top, y.max())
        ax, bx = axes[0, k], axes[1, k]
        ax.scatter(t, y, s=14, color=COLOR[name], alpha=.55, lw=0, zorder=2)
        ax.plot(t, trailing_mean(y), color=COLOR[name], lw=2, zorder=3)
        given = e["pattern"][s] != -1
        ax.plot(t[given], np.zeros(given.sum()), ls="", marker="|", ms=7, mew=1., color=INK, zorder=4, clip_on=False)
        ax.set_title(LABEL[name])
        ax.annotate(f"{int(given.sum())} of {len(y)} episodes\nfollowed by a pattern" if given.any() else "no pattern",
                    xy=(.98, .97), xycoords="axes fraction", ha="right", va="top", fontsize=7.5, color=INK2)
        bx.plot(t, e["m1"][s], color=INK, lw=1.6)
        bx.plot(t, e["m2"][s], color=INK2, lw=1.6, ls=(0, (4, 2)))
        bx.axhline(1, color=AXIS, lw=.8, zorder=1)
        bx.set_xlabel("time in the cycle (min)")
    axes[0, 0].set_ylabel("time balanced (s)")
    axes[0, 0].set_ylim(0, top*1.3)
    axes[1, 0].set_ylabel("multiplier at episode end")
    axes[1, 0].set_ylim(0, 2)
    axes[1, 0].plot([], [], color=INK, lw=1.6, label="$m_1$ (encoder $a_1$)")
    axes[1, 0].plot([], [], color=INK2, lw=1.6, ls=(0, (4, 2)), label="$m_2$ (encoder $a_2$)")
    axes[1, 0].legend(loc="lower left", ncol=2, handlelength=2.2, columnspacing=1., bbox_to_anchor=(0, .96), borderaxespad=0)
    fig.suptitle(f"Four consecutive cycles of one experiment (organoid {organoid}); line: mean of the last five episodes; "
                 "ticks on the axis: pattern delivered", x=.125, ha="left", fontsize=9, color=INK2, y=.985)
    finish(fig, out, "fig_cycles")


def fig_continuous(S, log, extras, organoid, cfg, out, copy=0):
    """Continuous adaptive training of one experiment and the probabilities of its patterns (paper Fig. 5A, C)."""
    sec = cfg["read_window_ms"]/1000.
    e = one_experiment(log, organoid, copy)
    index = list(S["organoids"]).index(organoid)
    predicted = S["pattern_predicted"][index]
    order = np.argsort(-predicted)
    arrays = extras[organoid]["arrays"]
    rows = arrays["value_rows"]
    mine = rows[:, 0] == copy
    values = arrays["values"][mine]
    prob = values/values.sum(axis=1, keepdims=True)
    n = len(e["length"])
    assert len(prob) == n
    x = np.arange(n)
    fig = plt.figure(figsize=(10., 6.4))
    grid = fig.add_gridspec(2, 2, width_ratios=[12, 1.5], height_ratios=[1, 1.7], hspace=.14, wspace=.03)
    ax = fig.add_subplot(grid[0, 0])
    bx = fig.add_subplot(grid[1, 0], sharex=ax)
    cx = fig.add_subplot(grid[1, 1], sharey=bx)
    y = e["length"]*sec
    ax.scatter(x, y, s=7, color=COLOR["adaptive"], alpha=.35, lw=0, zorder=2)
    bounds = np.flatnonzero(np.diff(e["cycle"]))+1
    for a, b in zip(np.r_[0, bounds], np.r_[bounds, n]):
        ax.plot(x[a:b], trailing_mean(y[a:b]), color=COLOR["adaptive"], lw=1.6, zorder=3)
        q = np.percentile(y[a:b], 90)
        ax.plot([a, b-1], [q, q], color=INK, lw=1.4, zorder=4)
    ax.plot([], [], color=INK, lw=1.4, label="90% quantile of the cycle")
    ax.plot([], [], color=COLOR["adaptive"], lw=1.6, label="mean of the last five episodes")
    ax.axhline(float(S["threshold"]), color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1.5)
    ax.plot([], [], color=INK2, lw=1.2, ls=(0, (6, 4)), label=f"random controller + 3 sd: {float(S['threshold']):.1f} s")
    ax.legend(loc="upper left", ncol=3, handlelength=1.8, columnspacing=1.2)
    for b in bounds:
        ax.axvline(b-.5, color=AXIS, lw=.8, zorder=1)
        bx.axvline(b-.5, color=SURFACE, lw=.8, zorder=3)
    ax.set_ylabel("time balanced (s)")
    ax.set_ylim(0, max(np.percentile(y, 99.7)*1.3, float(S["threshold"])*1.6))
    ax.set_title(f"Adaptive training in every cycle (organoid {organoid}, copy {copy}); vertical lines: {cfg['rest_sec']/60:.0f}-min rests")
    plt.setp(ax.get_xticklabels(), visible=False)
    im = bx.imshow(prob[:, order].T, aspect="auto", cmap=SEQUENTIAL, interpolation="nearest", origin="upper",
                   extent=(-.5, n-.5, len(order)-.5, -.5), vmin=0, vmax=np.percentile(prob, 99.8))
    bx.grid(False)
    given = e["pattern"] >= 0
    rank = np.empty(len(order), int)
    rank[order] = np.arange(len(order))
    bx.scatter(x[given], rank[e["pattern"][given]], s=5, color=INK, lw=0, zorder=4)
    bx.set_xlabel("episode of the experiment")
    bx.set_ylabel("ordered pair of training units,\nsorted by the predicted effect of one delivery")
    bx.set_xlim(-.5, n-.5)
    inset = bx.inset_axes([.012, -.3, .2, .045])
    bar = fig.colorbar(im, cax=inset, orientation="horizontal")
    bar.outline.set_visible(False)
    inset.tick_params(size=0, labelsize=7)
    inset.set_title("probability of selection; dots: deliveries", fontsize=7.5, loc="left", color=INK2, fontweight="normal", pad=3)
    cx.barh(np.arange(len(order)), predicted[order], height=.8, color=AXIS)
    cx.axvline(S["gain_mean"][len(S["gain_grid"])//2, len(S["gain_grid"])//2], color=INK2, lw=1., ls=(0, (4, 3)))
    cx.set_xlabel("predicted (s)")
    cx.grid(axis="y", visible=False)
    plt.setp(cx.get_yticklabels(), visible=False)
    finish(fig, out, "fig_continuous")


def cycle_q90(S):
    col = {name: i for i, name in enumerate(CYCLE_COLUMNS)}
    cyc = S["cycles_cycled"]
    q = {name: cyc[cyc[:, col["condition"]] == CODE[name], col["q90"]] for name in ORDER}
    q["cont_pairs"] = S["cycles_cont_pairs"][:, col["q90"]]
    q["cont_adaptive"] = S["cycles_cont_adaptive"][:, col["q90"]]
    q["fixed"] = S["cycles_noplast"][:, col["q90"]]
    return q


def fig_conditions(S, out):
    """Cycle Q90 by condition (paper Fig. 6A)."""
    q = cycle_q90(S)
    names = ("fixed",)+GROUPS
    color = dict(COLOR, fixed=AXIS)
    tick = dict(TICK, fixed="no plasticity\n(all conditions)")
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    for k, name in enumerate(names):
        v = q[name]
        p5, p25, p50, p75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
        ax.plot([k, k], [p5, p95], color=color[name], lw=1.4, zorder=2)
        ax.add_patch(plt.Rectangle((k-.3, p25), .6, p75-p25, fc=color[name], ec="none", alpha=.4, zorder=3))
        ax.plot([k-.3, k+.3], [p50, p50], color=color[name], lw=2.2, zorder=4, solid_capstyle="butt")
        ax.scatter([k], [v.mean()], s=30, color=SURFACE, edgecolor=INK, lw=1.1, zorder=5)
        ax.annotate(f"{v.mean():.1f}", (k+.33, v.mean()), xytext=(2, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)
        ax.annotate(f"n = {len(v):,}", (k, 0), xycoords=("data", "axes fraction"), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=7, color=INK2)
    top = max(np.percentile(q[name], 95) for name in names)
    for key, text, dash in (("threshold", "random controller + 3 sd", (0, (6, 4))),
                            ("threshold_fixed", "organoid without plasticity + 3 sd", (0, (2, 2)))):
        ax.axhline(float(S[key]), color=INK2, lw=1.2, ls=dash, zorder=1.5)
        ax.plot([], [], color=INK2, lw=1.2, ls=dash, label=f"{text}: {float(S[key]):.1f} s")
    ax.legend(loc="upper left", ncol=2, handlelength=2.2, columnspacing=1.6)
    ax.set_ylim(None, top*1.14)
    ax.set_xticks(range(len(names)), [tick[g] for g in names], fontsize=7.5)
    ax.set_xlim(-.6, len(names)-.3)
    ax.set_ylabel("90% quantile of time balanced\nin a cycle (s)")
    ax.set_title("Performance of a cycle (box: quartiles; line: 5–95%; circle: mean)")
    ax.grid(axis="x", visible=False)
    finish(fig, out, "fig_conditions")


def fig_proficient(S, out):
    """Percentage of proficient cycles for two thresholds (paper Fig. 6B)."""
    q = cycle_q90(S)
    fig, axes = plt.subplots(1, 2, figsize=(10., 3.), gridspec_kw=dict(wspace=.08), sharey=True)
    paper = dict(zip(("none", "random", "adaptive", "cont_adaptive"), S["paper_proficient_percent"]))
    rows = np.arange(len(GROUPS))[::-1]
    for ax, key, title in ((axes[0], "threshold", "Above the random controller + 3 sd"),
                           (axes[1], "threshold_fixed", "Above the organoid without plasticity + 3 sd")):
        threshold = float(S[key])
        percent = [100*(q[name] > threshold).mean() for name in GROUPS]
        ax.barh(rows, percent, height=.62, color=[COLOR[g] for g in GROUPS])
        for y, value, name in zip(rows, percent, GROUPS):
            at = value
            ax.annotate(f"{value:.1f}%", (at, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
        ax.set_title(f"{title} ({threshold:.1f} s)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("cycles above the threshold (%)")
    axes[0].set_yticks(rows, [LABEL[g] for g in GROUPS], fontsize=8)
    for y, name in zip(rows, GROUPS):
        if name in paper:                                       # the paper's threshold is the one of the left panel
            axes[0].plot([paper[name]]*2, [y-.31, y+.31], color=SURFACE, lw=1.6, zorder=5, solid_capstyle="butt")
            axes[0].annotate(f"Robbins et al.: {paper[name]:.1f}%", (paper[name], y), xytext=(5, 0), textcoords="offset points",
                             va="center", fontsize=7.5, color=SURFACE, zorder=6)
    finish(fig, out, "fig_proficient")


def fig_organoids(S, out):
    """Mean cycle Q90 of every organoid (draw of the plasticity vectors) by condition."""
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    table = np.stack([S[f"organoid_q90_{g}"] for g in GROUPS], axis=1)
    for row in table:
        ax.plot(range(len(GROUPS)), row, color=AXIS, lw=1., zorder=2)
    for k, g in enumerate(GROUPS):
        ax.scatter(np.full(len(table), k), table[:, k], s=20, color=COLOR[g], alpha=.6, lw=0, zorder=3)
        ax.plot([k-.25, k+.25], [table[:, k].mean()]*2, color=COLOR[g], lw=3, zorder=4, solid_capstyle="butt")
        ax.annotate(f"{table[:, k].mean():.1f}", (k+.27, table[:, k].mean()), xytext=(2, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=INK)
    reference_line(ax, float(S["threshold"]), f"random controller + 3 sd: {float(S['threshold']):.1f} s", below=True)
    ax.set_xticks(range(len(GROUPS)), [TICK[g] for g in GROUPS], fontsize=7.5)
    ax.set_xlim(-.5, len(GROUPS)-.3)
    ax.set_ylabel("mean 90% quantile per cycle (s)")
    ax.set_title(f"The {len(table)} synthetic organoids (one line each; bar: mean)")
    ax.grid(axis="x", visible=False)
    finish(fig, out, "fig_organoids")


def fig_values(S, organoid, out):
    """Does the selection find the pairs that help?  Deliveries against the predicted effect of a pair."""
    index = list(S["organoids"]).index(organoid)
    predicted, share = S["pattern_predicted"], 100*S["pattern_share"]
    P = predicted.shape[1]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10., 3.7), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=.24))
    ax.scatter(predicted[index], share[index], s=26, color=COLOR["adaptive"], alpha=.75, edgecolor=SURFACE, lw=.6, zorder=3)
    reference_line(ax, 100/P, f"equal shares: {100/P:.1f}%")
    c = len(S["gain_grid"])//2
    ax.axvline(S["gain_mean"][c, c], color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1.5)
    ax.annotate("untrained", (S["gain_mean"][c, c], 1), xycoords=("data", "axes fraction"), xytext=(-4, -3),
                textcoords="offset points", ha="right", va="top", fontsize=7.5, color=INK2)
    ax.set_xlabel("time balanced predicted from the multipliers after one delivery of the pair (s)")
    ax.set_ylabel("share of all deliveries (%)")
    ax.set_title(f"Organoid {organoid}: its {P} ordered pairs")
    ax.set_ylim(0, None)
    rho = S["pattern_spearman"]
    order = np.argsort(rho)
    bx.barh(range(len(rho)), rho[order], height=.62, color=COLOR["adaptive"])
    bx.set_yticks(range(len(rho)), [str(int(o)) for o in S["organoids"][order]])
    bx.axvline(0, color=AXIS, lw=.8)
    for k, i in enumerate(order):
        bx.annotate(f"{rho[i]:.2f}", (max(rho[i], 0), k), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)
    bx.set_xlabel("rank correlation of deliveries with the predicted effect")
    bx.set_ylabel("organoid")
    bx.set_title("All organoids")
    bx.grid(axis="y", visible=False)
    bx.tick_params(axis="y", labelsize=7.5)
    bx.set_xlim(min(rho.min()*1.2, -.05), max(rho.max()*1.25, .1))
    finish(fig, out, "fig_values")


def fig_course(S, cfg, out):
    """Within a cycle and across cycles: does the improvement build up, and does it survive the rest?"""
    edges = S["course_edges_sec"]/60.
    centres = (edges[:-1]+edges[1:])/2
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10., 3.6), gridspec_kw=dict(wspace=.2))
    course = {NAMES[int(code)]: row for code, row in zip(S["course_cycled_conditions"], S["course_cycled"])}
    for name in ORDER:
        ax.plot(centres, course[name], color=COLOR[name], marker="o", ms=5, mec=SURFACE, mew=1, label=LABEL[name])
    ax.set_xlabel("time in the cycle at which the episode started (min)")
    ax.set_ylabel("mean time balanced (s)")
    ax.set_title("Within a cycle (alternating conditions)")
    ax.legend(loc="upper left", ncol=2, handlelength=1.6)
    ax.set_xlim(0, edges[-1])
    ax.set_ylim(S["course_cycled"].min()*.92, S["course_cycled"].max()*1.12)
    cycles = np.arange(1, len(S["rounds_cont_adaptive"])+1)
    bx.plot(cycles, S["rounds_cont_adaptive"], color=COLOR["adaptive"], marker="o", ms=5, mec=SURFACE, mew=1, label="adaptive")
    bx.plot(cycles, S["rounds_cont_pairs"], color=COLOR["pairs"], marker="o", ms=5, mec=SURFACE, mew=1, label="random pairs")
    bx.plot(cycles, S["rounds_cont_adaptive_rep"], color=COLOR["adaptive"], lw=1.2, ls=(0, (3, 2)), marker="o", ms=3.5, mec=SURFACE, mew=.6)
    bx.plot(cycles, S["rounds_cont_pairs_rep"], color=COLOR["pairs"], lw=1.2, ls=(0, (3, 2)), marker="o", ms=3.5, mec=SURFACE, mew=.6)
    bx.plot([], [], color=INK2, lw=1.2, ls=(0, (3, 2)), label="replicate")
    reference_line(bx, S["rounds_none"].mean(), f"no training: {S['rounds_none'].mean():.1f} s", below=True)
    bx.set_xlabel(f"cycle of the experiment ({cfg['rest_sec']/60:.0f}-min rest before each but the first)")
    bx.set_ylabel("mean 90% quantile of the cycle (s)")
    bx.set_title("Across cycles (same condition in every cycle)")
    bx.legend(loc="upper left", ncol=3, handlelength=1.8, columnspacing=1.2)
    bx.set_xticks(cycles)
    low = min(S["rounds_cont_adaptive"].min(), S["rounds_cont_pairs"].min(), S["rounds_none"].mean(),
              S["rounds_cont_adaptive_rep"].min(), S["rounds_cont_pairs_rep"].min())
    high = max(S["rounds_cont_adaptive"].max(), S["rounds_cont_pairs"].max(), S["rounds_cont_adaptive_rep"].max())
    bx.set_ylim(low-.25*(high-low)-.3, high+.35*(high-low)+.3)
    finish(fig, out, "fig_course")


def fig_policy(S, out):
    """Mean force against the pole angle by condition (compare paper Fig. 5E)."""
    edges = S["policy_edges_deg"]
    centres = (edges[:-1]+edges[1:])/2
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    rows = {NAMES[int(code)]: (row, count) for code, row, count in zip(S["policy_conditions"], S["policy_force"], S["policy_count"])}
    ok = S["policy_count_fixed"] >= 50
    ax.plot(centres[ok], S["policy_force_fixed"][ok], color=AXIS, marker="o", ms=4.5, mec=SURFACE, mew=.8, label="no plasticity")
    for name in ORDER:
        row, count = rows[name]
        ok = count >= 50
        ax.plot(centres[ok], row[ok], color=COLOR[name], marker="o", ms=4.5, mec=SURFACE, mew=.8, label=LABEL[name])
    critical = float(S["critical_gain"])
    inner = np.array([-8., 8.])
    ax.plot(inner, critical*np.deg2rad(inner), color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1.5,
            label=f"smallest gain that returns the pole: {critical:.1f} N/rad")
    ax.axhline(0, color=AXIS, lw=.8)
    ax.axvline(0, color=AXIS, lw=.8)
    ax.set_xlabel("pole angle at the start of the read window (degrees)")
    ax.set_ylabel("mean force on the cart (N)")
    ax.set_title("Control policy of the organoid")
    ax.legend(loc="upper left", handlelength=1.6)
    finish(fig, out, "fig_policy")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", required=True)
    parser.add_argument("--settings", default=str(DEFAULT))
    args = parser.parse_args()
    cfg, _ = load_settings(args.settings)
    sets = cfg["report_sets"]
    out = Path(args.results)/"report"/"figures"
    S, _ = load(Path(args.results)/"report"/"summary_rl.npz")
    show, best = int(S["show_organoid"]), int(S["best_organoid"])
    fig_gainmap(S, out)
    fig_conditions(S, out)
    fig_proficient(S, out)
    fig_organoids(S, out)
    fig_course(S, cfg, out)
    fig_policy(S, out)
    fig_values(S, best, out)
    cycled, _ = load_runs(args.results, sets["cycled"])
    fig_experiment(cycled, show, cfg, out)
    fig_cycles(cycled, show, cfg, out)
    del cycled
    adaptive, extras = load_runs(args.results, sets["adaptive"])
    fig_continuous(S, adaptive, extras, best, cfg, out)


if __name__ == "__main__":
    main()
