"""Connectivity measures of the stimulate phase and choice of unit roles.

Reads stimulate/scan.npz.  For every scan configuration (input scale chi,
alignment zeta) it computes the measures of Robbins et al. 2026:

  first order   probability of at least one spike within 10 ms of the pulse
  multi order   mean spike count 10 to 200 ms after the pulse, burst trials left out
  burst         population count within 200 ms above median + 3 MAD over all pulses

"Excess" is the first-order probability minus the same quantity in the paired
run without stimulation (identical spontaneous fluctuations).

Configurations.  Encoders A, C and decoders B, D pass the paper's rules if
    excess(A->B) >= high, excess(C->D) >= high,
    excess(A->D) <= low,  excess(C->B) <= low,  excess(A->C) <= low, excess(C->A) <= low,
    burst probability of A and of C <= burst_probability_max.
Encoder pairs are unordered.

Separation.  For the task the decoders are read as a count difference over
200 ms.  G[a, B, D] is the shift of n_B - n_D after a pulse on a, relative to
the run without stimulation, divided by sqrt{(var_a + var_rest)/2 + 0.25}.
A configuration scores min(G[A, B, D], G[C, D, B]), so both directions of the
force are available.  Encoders must satisfy the burst rule and the two
decoders must have spontaneous rates within ``decoder_rate_ratio_max``.
Configurations are ranked on the even repetitions and scored on the odd ones.

    python select_v5.py --results RES [--chi 10 --zeta 0.6]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from io_v5 import load, load_settings, write_json

FLOOR = 0.25


def q(v, p):
    return float(np.percentile(v, p))


def rule_counts(E, burst, encoders, decoders, high, low, burst_max):
    """Number of (A, C, B, D) that pass, and number of encoder pairs with at least one decoder pair."""
    N = len(E)
    enc = np.zeros(N, bool); enc[encoders] = True
    dec = np.zeros(N, bool); dec[decoders] = True
    H = (E >= high) & dec[None, :]
    L = (E <= low)
    nB = H.astype(int)@L.T.astype(int)                    # [A, C]: units driven by A and not by C
    idx = np.arange(N)
    # remove B in {A, C}:  B = A needs H[A, A] and L[C, A];  B = C needs H[A, C] and L[C, C]
    nB = nB-(np.diag(H)[:, None] & L.T).astype(int)-(H & np.diag(L)[None, :]).astype(int)
    nD = nB.T
    ok = enc & (burst <= burst_max)
    valid = ok[:, None] & ok[None, :] & L & L.T & (idx[:, None] < idx[None, :])
    prod = np.where(valid, nB*nD, 0)
    return int(prod.sum()), int((prod > 0).sum())


def separation(count, rest, burst_ok, decoder_ok, train, test, keep=40):
    """Best configurations by the two-sided separation on ``train`` repetitions, scored on ``test``.

    ``count``: [repetition, stimulated unit, recorded unit] spikes within 200 ms of a pulse.
    ``rest``: the same array from the run without stimulation.
    G[a, B, D] is the shift of n_B - n_D caused by a pulse on a, in units of its
    standard deviation.  A configuration scores min(G[A, B, D], G[C, D, B]): a
    pulse on A must favour B and a pulse on C must favour D.
    ``decoder_ok[B, D]`` restricts the decoder pairs.  Returns rows
    (A, C, B, D, score_train, score_test, G_A_test, G_C_test) sorted by score_train.
    """
    N = count.shape[1]

    def shift(reps):
        c = count[reps].astype(float)
        mu = c.mean(axis=0)                                            # [a, j]
        dev = c-mu
        cov = np.einsum("rab,rac->abc", dev, dev)/(len(reps)-1)        # [a, j, j']
        var = np.diagonal(cov, axis1=1, axis2=2)
        vd = var[:, :, None]+var[:, None, :]-2*cov                     # variance of n_B - n_D after a pulse on a
        r = rest[reps].reshape(-1, N).astype(float)                    # every channel of the unstimulated run is a sample
        mu0 = r.mean(axis=0)
        cov0 = np.cov(r.T)
        vd0 = np.diag(cov0)[:, None]+np.diag(cov0)[None, :]-2*cov0
        delta = (mu[:, :, None]-mu[:, None, :])-(mu0[:, None]-mu0[None, :])
        return delta/np.sqrt(0.5*(vd+vd0)+FLOOR)
    G = shift(train)
    GT = np.swapaxes(G, 1, 2)
    rows = []
    bad = ~decoder_ok
    for A in range(N-1):
        if not burst_ok[A]:
            continue
        cs = np.arange(A+1, N)
        d = np.minimum(G[A][None], GT[A+1:])                           # [C, B, D]
        d[:, bad] = -np.inf
        d[~burst_ok[A+1:]] = -np.inf
        d[:, A, :] = d[:, :, A] = -np.inf
        d[np.arange(len(cs)), cs, :] = -np.inf
        d[np.arange(len(cs)), :, cs] = -np.inf
        flat = d.ravel()
        top = np.argpartition(flat, -keep)[-keep:]
        c, b, e = np.unravel_index(top, d.shape)
        rows += [(A, A+1+ci, bi, di, flat[t]) for ci, bi, di, t in zip(c, b, e, top) if np.isfinite(flat[t])]
    rows.sort(key=lambda r: -r[4])
    G2 = shift(test)
    return [(int(A), int(C), int(B), int(D), float(s), float(min(G2[A, B, D], G2[C, D, B])), float(G2[A, B, D]), float(G2[C, D, B]))
            for A, C, B, D, s in rows[:keep]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--settings", default=None)
    parser.add_argument("--chi", type=float, default=None)
    parser.add_argument("--zeta", type=float, default=None)
    parser.add_argument("--tag", default="scan")
    args = parser.parse_args()
    cfg, _ = load_settings(args.settings)
    res = Path(args.results)
    S, meta = load(res/"stimulate"/"scan.npz")
    chi, zeta, cand = S["chi"], S["zeta"], S["candidates"]
    pre, early, late = S["pre"], S["early"], S["late"]
    reps, Kc, N, _ = early.shape
    off = ~np.eye(N, dtype=bool)
    cc = np.ix_(cand, cand)
    everyone = np.arange(N)
    ref_path = res/"zenodo"/"reference.json"
    ref = json.loads(ref_path.read_text()) if ref_path.exists() else {}

    c1 = (early > 0).mean(axis=0)                                      # [k, a, j]
    chance = (pre > 0).mean(axis=0)
    total = (early.astype(np.int32)+late).sum(axis=-1)                 # [rep, k, a]
    table, per = [], {}
    for k in range(Kc):
        med = np.median(total[:, k]); mad = np.median(np.abs(total[:, k]-med))
        is_burst = total[:, k] > med+cfg["burst_mad"]*mad              # [rep, a]
        burst = is_burst.mean(axis=0)
        keepers = (~is_burst).sum(axis=0)
        cm = (late[:, k]*(~is_burst)[:, :, None]).sum(axis=0)/np.maximum(keepers, 1)[:, None]
        E = c1[k]-c1[0]
        evoked = total[:, k].mean(axis=0)-total[:, 0].mean(axis=0)
        row = dict(k=k, chi=float(chi[k]), zeta=float(zeta[k]),
                   own_first_order_median=q(np.diag(c1[k])[cand], 50),
                   own_excess_median=q(np.diag(E)[cand], 50),
                   first_order_pairs=dict(p50=q(c1[k][cc][off[cc]], 50), p90=q(c1[k][cc][off[cc]], 90), p99=q(c1[k][cc][off[cc]], 99)),
                   excess_pairs=dict(p50=q(E[cc][off[cc]], 50), p90=q(E[cc][off[cc]], 90), p99=q(E[cc][off[cc]], 99)),
                   chance_before_pulse_p50=q(chance[k][cc][off[cc]], 50),
                   fraction_units_above_half=dict(p50=q((c1[k][cand] > .5).mean(axis=1), 50), p90=q((c1[k][cand] > .5).mean(axis=1), 90)),
                   burst_probability=dict(p50=q(burst[cand], 50), p90=q(burst[cand], 90), burst_threshold=float(med+cfg["burst_mad"]*mad)),
                   multi_order_pairs_p50=q(cm[cc][off[cc]], 50),
                   evoked_population_spikes_200ms=dict(p50=q(evoked[cand], 50), p90=q(evoked[cand], 90)),
                   population_count_200ms_median=float(med))
        counts = {}
        for hi in cfg["response_high"]:
            for lo in cfg["response_low"]:
                a = rule_counts(E, burst, cand, cand, hi, lo, cfg["burst_probability_max"])
                b = rule_counts(E, burst, everyone, everyone, hi, lo, cfg["burst_probability_max"])
                counts[f"high{hi:g}_low{lo:g}"] = dict(candidates=dict(configurations=a[0], encoder_pairs=a[1]),
                                                       all_units=dict(configurations=b[0], encoder_pairs=b[1]))
        row["rule_counts"] = counts
        per[k] = dict(E=E, burst=burst, cm=cm)
        table.append(row)

    # Two-sided separation for every stimulated configuration.  Decoders must have similar spontaneous rates.
    count200 = early.astype(np.int16)+late
    train, test = np.arange(0, reps, 2), np.arange(1, reps, 2)
    rate = S["spontaneous_rate_hz"]
    ratio = rate[:, None]/rate[None, :]
    decoder_ok = (ratio <= cfg["decoder_rate_ratio_max"]) & (ratio >= 1/cfg["decoder_rate_ratio_max"]) & off
    for row in table[1:]:
        burst_ok = per[row["k"]]["burst"] <= cfg["burst_probability_max"]
        best = separation(count200[:, row["k"]], count200[:, 0], burst_ok, decoder_ok, train, test)
        row["separation_top"] = best[:10]
        row["separation_test_median_of_top10"] = float(np.median([b[5] for b in best[:10]]))
        row["separation_train_best"] = best[0][4]
        per[row["k"]]["best"] = best

    head = (f"{'chi':>5} {'zeta':>4} | {'own':>5} {'C1 p50':>6} {'p90':>5} {'p99':>5} | {'exc p90':>7} {'p99':>5} | "
            f"{'>0.5 p90':>8} | {'burst p50':>9} {'p90':>5} | {'Cm p50':>6} | {'evoked':>6} | "
            f"{'rules cand':>10} {'rules all':>10} | {'separation':>10}")
    lines = [head]
    key = f"high{cfg['response_high'][1]:g}_low{cfg['response_low'][1]:g}"
    for r in table:
        rc = r["rule_counts"][key]
        lines.append(f"{r['chi']:5.1f} {r['zeta']:4.1f} | {r['own_first_order_median']:5.2f} {r['first_order_pairs']['p50']:6.3f} "
                     f"{r['first_order_pairs']['p90']:5.2f} {r['first_order_pairs']['p99']:5.2f} | {r['excess_pairs']['p90']:7.3f} "
                     f"{r['excess_pairs']['p99']:5.2f} | {r['fraction_units_above_half']['p90']:8.2f} | "
                     f"{r['burst_probability']['p50']:9.2f} {r['burst_probability']['p90']:5.2f} | {r['multi_order_pairs_p50']:6.2f} | "
                     f"{r['evoked_population_spikes_200ms']['p50']:6.1f} | {rc['candidates']['configurations']:10d} "
                     f"{rc['all_units']['configurations']:10d} | {r.get('separation_test_median_of_top10', float('nan')):10.2f}")
    if ref:
        z = ref
        lines.append("paper (Zenodo): first order all pairs p50 %.2f p90 %.2f p99 %.2f | fraction>0.5 p90 %.2f | burst p50 %.2f p90 %.2f | "
                     "multi order p50 %.2f | sensory->motor first order p50 %.2f p75 %.2f p90 %.2f" % (
                         z["first_order_all_pairs"]["p50"], z["first_order_all_pairs"]["p90"], z["first_order_all_pairs"]["p99"],
                         z["fraction_of_units_above_0.5_per_stimulated_unit"]["p90"], z["burst_percent"]["p50"], z["burst_percent"]["p90"],
                         z["multi_order_all_pairs"]["p50"], z["first_order_sensory_to_motor"]["p50"],
                         z["first_order_sensory_to_motor"]["p75"], z["first_order_sensory_to_motor"]["p90"]))
    lines.append(f"rule counts shown for {key}; 'cand' = encoders and decoders among the {len(cand)} candidates, 'all' = among all {N} units")
    text = "\n".join(lines)
    print(text)
    out = dict(table=table, thresholds_shown=key, candidates=cand.tolist(), separation_floor=FLOOR)

    if args.chi is not None:
        k = int(np.flatnonzero(np.isclose(chi, args.chi) & np.isclose(zeta, args.zeta))[0])
        E, burst, cm, best = per[k]["E"], per[k]["burst"], per[k]["cm"], per[k]["best"]
        report = []
        for A, C, B, D, dtr, dte, ga, gc in best:
            item = dict(encoders=[A, C], decoders=[B, D], score_train=dtr, score_test=dte, shift_A_test=ga, shift_C_test=gc,
                        burst=[float(burst[A]), float(burst[C])], rate_hz=[float(rate[u]) for u in (A, C, B, D)],
                        excess=dict(A_B=float(E[A, B]), C_D=float(E[C, D]), A_D=float(E[A, D]), C_B=float(E[C, B]),
                                    A_C=float(E[A, C]), C_A=float(E[C, A])),
                        multi_order=dict(A_B=float(cm[A, B]), C_D=float(cm[C, D]), A_D=float(cm[A, D]), C_B=float(cm[C, B])))
            report.append(item)
        chosen = report[0]
        roles = set(chosen["encoders"]+chosen["decoders"])
        pool = [int(u) for u in np.argsort(-rate, kind="stable") if int(u) not in roles][:10]
        out["chosen"] = dict(chi=float(chi[k]), zeta=float(zeta[k]), configuration=chosen, training_units=sorted(pool),
                             unit_ids=dict(encoders=[int(S["unit_ids"][u]) for u in chosen["encoders"]],
                                           decoders=[int(S["unit_ids"][u]) for u in chosen["decoders"]],
                                           training=[int(S["unit_ids"][u]) for u in sorted(pool)]),
                             ranked=report[:20])
        print("\nchosen chi", chi[k], "zeta", zeta[k])
        print(json.dumps(out["chosen"]["configuration"], indent=1))
        print("training units", sorted(pool))
    target = res/"stimulate"/f"{args.tag}.selection.json"
    write_json(target, out)
    (res/"stimulate"/f"{args.tag}.table.txt").open("x").write(text+"\n")
    print("WROTE", target)


if __name__ == "__main__":
    main()
