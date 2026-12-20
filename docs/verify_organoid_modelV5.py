"""Reproduce Appendix A of organoid_modelV5.tex with the Python standard library.

Run python3 docs/verify_organoid_modelV5.py from the project root.
Tested with Python 3.13. Intensities are in Hz. One bin is 0.001 seconds.
This independent calculation uses the Section 7 defaults and checks published
coordinates and summaries. Keep these constants in sync with model changes.

Latent units: the text uses identity noise covariance. This script stores the
latent state multiplied by 0.06 (noise sd 0.06, loadings 0.6 and 1.2, unit input
columns, gate weights 0.5). That is the same model as the text's loadings 0.036
and 0.072, input scale 50/3 and gate weights 0.03, so all outputs are unchanged.
"""
from math import exp, expm1, hypot, isclose, log, sqrt, tanh
from pathlib import Path
from random import Random
import re

N, M, D, K = 200, 20, 6, 1
BIN_SECONDS = .001
REFRACTORY_DECAY = exp(-1 / 15)
DIAG = (0.99, 0.99, 0.94, 0.935, 0.93, 0.925)
COUPLING = 0.04
FILTERS = ((exp(-1 / 5), 0.7), (exp(-1 / 50), 0.3))
TEX = Path(__file__).with_name("organoid_modelV5.tex").read_text(encoding="ascii")


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def unit(v):
    norm = sqrt(dot(v, v))
    return [x / norm for x in v]


def recurrent(x):
    out = [v * a for v, a in zip(x, DIAG, strict=True)]
    out[0] += COUPLING * x[1]
    return out


def check_plot(label, points, model, tolerance):
    if len(points) != len(model):
        raise ValueError(f"{label}: {len(points)} plotted vs {len(model)} calculated")
    for (t, value), (time, expected) in zip(points, model):
        if abs(t - time) > 1e-9 or abs(value - expected) > tolerance:
            raise ValueError(f"{label} at {time}: plotted {(t, value)}, expected {expected}")
    print(f"{label}: {len(points)} points match")


def check_text(value):
    """Require the rounded example value in the appendix, allowing line breaks."""
    appendix = TEX.split(r"\appendix", maxsplit=1)[1]
    if "".join(value.split()) not in "".join(appendix.split()):
        raise ValueError(f"Appendix value missing or changed: {value}")


def transient(curves):
    x = [0., 1., 0., 0., 0., 0.]
    modes = [[], []]
    for n in range(501):
        if n % 5 == 0:
            for j in range(2):
                modes[j].append((n, x[j]))
        x = recurrent(x)
    for j in range(2):
        check_plot(f"A.1 mode {j+1}", curves[j], modes[j], 0.000050001)
    check_text(f"reaches {modes[0][20][1]:.2f} at about 100 ms")
    check_text(f"falls to {modes[0][-1][1]:.2f} by 500 ms")
    norm = hypot(DIAG[0], COUPLING / 2) + COUPLING / 2
    print(f"Spectral radius {max(DIAG)}, largest singular value {norm:.6f}")


def spike_probability(eta):
    """Convert log intensity to the chance of one spike in this bin."""
    intensity = exp(min(6, max(-8, eta)))
    return -expm1(-BIN_SECONDS * intensity)


def check_spike_law():
    """Check both clipping limits and the constant-intensity bin probability."""
    probabilities = [spike_probability(v) for v in (-100, -8, 0, log(3), 6, 100)]
    low, high = probabilities[0], probabilities[-1]
    assert 0 < low == probabilities[1] < probabilities[2] < probabilities[3]
    assert probabilities[3] < probabilities[-2] == high < 1
    assert isclose(spike_probability(log(3)), 1 - exp(-.003), abs_tol=1e-15)
    print(f"Clipped per-bin probability range: {low:.6g} to {high:.6g}")


def sample_bin(rows, x, refractory, ry):
    """One independent uniform per neuron, conditional on the start-of-bin state."""
    count = 0
    for i, row in enumerate(rows):
        eta = log(3) + dot(row, x) - 1.5 * refractory[i]
        probability = spike_probability(eta)
        spike = int(ry.random() < probability)
        if not 0 <= probability <= 1 or spike not in (0, 1):
            raise ValueError("Invalid Bernoulli draw")
        refractory[i] = REFRACTORY_DECAY * refractory[i] + spike
        count += spike
    return count


def spontaneous(curve):
    # Project onto the last five coordinates, perpendicular to mode 1.
    rc, rx, ry = Random(2026), Random(2027), Random(2028)
    rows = []
    for _ in range(N):
        t = unit([rc.gauss(0, 1) for _ in range(D - 1)])
        rows.append([0.6] + [1.2 * u for u in t])
    x, refractory = [0.] * D, [0.] * N
    windows = []
    # Zero commands imply zero filters, pairing signals and weights.
    for n in range(11000):
        if n % 50 == 0:
            total = 0
        total += sample_bin(rows, x, refractory, ry)
        x = [v + rx.gauss(0, 0.06) for v in recurrent(x)]
        if n == 999:
            warmup = (x.copy(), refractory.copy())
        if n >= 1000 and n % 50 == 49:
            windows.append(total)
    check_plot("A.2 population counts", curve,
               [((i + .5) / 20, y) for i, y in enumerate(windows)], 0)
    check_text(f"{min(windows)} to {max(windows)} spikes per window, averaging "
               f"{sum(windows)/len(windows):.1f}")
    print(f"Range {min(windows)} to {max(windows)}, mean {sum(windows)/len(windows)}")
    return rows, warmup


def pairing(rows, warmup):
    # Repeat the same first second, then insert two external commands.
    rx, rb, rp, rz = (Random(seed) for seed in (2027, 2029, 2030, 2031))
    baseline = []
    for row in rows[:M]:
        axis = unit(row)
        columns = []
        for _, mix in FILTERS:
            v = [rb.gauss(0, 1) for _ in range(D)]
            projection = dot(v, axis)
            perp = unit([u - projection * c for u, c in zip(v, axis)])
            columns.append([mix * (.6 * c + .8 * t) for c, t in zip(axis, perp)])
        baseline.append(columns)
    for row, columns in zip(rows[:M], baseline):
        for col, (_, mix) in zip(columns, FILTERS):
            assert isclose(dot(unit(row), col), .6 * mix, abs_tol=1e-12)
    directions = [unit([rp.gauss(0, 1) for _ in range(D)]) for _ in range(M)]
    sensitivities = [[rp.uniform(-1, 1) for _ in range(M)] for _ in range(M)]
    x, z = [0.] * D, rz.gauss(0, 1)
    az = exp(-1 / 7_200_000)
    trace, availability = [0.] * M, [1.] * M
    filters = [[0., 0.] for _ in range(M)]
    weights = [0.] * (M * K)
    ry, refractory = Random(2028), [0.] * N
    for n in range(1011):
        if n == 1000 and (x, refractory) != warmup:
            raise ValueError("A.2 and A.3 warm-ups differ")
        sample_bin(rows, x, refractory, ry)
        drive = [0.] * M
        stimulus = {1000: 2, 1010: 4}.get(n)  # zero-based channels
        if stimulus is not None:
            drive[stimulus] = availability[stimulus]
        f, bx = [0.] * D, [0.] * D
        for a, p in enumerate(drive):
            availability[a] = 1 - exp(-1 / 200) * (
                1 - availability[a] * (1 - .2 * (a == stimulus)))
            for j, (alpha, _) in enumerate(FILTERS):
                filters[a][j] = alpha * filters[a][j] + (1 - alpha) * p
                for q, v in enumerate(baseline[a][j]):
                    f[q] += p * v
                    bx[q] += (1 + .1 * weights[a]) * filters[a][j] * v
        for c, (r, l) in enumerate(zip(sensitivities, directions)):
            phi = dot(r, trace) * dot(l, f)
            gate = 1 / (1 + exp(-.5 * (dot(l, x) + z)))
            update = tanh(.1 * gate * phi)
            weights[c] = (1 - abs(update)) * exp(-1 / 300000) * weights[c] + update
            if n == 1010:
                closed = exp(-10 / 20) * r[2] * dot(l, f)
                assert isclose(phi, closed, abs_tol=1e-14)
                if c == 6:
                    check_text(r"\phi_{7,1010}\simeq" + f"{phi:.8f}")
                    check_text(r"G_{7,1010}\simeq" + f"{gate:.6f}")
                    check_text(r"w_{7,1011}=\tanh(0.1\,G_{7,1010}\phi_{7,1010})\simeq"
                               + f"{weights[c]:.9f}")
                    check_text(r"m_{7,1011}\simeq" + f"{1 + .1 * weights[c]:.8f}")
                    check_text(f"{10 * weights[c]:.5f}" + r"\%")
                    print(f"A.3 target 7: r={r[2]}, projection={dot(l,f)}, "
                          f"gate={gate}, phi={phi}, w={weights[c]}, gain={1+.1*weights[c]}")
            else:
                assert weights[c] == 0
        trace = [exp(-1 / 20) * (e + p) for e, p in zip(trace, drive)]
        x = [u + b + rx.gauss(0, .06) for u, b in zip(recurrent(x), bx)]
        z = az * z + sqrt(1 - az**2) * rz.gauss(0, 1)
    check_text(f"{sum(w > 0 for w in weights)} gains increased and "
               f"{sum(w < 0 for w in weights)} decreased")
    print(f"Positive weights: {sum(w > 0 for w in weights)}, "
          f"negative: {sum(w < 0 for w in weights)}")
    return weights, baseline


def check_gains(weights, baseline):
    """Compare an isolated pulse with the frozen-weight formulas in Section 4."""
    for w, cols in zip(weights, baseline, strict=True):
        gain = 1 + .1 * w
        assert .9 <= gain <= 1.1
        summed = [sum(components) for components in zip(*cols)]
        theory = [v / (1 - a) for v, a in zip(summed, DIAG)]
        theory[0] += COUPLING * theory[1] / (1 - DIAG[0])
        integrated, x = [0.] * D, [0.] * D
        for n in range(3000):
            x = recurrent(x)
            for col, (decay, _) in zip(cols, FILTERS):
                h = (1 - decay) * decay**n
                for q in range(D):
                    x[q] += gain * h * col[q]
            integrated = [s + v for s, v in zip(integrated, x)]
        for value, predicted in zip(integrated, theory):
            assert isclose(value, gain * predicted, abs_tol=1e-8)
    print("Integrated responses match the frozen-gain formula for all 20 inputs.")


if __name__ == "__main__":
    curves = [[tuple(map(float, xy.split(","))) for xy in re.findall(r"\(([^)]+)\)", part)]
              for part in re.findall(r"plot coordinates\s*\{([^}]*)\}", TEX)]
    check_spike_law()
    transient(curves[:2])
    check_gains(*pairing(*spontaneous(curves[2])))
    print(f"Binary spike draws checked: {(11000 + 1011) * N:,}")


