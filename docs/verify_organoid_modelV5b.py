"""Reproduce Appendix A of organoid_modelV5b.tex with the Python standard library.

Run python3 docs/verify_organoid_modelV5b.py from the project root.
Tested with Python 3.13. Intensities are in Hz. One bin is 0.001 seconds.
This independent calculation uses the Section 8 defaults and checks all
published coordinates, pairing values, evoked rates, and gain-map entries.
"""
from math import cos, exp, expm1, hypot, isclose, pi, sin, sqrt, tanh
from pathlib import Path
from random import Random
import re

N, M, D, K = 110, 12, 4, 1
BIN_SECONDS = 0.001
TAU_ABS = 4
REFRACTORY_DECAY = exp(-1.0 / 15.0)
GAMMA = 1.5
DIAG = (0.99, 0.99, 0.975, 0.97)
COUPLING = 0.025
C_SHARED = 0.036
C_ORTH = 0.085
BETA = -0.25
CHI = 65.0
ZETA = 0.6
RHO_G = 0.80
DELTA = 0.5
TAU_W_MS = 30 * 60 * 1000
FILTERS = ((exp(-1.0 / 5.0), 0.7), (exp(-1.0 / 50.0), 0.3))
U_DEP = 0.2
REC_DECAY = exp(-1.0 / 200.0)

# Lunar cartpole parameters (Section 7 / Appendix A.4)
MC, MP, L_POLE, G_MOON, H_STEP = 10.0, 1.0, 18.0, 1.6, 0.20
THETA_MAX = 16.0 * pi / 180.0
E_SCALE = 10.0 * pi / 180.0
K_SPIKE = 1.3

TEX = Path(__file__).with_name("organoid_modelV5b.tex").read_text(encoding="ascii")


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def unit(v):
    norm = sqrt(dot(v, v))
    return [x / norm for x in v]


def recurrent(x):
    out = [v * a for v, a in zip(x, DIAG, strict=True)]
    out[0] += COUPLING * x[1]
    return out


def compute_sigma():
    s22 = 1.0 / (1.0 - DIAG[1] ** 2)
    s12 = (DIAG[0] * COUPLING * s22) / (1.0 - DIAG[0] * DIAG[1])
    s11 = (1.0 + 2.0 * DIAG[0] * COUPLING * s12 + COUPLING ** 2 * s22) / (1.0 - DIAG[0] ** 2)
    sig = [[0.0] * D for _ in range(D)]
    sig[0][0], sig[1][1] = s11, s22
    sig[0][1] = sig[1][0] = s12
    for q in range(2, D):
        sig[q][q] = 1.0 / (1.0 - DIAG[q] ** 2)
    return sig


def matvec(mat, v):
    return [dot(row, v) for row in mat]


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


def spike_probability(eta):
    intensity = exp(min(6.0, max(-8.0, eta)))
    return -expm1(-BIN_SECONDS * intensity)


def check_spike_law():
    probabilities = [spike_probability(v) for v in (-100.0, -8.0, BETA, 0.0, 6.0, 100.0)]
    assert 0 < probabilities[0] == probabilities[1] < probabilities[2] < probabilities[3]
    assert probabilities[3] < probabilities[4] == probabilities[5] < 1
    assert isclose(spike_probability(BETA), 1.0 - exp(-BIN_SECONDS * exp(BETA)), abs_tol=1e-15)
    print(f"Clipped per-bin probability range: {probabilities[0]:.6g} to {probabilities[-1]:.6g}")


def transient(curves):
    x = [0.0, 1.0, 0.0, 0.0]
    modes = [[], []]
    for n in range(501):
        if n % 5 == 0:
            for j in range(2):
                modes[j].append((n, x[j]))
        x = recurrent(x)
    for j in range(2):
        check_plot(f"A.1 mode {j + 1}", curves[j], modes[j], 0.000050001)
    check_text(f"reaches {modes[0][20][1]:.3f} at about 100 ms")
    check_text(f"falls to {modes[0][-1][1]:.3f} by 500 ms")
    norm = hypot(DIAG[0], COUPLING / 2.0) + COUPLING / 2.0
    assert max(DIAG) < 1.0 < norm
    print(f"Spectral radius {max(DIAG)}, largest singular value {norm:.6f}")


def sample_bin(rows, x, refractory, blocked, ry):
    count = 0
    for i, row in enumerate(rows):
        if blocked[i] > 0:
            blocked[i] -= 1
            spike = 0
        else:
            eta = BETA + dot(row, x) - GAMMA * refractory[i]
            probability = spike_probability(eta)
            spike = int(ry.random() < probability)
            if spike:
                blocked[i] = TAU_ABS - 1
        refractory[i] = REFRACTORY_DECAY * refractory[i] + spike
        count += spike
    return count


def spontaneous(curve):
    rc, rx, ry = Random(2026), Random(2027), Random(2028)
    rows = []
    for _ in range(N):
        t = unit([rc.gauss(0, 1) for _ in range(D - 1)])
        rows.append([C_SHARED] + [C_ORTH * u for u in t])
    x = [0.0] * D
    refractory, blocked = [0.0] * N, [0] * N
    windows = []
    total_spikes = 0
    for n in range(11000):
        if n % 50 == 0:
            wcnt = 0
        sp = sample_bin(rows, x, refractory, blocked, ry)
        wcnt += sp
        if n >= 1000:
            total_spikes += sp
        x = [v + rx.gauss(0, 1.0) for v in recurrent(x)]
        if n == 999:
            warmup = (x.copy(), refractory.copy(), blocked.copy())
        if n >= 1000 and n % 50 == 49:
            windows.append(wcnt)
    check_plot("A.2 population counts", curve,
               [((i + 0.5) / 20.0, y) for i, y in enumerate(windows)], 0)
    mean_win = sum(windows) / len(windows)
    mean_hz = total_spikes / (N * 10.0)
    check_text(f"${total_spikes}$ spikes")
    check_text(f"{mean_hz:.2f}")
    check_text(f"{min(windows)} to {max(windows)} spikes per window, averaging {mean_win:.1f}")
    print(f"A.2: total={total_spikes}, rate={mean_hz:.3f} Hz, "
          f"range={min(windows)}..{max(windows)}, mean={mean_win:.2f}")
    return rows, warmup


def build_baseline(rows):
    rb = Random(2029)
    baseline = []
    for row in rows[:M]:
        axis = unit(row)
        columns = []
        for _, mix in FILTERS:
            v = [rb.gauss(0, 1) for _ in range(D)]
            projection = dot(v, axis)
            perp = unit([u - projection * c for u, c in zip(v, axis)])
            columns.append([mix * (ZETA * c + sqrt(1.0 - ZETA * ZETA) * p)
                            for c, p in zip(axis, perp)])
        baseline.append(columns)
    for row, columns in zip(rows[:M], baseline):
        for col, (_, mix) in zip(columns, FILTERS):
            assert isclose(dot(unit(row), col), ZETA * mix, abs_tol=1e-12)
    return baseline


def pairing(rows, warmup):
    sig = compute_sigma()
    rx, rp, rz = (Random(seed) for seed in (2027, 2030, 2031))
    baseline = build_baseline(rows)
    directions = [unit([rp.gauss(0, 1) for _ in range(D)]) for _ in range(M)]
    sensitivities = [[rp.uniform(-1.0, 1.0) for _ in range(M)] for _ in range(M)]
    kappas = [[0.5 * v / sqrt(dot(l, matvec(sig, l))) for v in l] for l in directions]
    x, z = [0.0] * D, rz.gauss(0, 1)
    az = exp(-1.0 / 7_200_000.0)
    aw = exp(-1.0 / TAU_W_MS)
    ae = exp(-1.0 / 20.0)
    trace, availability = [0.0] * M, [1.0] * M
    filters = [[0.0, 0.0] for _ in range(M)]
    weights = [0.0] * (M * K)
    ry, refractory, blocked = Random(2028), [0.0] * N, [0] * N
    for n in range(1006):
        if n == 1000 and (x, refractory, blocked) != warmup:
            raise ValueError("A.2 and A.3 warm-ups differ")
        sample_bin(rows, x, refractory, blocked, ry)
        drive = [0.0] * M
        stimulus = {1000: 0, 1005: 3}.get(n)  # 1-based channels 1 and 4
        if stimulus is not None:
            drive[stimulus] = availability[stimulus]
        f, bx = [0.0] * D, [0.0] * D
        for a, p in enumerate(drive):
            availability[a] = 1.0 - REC_DECAY * (
                1.0 - availability[a] * (1.0 - U_DEP * (a == stimulus)))
            for j, (alpha, _) in enumerate(FILTERS):
                filters[a][j] = alpha * filters[a][j] + (1.0 - alpha) * p
                for q, v in enumerate(baseline[a][j]):
                    f[q] += p * v
                    bx[q] += (1.0 + RHO_G * weights[a]) * CHI * filters[a][j] * v
        for c, (r, l, kap) in enumerate(zip(sensitivities, directions, kappas)):
            phi = dot(r, trace) * dot(l, f)
            gate = 1.0 / (1.0 + exp(-(dot(kap, x) + 0.5 * z)))
            update = tanh(DELTA * gate * phi)
            weights[c] = (1.0 - abs(update)) * aw * weights[c] + update
            if n == 1005:
                closed = exp(-5.0 / 20.0) * r[0] * dot(l, f)
                assert isclose(phi, closed, abs_tol=1e-14)
                if c in (4, 11):
                    idx = c + 1
                    check_text(rf"\phi_{{{idx},1005}}&\simeq{phi:.6f}")
                    check_text(rf"G_{{{idx},1005}}\simeq{gate:.6f}")
                    check_text(rf"w_{{{idx},1006}}\simeq{weights[c]:.6f}")
                    check_text(rf"m_{{{idx},1006}}\simeq{1.0 + RHO_G * weights[c]:.6f}")
                    print(f"A.3 chan {idx}: phi={phi:.6f}, G={gate:.6f}, "
                          f"w={weights[c]:.6f}, m={1.0 + RHO_G * weights[c]:.6f}")
            else:
                assert weights[c] == 0.0
        trace = [ae * (e + p) for e, p in zip(trace, drive)]
        x = [u + b + rx.gauss(0, 1.0) for u, b in zip(recurrent(x), bx)]
        z = az * z + sqrt(1.0 - az ** 2) * rz.gauss(0, 1)
    check_text(f"{sum(w > 0 for w in weights)} gains increased and "
               f"{sum(w < 0 for w in weights)} decreased")
    print(f"A.3: {sum(w > 0 for w in weights)} up, {sum(w < 0 for w in weights)} down")
    return weights, baseline


def check_gains(weights, baseline):
    for w, cols in zip(weights, baseline, strict=True):
        gain = 1.0 + RHO_G * w
        assert 1.0 - RHO_G <= gain <= 1.0 + RHO_G
        summed = [CHI * sum(components) for components in zip(*cols)]
        theory = [v / (1.0 - a) for v, a in zip(summed, DIAG)]
        theory[0] += COUPLING * theory[1] / (1.0 - DIAG[0])
        integrated, x = [0.0] * D, [0.0] * D
        for n in range(3000):
            x = recurrent(x)
            for col, (decay, _) in zip(cols, FILTERS):
                h = (1.0 - decay) * decay ** n
                for q in range(D):
                    x[q] += gain * CHI * h * col[q]
            integrated = [s + v for s, v in zip(integrated, x)]
        for value, predicted in zip(integrated, theory):
            assert isclose(value, gain * predicted, abs_tol=1e-6)
    print("Integrated responses match the frozen-gain formula for all 12 inputs.")


def check_evoked_and_cartpole(rows, baseline):
    a1, a2 = 4, 11
    out_ids = [42, 71, 17, 102]  # 1-based neurons A={43,72}, B={18,103}

    def measure_evoked(m_val, enc_idx, sec=20.0, seed=101):
        rx, ry = Random(seed), Random(seed + 1)
        x, h, avail = [0.0] * D, [0.0, 0.0], 1.0
        refrac, blocked, counts = [0.0] * 4, [0] * 4, [0] * 4
        for n in range(int((sec + 1.0) * 1000)):
            for k, idx in enumerate(out_ids):
                if blocked[k] > 0:
                    blocked[k] -= 1
                    sp = 0
                else:
                    eta = BETA + dot(rows[idx], x) - GAMMA * refrac[k]
                    sp = int(ry.random() < spike_probability(eta))
                    if sp:
                        blocked[k] = TAU_ABS - 1
                refrac[k] = REFRACTORY_DECAY * refrac[k] + sp
                if n >= 1000:
                    counts[k] += sp
            pulse = int(n >= 1000 and (n - 1000) % 100 == 0)
            p = avail * pulse
            avail = 1.0 - REC_DECAY * (1.0 - avail * (1.0 - U_DEP * pulse))
            bx = [0.0] * D
            for j, (alpha, _) in enumerate(FILTERS):
                h[j] = alpha * h[j] + (1.0 - alpha) * p
                for q in range(D):
                    bx[q] += m_val * CHI * baseline[enc_idx][j][q] * h[j]
            x = [u + b + rx.gauss(0, 1.0) for u, b in zip(recurrent(x), bx)]
        return [c / sec for c in counts]

    for m_val in (1.0, 1.4, 1.8):
        r1 = measure_evoked(m_val, a1)
        r2 = measure_evoked(m_val, a2)
        a_on, b_off = sum(r1[:2]) / 2.0, sum(r1[2:]) / 2.0
        a_off, b_on = sum(r2[:2]) / 2.0, sum(r2[2:]) / 2.0
        check_text(f"{a_on:.2f}")
        check_text(f"{b_on:.2f}")
        print(f"A.4 evoked m={m_val:.1f}: ch{a1+1}->A={a_on:.2f},B={b_off:.2f} Hz | "
              f"ch{a2+1}->A={a_off:.2f},B={b_on:.2f} Hz")

    def step_moon(theta, omega, force):
        ct, st = cos(theta), sin(theta)
        alpha = (((MC + MP) * G_MOON * st
                  - ct * (force + MP * L_POLE * omega * omega * st))
                 / (L_POLE * (MC + MP * st * st)))
        return theta + H_STEP * omega, omega + H_STEP * alpha

    def run_moon(m1, m2, n_ep=50, seed=2032):
        surv, tot_t = 0, 0.0
        rx, ry = Random(seed), Random(seed + 1)
        for _ in range(n_ep):
            theta, omega = -2.9 * pi / 180.0, -0.23 * pi / 180.0
            x = [0.0] * D
            for _ in range(300):
                x = [u + rx.gauss(0, 1.0) for u in recurrent(x)]
            h1, h2 = [0.0, 0.0], [0.0, 0.0]
            av1, av2 = 1.0, 1.0
            refrac, blocked = [0.0] * 4, [0] * 4
            last1, last2 = -10000, -10000
            force, survived, t_ms = 0.0, True, 0
            for w in range(200):
                z = min(abs(theta) / E_SCALE, 1.0)
                q = 0.60 * z + 0.40 * z * z
                if theta >= 0:
                    f1, f2 = 1.0 + 9.0 * q, 1.0 - 0.9 * q
                else:
                    f1, f2 = 1.0 - 0.9 * q, 1.0 + 9.0 * q
                isi1, isi2 = 1000.0 / f1, 1000.0 / f2
                cA = cB = 0
                for _ in range(200):
                    for k, idx in enumerate(out_ids):
                        if blocked[k] > 0:
                            blocked[k] -= 1
                            sp = 0
                        else:
                            eta = BETA + dot(rows[idx], x) - GAMMA * refrac[k]
                            sp = int(ry.random() < spike_probability(eta))
                            if sp:
                                blocked[k] = TAU_ABS - 1
                        refrac[k] = REFRACTORY_DECAY * refrac[k] + sp
                        if k < 2:
                            cA += sp
                        else:
                            cB += sp
                    u1 = int((t_ms - last1) >= isi1)
                    u2 = int((t_ms - last2) >= isi2)
                    if u1:
                        last1 = t_ms
                    if u2:
                        last2 = t_ms
                    p1, p2 = av1 * u1, av2 * u2
                    av1 = 1.0 - REC_DECAY * (1.0 - av1 * (1.0 - U_DEP * u1))
                    av2 = 1.0 - REC_DECAY * (1.0 - av2 * (1.0 - U_DEP * u2))
                    bx = [0.0] * D
                    for j, (alpha, _) in enumerate(FILTERS):
                        h1[j] = alpha * h1[j] + (1.0 - alpha) * p1
                        h2[j] = alpha * h2[j] + (1.0 - alpha) * p2
                        for qd in range(D):
                            bx[qd] += (m1 * CHI * baseline[a1][j][qd] * h1[j]
                                       + m2 * CHI * baseline[a2][j][qd] * h2[j])
                    x = [u + b + rx.gauss(0, 1.0) for u, b in zip(recurrent(x), bx)]
                    t_ms += 1
                theta, omega = step_moon(theta, omega, force)
                if abs(theta) > THETA_MAX:
                    tot_t += (w + 1) * H_STEP
                    survived = False
                    break
                force = K_SPIKE * (cA - cB)
            if survived:
                surv += 1
                tot_t += 40.0
        return surv, n_ep, tot_t / n_ep

    for m1, m2 in ((0.2, 0.2), (1.0, 1.0), (1.4, 1.4), (1.6, 1.6),
                   (1.8, 1.8), (1.8, 0.2), (0.2, 1.8)):
        s, n, mt = run_moon(m1, m2, n_ep=50)
        check_text(f"{s}/{n}")
        check_text(f"{mt:.1f}")
        print(f"A.4 cartpole m=({m1:.1f},{m2:.1f}): {s}/{n} ({100*s/n:.1f}%), mean={mt:.1f} s")


if __name__ == "__main__":
    curves = [[tuple(map(float, xy.split(","))) for xy in re.findall(r"\(([^)]+)\)", part)]
              for part in re.findall(r"plot coordinates\s*\{([^}]*)\}", TEX)]
    check_spike_law()
    transient(curves[:2])
    rows, warmup = spontaneous(curves[2])
    weights, baseline = pairing(rows, warmup)
    check_gains(weights, baseline)
    check_evoked_and_cartpole(rows, baseline)
    print("All V5b Appendix A checks passed.")
