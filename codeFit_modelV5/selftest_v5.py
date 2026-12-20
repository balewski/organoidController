#!/usr/bin/env python
"""Self-test of the V5 fitting code on small problems with known answers.

  1. Slope and curvature of the one-bin log probability against finite differences.
  2. Selected blocks of the banded inverse against a dense inverse.
  3. Trajectory inference at the true parameters: convergence, coverage, no
     offset, and optimality of the lower bound.
  4. The refractory filter and the history/eligibility arrays.
  5. V5 coordinates (ordered Schur form) and the rotation between two fits.
  6. Recovery: spikes simulated from a known idle V5 model are fitted with the
     settings of the real fit, and the coordinate-free quantities of the fit
     are compared with the truth.
  7. Evaluation: folds, the burst table, the particle filter against the true
     latent state, the information each prediction may use, and the scores H1
     and H2 on spikes simulated from the known model.

Takes a few minutes on one GPU.  Exit status 0 means every check passed.
"""
import argparse
import sys

import numpy as np
import torch
from scipy.linalg import cholesky_banded

from banded_v5 import build_banded_precision, extract_posterior_moments, posterior_moments_torch
from io_v5 import derived, load_settings
from model_v5 import Data, fit, reference_fit, smooth, spectral_radius, start_model, stationary
from observations_v5 import histories, terms, torch_terms
from preprocess_v5 import refractory_filter
from simulate_v5 import burst_table, simulate

FAILED = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ")+name+("  "+detail if detail else ""))
    if not ok:
        FAILED.append(name)


def test_terms(logdt):
    eta = np.linspace(-12, 9, 211)
    step = 1e-5
    for y in (0, 1):
        yy = np.full(eta.shape, y)
        gate = np.ones(eta.shape, dtype=bool)
        l0, s0, w0 = terms(eta, yy, gate, logdt)
        lp, sp, _ = terms(eta+step, yy, gate, logdt)
        lm, sm, _ = terms(eta-step, yy, gate, logdt)
        slope_error = np.max(np.abs((lp-lm)/(2*step)-s0)/(1+np.abs(s0)))
        curvature_error = np.max(np.abs(-(sp-sm)/(2*step)-w0)/(1+np.abs(w0)))
        check(f"one-bin slope, y={y}", slope_error < 1e-6, f"max relative error {slope_error:.1e}")
        check(f"one-bin curvature, y={y}", curvature_error < 1e-6, f"max relative error {curvature_error:.1e}")
        tl, ts, tw = torch_terms(torch.as_tensor(eta), torch.as_tensor(yy == 1), torch.as_tensor(gate), logdt)
        same = max(np.max(np.abs(tl.numpy()-l0)), np.max(np.abs(ts.numpy()-s0)), np.max(np.abs(tw.numpy()-w0)))
        check(f"torch and numpy terms agree, y={y}", same < 1e-10, f"max difference {same:.1e}")
    blocked = terms(np.array([3.]), np.array([0]), np.array([False]), logdt)
    check("blocked bin contributes nothing", all(float(v[0]) == 0. for v in blocked))
    # Probabilities add to one.
    l1, _, _ = terms(eta, np.ones_like(eta), np.ones(eta.shape, bool), logdt)
    l0, _, _ = terms(eta, np.zeros_like(eta), np.ones(eta.shape, bool), logdt)
    total = np.max(np.abs(np.exp(l1)+np.exp(l0)-1))
    check("spike and no-spike probabilities add to one", total < 1e-12, f"max deviation {total:.1e}")


def test_banded(rng):
    T, d = 37, 3
    A = .9*np.eye(d)+.1*rng.normal(size=(d, d))
    A *= .95/spectral_radius(A)
    H = rng.normal(size=(T, d, d))
    H = H@np.swapaxes(H, 1, 2)*.3
    ip0 = np.linalg.inv(stationary(A))
    ab = build_banded_precision(A, ip0, H)
    dense = np.zeros((T*d, T*d))
    for t in range(T):
        block = H[t]+(ip0 if t == 0 else np.eye(d))+(A.T@A if t < T-1 else 0)
        dense[t*d:(t+1)*d, t*d:(t+1)*d] = block
        if t < T-1:
            dense[(t+1)*d:(t+2)*d, t*d:(t+1)*d] = -A
            dense[t*d:(t+1)*d, (t+1)*d:(t+2)*d] = -A.T
    inverse = np.linalg.inv(dense)
    factor = cholesky_banded(ab, lower=True)
    logdet, P, Plag = extract_posterior_moments(factor, T, d)
    same = max(np.max(np.abs(P[t]-inverse[t*d:(t+1)*d, t*d:(t+1)*d])) for t in range(T))
    lag = max(np.max(np.abs(Plag[t]-inverse[(t+1)*d:(t+2)*d, t*d:(t+1)*d])) for t in range(T-1))
    check("banded inverse: same-bin blocks", same < 1e-10, f"max difference {same:.1e}")
    check("banded inverse: neighbouring-bin blocks", lag < 1e-10, f"max difference {lag:.1e}")
    check("banded inverse: log determinant", abs(logdet-np.linalg.slogdet(dense)[1]) < 1e-9)
    logdet_t, P_t, Plag_t = posterior_moments_torch(factor, T, d, "cpu")
    same = max(float(np.max(np.abs(P_t.numpy()-P))), float(np.max(np.abs(Plag_t.numpy()-Plag))), abs(logdet_t-logdet))
    check("banded inverse: torch and numpy versions agree", same < 1e-10, f"max difference {same:.1e}")


def test_filter_and_history(timing):
    K, alpha = timing["K"], timing["alpha"]
    bins = np.array([0, 2, 4, 5, 8, 11, 12, 15, 30])
    keep = refractory_filter(bins, K)
    kept = bins[keep]
    check("refractory filter keeps the expected spikes", kept.tolist() == [0, 4, 8, 12, 30], str(kept.tolist()))
    y = np.zeros((40, 1), dtype=np.uint8)
    y[kept, 0] = 1
    r, gate = histories(y, K, alpha)
    expected = np.zeros(40)
    value = 0.
    for n in range(40):
        expected[n] = value
        value = alpha*value+y[n, 0]
    check("history R matches its recursion", np.allclose(r[:, 0], expected))
    blocked = np.flatnonzero(~gate[:, 0]).tolist()
    want = sorted({n+k for n in kept for k in range(1, K) if n+k < 40})
    check("eligibility blocks K-1 bins after each spike", blocked == want)
    y_bad = y.copy()
    y_bad[2, 0] = 1
    try:
        histories(y_bad, K, alpha)
        check("a spike in a blocked bin is refused", False)
    except ValueError:
        check("a spike in a blocked bin is refused", True)


def test_coordinates(rng):
    """V5 coordinates and the rotation between two fits (summarize_v5)."""
    from summarize_v5 import canonical, diagonal_blocks, invariants, procrustes
    d, N = 4, 30
    # Known eigenvalues: one real, one complex pair, one real, in scrambled order and coordinates.
    blocks = np.zeros((d, d))
    blocks[0, 0] = .90
    rotation = .99*np.array([[np.cos(.2), -np.sin(.2)], [np.sin(.2), np.cos(.2)]])
    blocks[1:3, 1:3] = rotation
    blocks[3, 3] = .995
    blocks[0, 3] = .3
    blocks[1, 3] = -.2
    mix = np.linalg.qr(rng.normal(size=(d, d)))[0]
    A = mix@blocks@mix.T
    C = rng.normal(size=(N, d))
    Ap, Cp, O = canonical(A, C)
    check("V5 coordinates: O is orthogonal", np.allclose(O@O.T, np.eye(d), atol=1e-12))
    check("V5 coordinates: A' = O A O^T and C' = C O^T", np.allclose(O.T@Ap@O, A, atol=1e-10) and np.allclose(Cp@O, C))
    found = diagonal_blocks(Ap)
    below = all(np.all(Ap[q+size:, q:q+size] == 0) for q, size in found)
    check("V5 coordinates: zero below the diagonal blocks", below, f"blocks {found}")
    magnitudes = []
    for q, size in found:
        magnitudes += list(np.abs(np.linalg.eigvals(Ap[q:q+size, q:q+size])))
    expected = [.995, .99, .99, .90]
    check("V5 coordinates: eigenvalue magnitudes decrease along the diagonal",
          np.allclose(magnitudes, expected, atol=1e-9), str(np.round(magnitudes, 4).tolist()))
    check("V5 coordinates: every column of C' has a nonnegative sum", bool(np.all(Cp.sum(axis=0) >= 0)))
    before, after = invariants(A, C, .001), invariants(Ap, Cp, .001)
    same = all(np.allclose(before[k], after[k], rtol=1e-8, atol=1e-10)
               for k in ("rho", "norm2", "largest_power_norm", "drive_sd", "decay_time_sec"))
    check("V5 coordinates: rho, norm2, power norm and drive sd unchanged", same)
    check("power norm exceeds one for this non-normal matrix", after["largest_power_norm"] > 1.05,
          f"{after['largest_power_norm']:.3f} at bin {after['largest_power_norm_at_bin']}")
    turn = np.linalg.qr(rng.normal(size=(d, d)))[0]
    U = procrustes(C@turn.T, C)                       # a fit in coordinates x' = turn x
    check("rotation between fits is recovered", np.allclose(U@turn, np.eye(d), atol=1e-10))


def truth_model(rng, N, d):
    """A stable non-normal recurrence with transient amplification and mostly same-sign projections."""
    A = np.diag([.995, .97, .9][:d]).astype(float)
    if d > 1:
        A[0, 1] = .12
    C = np.zeros((N, d))
    C[:, 0] = rng.uniform(.03, .09, N)
    if d > 1:
        C[:, 1] = rng.normal(0, .12, N)
    if d > 2:
        C[:, 2] = rng.normal(0, .2, N)
    return dict(A=A, C=C, beta=rng.uniform(.3, 1.6, N), gamma=rng.uniform(.2, 1.5, N))


def test_recovery(cfg, timing, rng, device):
    N, d, T = 40, 2, 60000
    truth = truth_model(rng, N, d)
    sim = simulate(truth, T, seed=7, dt=timing["dt"], K=timing["K"], alpha=timing["alpha"],
                   lambda_ref=cfg["lambda_ref_hz"], clip=False, warmup_bins=2000)
    y = sim["y"]
    rate = y.mean(axis=0)/timing["dt"]
    print(f"      simulated {T} bins, {N} units, {int(y.sum())} spikes, rates {rate.min():.1f} to {rate.max():.1f} Hz")
    r, gate = histories(y, timing["K"], timing["alpha"])
    data = Data(y, r, gate, timing["log_dt_lambda"], device)

    # Trajectory inference at the true parameters.
    post = smooth(data, truth, max_newton=cfg["state_max_steps"], tol=cfg["state_tolerance"],
                  tol_v=cfg["state_variance_tolerance"], order=cfg["quadrature_nodes"])
    check("trajectory inference converges at the true parameters", post["converged"],
          f"{post['iterations']} passes, last step {post['newton_step_max']:.1e}")
    correlation = np.corrcoef(post["x"][:, 0], sim["x"][:, 0])[0, 1]
    check("inferred slow mode follows the true one", correlation > .8, f"correlation {correlation:.3f}")
    inside = np.mean(np.abs(post["x"]-sim["x"]) < 2*np.sqrt(np.diagonal(post["P"], axis1=1, axis2=2)))
    check("true state lies within two posterior sd about 95% of the time", .90 < inside < .99, f"{inside:.3f}")
    bias = float(np.abs((post["x"]-sim["x"]).mean(axis=0)/np.sqrt(np.diag(stationary(truth["A"]))).max()).max())
    check("inferred trajectory has no offset", bias < .03, f"mean error {bias:.4f} stationary sd")
    # Any other Gaussian must give a lower bound that is not higher.
    worse = []
    for scale in (.02, .2, 1.):
        shifted = post["x"]+scale*rng.normal(size=post["x"].shape)
        other = smooth(data, truth, x0=shifted, v0=post["v"], max_newton=0, order=cfg["quadrature_nodes"])
        worse.append(other["evidence"]-post["evidence"])
    check("lower bound is highest at the inferred Gaussian", max(worse) < 1e-6,
          "changes "+", ".join(f"{w:.2f}" for w in worse))

    test_cfg = dict(cfg, latent_dim=d,
                    starts={"11": dict(kind="uniform", decay_factor=.97),
                            "12": dict(kind="spread", decay_time_range_sec=[.03, 3.])})
    reference, info = reference_fit(data, test_cfg)
    check("reference fit reaches its optimum", info["converged"], f"KKT residual {info['kkt_residual']:.1e}")
    truth_bound = post["evidence"]
    truth_cov = truth["C"]@stationary(truth["A"])@truth["C"].T
    truth_tau = decay_bins(truth["A"])

    def run(seed, settings):
        model, start = start_model(y, reference, d, seed, settings)
        tau_at = {}
        def remember(iteration, current, state, x):
            tau_at[iteration+1] = decay_bins(current["A"])
        model, _, info, _ = fit(data, model, settings, checkpoint=remember, log=lambda line: None)
        evidence = np.asarray(info["evidence"])
        cov = model["C"]@stationary(model["A"])@model["C"].T
        return dict(model=model, info=info, evidence=evidence, tau=decay_bins(model["A"]), tau_at=tau_at,
                    drops=int((np.diff(evidence) < -1e-7*np.abs(evidence[:-1])).sum()),
                    covariance_error=np.linalg.norm(cov-truth_cov)/np.linalg.norm(truth_cov),
                    beta_error=float(np.median(np.abs(model["beta"]-truth["beta"]))),
                    gamma_error=float(np.median(np.abs(model["gamma"]-truth["gamma"]))),
                    norm2=float(np.linalg.norm(model["A"], 2)), start=start)

    for seed in (11, 12):
        out = run(seed, test_cfg)
        info, evidence = out["info"], out["evidence"]
        first = info["agreed_rule_first_met"]
        check(f"seed {seed}: fit converges", info["converged"],
              f"{info['iterations']} iterations, stop: {info['stopping_reason']}, "
              f"evidence {evidence[0]:.1f} -> {evidence[-1]:.1f}")
        if first is not None and first in out["tau_at"]:
            print(f"      agreed rule first met at iteration {first}: decay times {np.round(out['tau_at'][first], 1)} bins, "
                  f"evidence {evidence[first-1]:.1f}")
        check(f"seed {seed}: evidence never decreases", out["drops"] == 0, f"{out['drops']} decreases")
        check(f"seed {seed}: evidence within 0.1% of the value at the true parameters",
              abs(evidence[-1]-truth_bound) < 1e-3*abs(truth_bound), f"fit {evidence[-1]:.1f}, truth {truth_bound:.1f}")
        check(f"seed {seed}: evidence beats the reference", evidence[-1] > info_ll(reference, data))
        check(f"seed {seed}: decay times within a factor 1.6",
              bool(np.all(np.abs(np.log(out["tau"]/truth_tau)) < np.log(1.6))),
              f"true {np.round(truth_tau, 1)} bins, fitted {np.round(out['tau'], 1)} bins")
        check(f"seed {seed}: shared covariance C Sigma C^T within 25%", out["covariance_error"] < .25,
              f"relative error {out['covariance_error']:.3f}")
        check(f"seed {seed}: beta and gamma close to the truth", out["beta_error"] < .15 and out["gamma_error"] < .25,
              f"median abs error beta {out['beta_error']:.3f}, gamma {out['gamma_error']:.3f}")
        print(f"      norm2 true {np.linalg.norm(truth['A'], 2):.4f}, fitted {out['norm2']:.4f}; "
              f"start decay times {np.round(out['start']['decay_time_sec']*1000)} ms")


def test_evaluation(cfg, timing, device):
    """Evaluation code (fit document, Section 7) on spikes simulated from a known model."""
    from evaluation_v5 import (ParticleFilter, boundary_prior, folds_from_rates, forecast, gains, predict_h1,
                               predict_h2, reference_prediction)
    rates = np.array([9., 1., 4., 2., 7., 3., 5., 1.5, 6., 2.5, 8., 1.2])
    folds = folds_from_rates(rates, 3)
    totals = np.array([rates[folds == f].sum() for f in range(3)])
    check("folds have equal sizes and nearly equal total rates",
          np.bincount(folds).tolist() == [4, 4, 4] and totals.max()-totals.min() < 2., str(np.round(totals, 1).tolist()))

    y = np.zeros((40, 5), dtype=np.uint8)
    y[10:13, :4] = 1
    y[30, :] = 1
    table = burst_table(y, 2, 4, .001)
    check("burst table: starts, durations and participation",
          np.allclose(table["start_sec"], [.010, .030]) and np.allclose(table["duration_sec"], [.004, .002])
          and np.allclose(table["participation"], [.8, 1.]) and np.allclose(table["interval_sec"], [.020]),
          f"durations {table['duration_sec'].tolist()}, participation {table['participation'].tolist()}")

    rng = np.random.default_rng(31)
    N, d, T, split = 40, 2, 16000, 10000
    truth = truth_model(rng, N, d)
    sim = simulate(truth, T, seed=9, dt=timing["dt"], K=timing["K"], alpha=timing["alpha"],
                   lambda_ref=cfg["lambda_ref_hz"], clip=False, warmup_bins=2000)
    y = sim["y"]
    r, gate = histories(y, timing["K"], timing["alpha"])
    logdt = timing["log_dt_lambda"]
    test_cfg = dict(cfg, eval_fold_count=4)

    # The particle filter follows the true slow mode.
    flt = ParticleFilter(truth, logdt, seed=5, particles=256)
    mean = np.empty((3000, d))
    ess = np.empty(3000)
    for t in range(3000):
        ess[t] = flt.step(y[t], r[t], gate[t])
        mean[t] = flt.weights@flt.points
    correlation = np.corrcoef(mean[500:, 0], sim["x"][500:3000, 0])[0, 1]
    check("particle filter follows the true slow mode", correlation > .7,
          f"correlation {correlation:.3f}, median effective sample size {np.median(ess):.0f} of 256")
    data = Data(y[:3000], r[:3000], gate[:3000], logdt, device)
    post = smooth(data, truth, max_newton=5*cfg["state_max_steps"], order=cfg["quadrature_nodes"])
    # The filter sees the past only, the Gaussian the whole stretch: compare at the last bins.
    scale = np.sqrt(stationary(truth["A"])[0, 0])
    gap = abs(mean[-1, 0]-post["x"][-1, 0])/scale
    check("particle filter and Gaussian inference agree at the last bin", gap < .25, f"difference {gap:.3f} stationary sd")

    # The forecast must not depend on what it is not allowed to use.
    lead, first = 10, 2000
    ten = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)
    parameters = tuple(ten(truth[k]) for k in ("A", "C", "beta", "gamma"))
    points, weights = ten(flt.points[None]), ten(flt.weights[None])
    rows = torch.as_tensor([2999+lead], device=device)

    def run(spikes, history):
        _, eligibility = histories(spikes, timing["K"], timing["alpha"])
        generator = torch.Generator(device=device).manual_seed(77)
        a, b, _ = forecast(points, weights, rows, torch.as_tensor(spikes == 1, device=device), ten(history),
                           torch.as_tensor(eligibility, device=device), parameters, lead, logdt, generator)
        return a.cpu().numpy()[0], eligibility
    base, eligibility = run(y, r)
    target = 2999+lead
    unit = int(np.flatnonzero(eligibility[target] & (y[target-3:target].sum(axis=0) == 0))[0])
    changed = y.copy()
    changed[target, :] = 1-changed[target, :]                       # the target bin itself
    same_target, _ = run(changed, r)
    check("forecast ignores every spike in the target bin", np.array_equal(base, same_target))
    changed = y.copy()
    changed[target-5, unit] = 1-changed[target-5, unit]             # one unit's own recent bin
    other, _ = run(changed, r)
    rest = np.arange(N) != unit
    check("a unit's recent spike changes its own forecast and no other",
          np.array_equal(base[rest], other[rest]) and base[unit] != other[unit],
          f"unit {unit}: ln p {base[unit]:.3f} -> {other[unit]:.3f}")

    # Scores with the true parameters: both predictions beat the reference.
    reference, _ = reference_fit(Data(y[:split], r[:split], gate[:split], logdt, device), test_cfg)
    lp0, lq0 = reference_prediction(r[split:], gate[split:], reference, logdt)
    train = Data(y[:split], r[:split], gate[:split], logdt, device)
    prior, info = boundary_prior(train, truth, test_cfg)
    check("boundary prior: inference converges", info["converged"])
    folds = folds_from_rates(y[:split].mean(axis=0), 4)
    lp, lq, fold_info = predict_h1(y[split:], r[split:], gate[split:], truth, folds, prior, test_cfg, logdt, device,
                                   log=lambda line: None)
    h1, _ = gains(y[split:], gate[split:], lp, lq, lp0, lq0, 50, 60)
    check("H1: every fold converges and probabilities add to one",
          all(f["converged"] for f in fold_info) and np.max(np.abs(np.logaddexp(lp, lq))) < 1e-8)
    check("H1: positive gain over the reference", h1["gain_bits_per_spike"] > .02,
          f"{h1['gain_bits_per_spike']:.3f} bits per spike")
    check("H1: predicted count within 5% of the recorded count", abs(h1["predicted_over_recorded"]-1) < .05,
          f"ratio {h1['predicted_over_recorded']:.3f}")
    out = {}
    for seed in (401, 402):
        lp, lq, info = predict_h2(y[split-first:], r[split-first:], gate[split-first:], first, truth, logdt, seed, 256,
                                  lead, 256, device, log=None)
        out[seed], _ = gains(y[split:], gate[split:], lp, lq, lp0, lq0, 50, 60)
    h2 = out[401]
    check("H2: positive gain over the reference", h2["gain_bits_per_spike"] > .02,
          f"{h2['gain_bits_per_spike']:.3f} bits per spike")
    check("H2: predicted count within 5% of the recorded count", abs(h2["predicted_over_recorded"]-1) < .05,
          f"ratio {h2['predicted_over_recorded']:.3f}")
    spread = abs(out[401]["gain_bits_per_spike"]-out[402]["gain_bits_per_spike"])
    check("H2: two particle seeds agree within 0.02 bits per spike", spread < .02, f"difference {spread:.4f}")
    check("blocked bins are predicted with probability zero", bool(np.all(np.isneginf(lp[~gate[split:]]))))


def decay_bins(A):
    return -1/np.log(np.sort(np.abs(np.linalg.eigvals(A)))[::-1])


def info_ll(reference, data):
    eta = reference["beta"]-data.r_np*reference["gamma"]
    return float(terms(eta, data.y_np, data.gate_np, data.logdt)[0].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--skip-recovery", action="store_true", help="run only the quick checks")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cfg, _ = load_settings()
    timing = derived(cfg)
    rng = np.random.default_rng(2026)
    test_terms(timing["log_dt_lambda"])
    test_banded(rng)
    test_filter_and_history(timing)
    test_coordinates(np.random.default_rng(5))
    test_evaluation(cfg, timing, args.device)
    if not args.skip_recovery:
        test_recovery(cfg, timing, rng, args.device)
    print("\nSELF-TEST "+("PASSED" if not FAILED else "FAILED: "+"; ".join(FAILED)))
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
