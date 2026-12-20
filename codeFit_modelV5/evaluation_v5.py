"""Prediction scores of a fitted idle V5 model on spikes withheld from the fit (fit document, Sections 7.3 to 7.5).

Two predictions are scored, both with the fitted parameters held fixed.

H1, held-out neurons.  The neurons are split into folds.  The latent
trajectory of the validation slice is inferred from the visible neurons only,
and the spike probability of every held neuron in every bin is read out.

H2, forecast.  A particle filter follows the latent state given all neurons.
The spike probability of neuron i in bin t uses the population up to bin
t - lead and the neuron's own spikes up to bin t - 1.

Both are compared with the reference without latent modes by the gain in bits
per spike (Eq. gain).  H1 and H2 are the A1 and A2 of the V4 analysis, renamed
so that they are not confused with the recurrence A.  The estimators follow V4
``evaluate_v4.py``, ``particle_v4.py``, ``particle_stages_v4.py`` and
``particle_gpu_v4.py``.  Changes: the trajectory of H1 is the variational
Gaussian of the fit instead of the Laplace approximation, blocked bins
(E = 0) contribute nothing, and the particle filter starts a warm-up time
before the validation slice instead of at the start of the training slice.
"""
import numpy as np
import torch

from model_v5 import Data, smooth, stationary
from observations_v5 import log_terms, terms, torch_log_terms


# ---------------------------------------------------------------------------
# Folds and the reference

def folds_from_rates(rates, count):
    """Assign neurons to ``count`` folds of nearly equal total rate and size.

    Neurons are taken in order of decreasing rate; each goes to the fold with
    the smallest total rate so far (ties: fewest neurons, then lowest index).
    """
    rates = np.asarray(rates, dtype=float)
    if len(rates) < count:
        raise ValueError("Fewer neurons than folds.")
    totals = np.zeros(count)
    numbers = np.zeros(count)
    folds = np.empty(len(rates), dtype=np.int64)
    for i in sorted(range(len(rates)), key=lambda k: (-rates[k], k)):
        f = min(range(count), key=lambda j: (totals[j], numbers[j], j))
        folds[i] = f
        totals[f] += rates[i]
        numbers[f] += 1
    return folds


def reference_prediction(r, gate, reference, logdt):
    """ln P(spike) and ln P(no spike) of the reference without latent modes."""
    lp, lq = log_terms(reference["beta"]-r*reference["gamma"], logdt)
    return np.where(gate, lp, -np.inf), np.where(gate, lq, 0.)


# ---------------------------------------------------------------------------
# H1: held-out neurons

def boundary_prior(train, model, cfg, x0=None):
    """Gaussian prior of the first bin after the training slice.

    The Gaussian of the fit at the last training bin holds what all training
    spikes say about the state there.  One step of the recurrence carries it
    to the next bin: mean A x, covariance A V A^T + I.  Also returns the
    evidence of the training slice, a check against the value the fit recorded.
    """
    post = smooth(train, model, x0=x0, max_newton=5*cfg["state_max_steps"], tol=cfg["state_tolerance"],
                  tol_v=cfg["state_variance_tolerance"], order=cfg["quadrature_nodes"],
                  chunk=cfg["state_chunk_bins"])
    A = model["A"]
    prior = (A@post["x"][-1], A@post["P"][-1]@A.T+np.eye(len(A)))
    return prior, dict(converged=bool(post["converged"]), passes=int(post["iterations"]),
                       evidence=float(post["evidence"]))


def readout(x, P, r, gate, model, logdt, order, device, chunk=8192):
    """Spike probability of each neuron averaged over a Gaussian latent state (Eq. readout).

    ``x`` and ``P`` are the mean and covariance of the state in each bin.  The
    log intensity of a neuron is then Gaussian, and the average over it uses
    Gauss-Hermite quadrature.  Returns ln P(spike) and ln P(no spike); a
    blocked bin has P(spike) = 0.
    """
    T, N = r.shape
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    ten = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)
    C, beta, gamma = ten(model["C"]), ten(model["beta"]), ten(model["gamma"])
    node = ten(np.sqrt(2.)*nodes)[:, None, None]
    logw = ten(np.log(weights/np.sqrt(np.pi)))[:, None, None]
    lp = np.empty((T, N))
    lq = np.empty((T, N))
    for left in range(0, T, chunk):
        right = min(T, left+chunk)
        mean = beta+ten(x[left:right])@C.T-ten(r[left:right])*gamma
        var = torch.einsum("ni,tij,nj->tn", C, ten(P[left:right]), C).clamp_min(0.)
        a, b = torch_log_terms(mean[None]+node*torch.sqrt(var)[None], logdt)
        a = torch.logsumexp(logw+a, dim=0)
        b = torch.logsumexp(logw+b, dim=0)
        open_ = torch.as_tensor(gate[left:right], device=device)
        lp[left:right] = torch.where(open_, a, torch.full_like(a, -torch.inf)).cpu().numpy()
        lq[left:right] = torch.where(open_, b, torch.zeros_like(b)).cpu().numpy()
    return lp, lq


def predict_h1(y, r, gate, model, folds, prior, cfg, logdt, device, log=print):
    """H1: probability of every held neuron's spikes given the visible neurons of the same slice.

    For each fold the Gaussian trajectory of the slice is inferred from the
    visible neurons alone, starting from ``prior`` at the first bin.  Visible
    spikes before and after a bin both inform the state in that bin.  The held
    neuron's own past spikes enter only through its history R and its
    eligibility E.
    """
    T, N = y.shape
    if folds.shape != (N,) or len(set(folds.tolist())) < 2:
        raise ValueError("Invalid fold assignment.")
    lp = np.empty((T, N))
    lq = np.empty((T, N))
    info = []
    for f in sorted(set(folds.tolist())):
        keep = np.flatnonzero(folds != f)
        held = np.flatnonzero(folds == f)
        visible = dict(model, C=model["C"][keep], beta=model["beta"][keep], gamma=model["gamma"][keep])
        data = Data(y[:, keep], r[:, keep], gate[:, keep], logdt, device)
        # The search starts from zero, never from a trajectory that saw the held neurons.
        post = smooth(data, visible, initial=prior, max_newton=5*cfg["state_max_steps"], tol=cfg["state_tolerance"],
                      tol_v=cfg["state_variance_tolerance"], order=cfg["quadrature_nodes"],
                      chunk=cfg["state_chunk_bins"])
        target = dict(C=model["C"][held], beta=model["beta"][held], gamma=model["gamma"][held])
        lp[:, held], lq[:, held] = readout(post["x"], post["P"], r[:, held], gate[:, held], target, logdt,
                                           cfg["eval_quadrature_nodes"], device)
        info.append(dict(fold=int(f), held_units=int(len(held)), converged=bool(post["converged"]),
                         passes=int(post["iterations"]), newton_step_max=float(post["newton_step_max"]),
                         variance_change_max=float(post["variance_change_max"])))
        log(f"H1 fold {f}: {len(held)} held units, inference converged {post['converged']} "
            f"in {post['iterations']} passes")
        del data, post
    return lp, lq, info


# ---------------------------------------------------------------------------
# H2: forecast with a particle filter

class ParticleFilter:
    """Weighted sample of the latent state given all neurons up to the current bin.

    Auxiliary particle filter with exact importance weights.  In each bin a
    quadratic approximation of the log likelihood around a guide point chooses
    which particles to continue and where to propose their successors.  The
    weights then correct the approximation back to the Bernoulli likelihood
    and the Gaussian transition of the model, wherever the guide point lies.
    """

    def __init__(self, model, logdt, seed, particles, guide_steps=12):
        self.A, self.C, self.beta, self.gamma = [np.asarray(model[k], dtype=float) for k in ("A", "C", "beta", "gamma")]
        self.d = len(self.A)
        self.logdt = float(logdt)
        self.M = int(particles)
        self.rng = np.random.default_rng([int(seed), 0])
        self.sigma = stationary(self.A)
        self.guide_steps = guide_steps
        self.points = None
        self.weights = None

    def _log_likelihood(self, x, offset, spikes, silent):
        z = x@self.C.T+(offset+self.logdt)
        value = -(np.exp(np.minimum(z, 700.))@silent)
        if len(spikes):
            value = value+log_terms(z[:, spikes]-self.logdt, self.logdt)[0].sum(axis=1)
        return value

    def _guide(self, mean, covariance, offset, y, gate):
        """Guide point near the most probable state of this bin, with the log likelihood,
        its slope and its negative curvature there."""
        inverse = np.linalg.inv(covariance)
        C, logdt = self.C, self.logdt

        def value(x):
            delta = x-mean
            ll, s, w = terms(offset+C@x, y, gate, logdt)
            return -.5*delta@inverse@delta+ll.sum(), ll.sum(), s, w

        x = mean.copy()
        obj, ll, s, w = value(x)
        for _ in range(self.guide_steps):
            grad = -inverse@(x-mean)+C.T@s
            H = inverse+(C.T*w)@C
            step = np.linalg.solve(H, grad)
            if np.max(np.abs(step)) < 1e-5:
                break
            scale = min(1., 3./max(np.sqrt(max(0., step@inverse@step)), 1e-12))
            accepted = False
            for _ in range(30):
                trial = value(x+scale*step)
                if np.isfinite(trial[0]) and trial[0] >= obj+1e-4*scale*(grad@step)-1e-10:
                    x = x+scale*step
                    obj, ll, s, w = trial
                    accepted = True
                    break
                scale *= .5
            if not accepted:
                break
        return x, ll, C.T@s, (C.T*w)@C

    def step(self, y, r, gate):
        """Take in the spikes of one bin.  Returns the effective sample size."""
        d, M, rng = self.d, self.M, self.rng
        offset = self.beta-r*self.gamma
        fired = (y == 1) & gate
        spikes = np.flatnonzero(fired)
        silent = (gate & ~fired).astype(float)
        if self.points is None:
            mode, ll, score, H = self._guide(np.zeros(d), self.sigma, offset, y, gate)
            inverse = np.linalg.inv(self.sigma)
            precision = inverse+H
            L = np.linalg.cholesky(np.linalg.inv(precision))
            points = mode+rng.normal(size=(M, d))@L.T
            dx = points-mode
            logw = (self._log_likelihood(points, offset, spikes, silent)
                    -.5*np.einsum("mi,ij,mj->m", points, inverse, points)
                    +.5*np.einsum("mi,ij,mj->m", dx, precision, dx))
        else:
            mean = self.weights@self.points
            centred = self.points-mean
            covariance = centred.T@(centred*self.weights[:, None])
            mode, ll, score, H = self._guide(self.A@mean, self.A@covariance@self.A.T+np.eye(d), offset, y, gate)
            # The transition noise has identity covariance.  The choice of parents and the
            # proposal share one quadratic approximation, so the weight of a new particle
            # is the true likelihood divided by the approximate one.
            sigma = np.linalg.inv(np.eye(d)+H)
            L = np.linalg.cholesky(.5*(sigma+sigma.T))
            shifted = self.points@self.A.T-mode
            v = shifted+score
            with np.errstate(divide="ignore"):
                auxiliary = (np.log(self.weights)-.5*(shifted*shifted).sum(axis=1)
                             +.5*np.einsum("mi,ij,mj->m", v, sigma, v))
            parents = systematic(normalize(auxiliary), rng)
            points = mode+v[parents]@sigma.T+rng.normal(size=(M, d))@L.T
            dx = points-mode
            logw = (self._log_likelihood(points, offset, spikes, silent)
                    -(ll+dx@score-.5*np.einsum("mi,ij,mj->m", dx, H, dx)))
        self.points = points
        self.weights = normalize(logw)
        return 1./float(np.sum(self.weights*self.weights))


def normalize(log_weights):
    top = np.max(log_weights)
    if not np.isfinite(top):
        raise FloatingPointError("All particle weights vanish.")
    w = np.exp(log_weights-top)
    return w/w.sum()


def systematic(weights, rng):
    """Systematic resampling: indices of the particles to continue."""
    n = len(weights)
    positions = (rng.random()+np.arange(n))/n
    return np.minimum(np.searchsorted(np.cumsum(weights), positions), n-1)


@torch.inference_mode()
def forecast(points, weights, rows, Y, R, G, parameters, lead, logdt, generator):
    """Forecast of the target bins ``rows`` from particle clouds ``lead`` bins earlier.

    Each cloud is carried through ``lead`` transitions.  For each target
    neuron the paths are reweighted by that neuron's own spikes and silences
    in the ``lead - 1`` bins between the cloud and the target (Eq. hweights).
    Nothing recorded in the target bin, and nothing from other neurons after
    the cloud, enters.  Returns ln P(spike), ln P(no spike) and the effective
    number of paths for every target bin and neuron.
    """
    A, C, beta, gamma = parameters
    B, M, d = points.shape
    N = len(beta)
    logw = torch.log(weights)[:, :, None].expand(B, M, N).clone()
    for k in range(1, lead+1):
        points = points@A.T+torch.randn((B, M, d), dtype=torch.float64, device=points.device, generator=generator)
        row = rows-lead+k
        eta = beta-R[row][:, None, :]*gamma+points@C.T
        lp, lq = torch_log_terms(eta, logdt)
        if k < lead:
            own = torch.where(Y[row][:, None, :], lp, lq)
            logw = logw+torch.where(G[row][:, None, :], own, torch.zeros_like(own))
    lw = torch.log_softmax(logw, dim=1)
    ess = torch.exp(-torch.logsumexp(2*lw, dim=1))
    a = torch.logsumexp(lw+lp, dim=1)
    b = torch.logsumexp(lw+lq, dim=1)
    open_ = G[rows]
    a = torch.where(open_, a, torch.full_like(a, -torch.inf))
    b = torch.where(open_, b, torch.zeros_like(b))
    return a, b, ess


def predict_h2(y, r, gate, first_target, model, logdt, seed, particles, lead, batch, device, log=print,
               report_every=50000):
    """H2: probability of every neuron's spikes in rows ``first_target:`` of the arrays.

    The particle filter starts at row 0 from the stationary distribution, so
    the rows before ``first_target`` are its warm-up.  The cloud after row o
    forecasts row o + lead.
    """
    T, N = y.shape
    if first_target < lead:
        raise ValueError("The forecast needs at least `lead` rows before the first target.")
    V = T-first_target
    flt = ParticleFilter(model, logdt, seed, particles)
    ten = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)
    parameters = tuple(ten(model[k]) for k in ("A", "C", "beta", "gamma"))
    Y = torch.as_tensor(np.ascontiguousarray(y == 1), device=device)
    G = torch.as_tensor(np.ascontiguousarray(gate), device=device)
    R = ten(r)
    lp = np.empty((V, N))
    lq = np.empty((V, N))
    path_ess = np.empty((V, N), dtype=np.float32)
    cloud_ess = np.empty(T-lead)
    held_points, held_weights, held_rows = [], [], []

    def flush():
        rows = torch.as_tensor(np.asarray(held_rows), device=device)
        stream = int(np.random.SeedSequence([int(seed), 1, int(held_rows[0])]).generate_state(1)[0])
        generator = torch.Generator(device=device).manual_seed(stream)
        a, b, e = forecast(ten(np.stack(held_points)), ten(np.stack(held_weights)), rows, Y, R, G, parameters,
                           lead, logdt, generator)
        out = slice(held_rows[0]-first_target, held_rows[-1]-first_target+1)
        lp[out], lq[out], path_ess[out] = a.cpu().numpy(), b.cpu().numpy(), e.cpu().numpy()
        held_points.clear()
        held_weights.clear()
        held_rows.clear()

    for o in range(T-lead):
        cloud_ess[o] = flt.step(y[o], r[o], gate[o])
        if o+lead >= first_target:
            held_points.append(flt.points)
            held_weights.append(flt.weights)
            held_rows.append(o+lead)
            if len(held_rows) == batch:
                flush()
        if log and (o+1) % report_every == 0:
            log(f"H2 seed {seed}: {o+1} of {T-lead} bins filtered")
    if held_rows:
        flush()
    if not (np.isfinite(lq).all() and not np.isnan(lp).any()):
        raise FloatingPointError("Nonfinite forecast probabilities.")
    cloud = cloud_ess[first_target-lead:]
    info = dict(seed=int(seed), particles=int(particles), lead_bins=int(lead), warmup_bins=int(first_target-lead),
                cloud_ess=dict(min=float(cloud.min()), p01=float(np.percentile(cloud, 1)),
                               median=float(np.median(cloud)), mean=float(cloud.mean())),
                path_ess=dict(min=float(path_ess.min()), p01=float(np.percentile(path_ess, 1)),
                              median=float(np.median(path_ess)), mean=float(path_ess.mean())),
                normalization_error=float(np.max(np.abs(np.logaddexp(lp, lq)))))
    return lp, lq, info


# ---------------------------------------------------------------------------
# Scores

def gains(y, gate, lp, lq, lp0, lq0, window_bins, burst_threshold):
    """Gain over the reference in bits per spike (Eq. gain), with its parts and the predicted counts."""
    spike = y == 1
    if np.any(spike & ~gate):
        raise ValueError("A recorded spike lies in a blocked bin.")
    difference = (np.where(spike, lp, lq)-np.where(spike, lp0, lq0))/np.log(2.)
    difference = np.where(gate, difference, 0.)
    observed = spike.sum(axis=0).astype(float)
    total = float(observed.sum())
    unit = difference.sum(axis=0)
    p = np.exp(lp)
    p0 = np.exp(lp0)
    usable = len(y)//window_bins*window_bins
    shape = (-1, window_bins)
    counts = spike[:usable].sum(axis=1).reshape(shape).sum(axis=1)
    predicted_counts = p[:usable].sum(axis=1).reshape(shape).sum(axis=1)
    reference_counts = p0[:usable].sum(axis=1).reshape(shape).sum(axis=1)
    window_gain = difference[:usable].sum(axis=1).reshape(shape).sum(axis=1)
    burst = counts >= burst_threshold
    inside, outside = float(counts[burst].sum()), float(counts[~burst].sum())
    facts = dict(
        gain_bits_per_spike=float(unit.sum()/total), spikes=int(total),
        gain_from_bins_with_a_spike=float(difference[spike].sum()/total),
        gain_from_bins_without_a_spike=float(difference[~spike].sum()/total),
        predicted_spikes=float(p.sum()), predicted_over_recorded=float(p.sum()/total),
        reference_predicted_over_recorded=float(p0.sum()/total),
        gain_in_burst_windows_bits_per_spike=float(window_gain[burst].sum()/inside) if inside else None,
        gain_outside_burst_windows_bits_per_spike=float(window_gain[~burst].sum()/outside) if outside else None,
        predicted_over_recorded_in_burst_windows=float(predicted_counts[burst].sum()/inside) if inside else None,
        predicted_over_recorded_outside_burst_windows=float(predicted_counts[~burst].sum()/outside) if outside else None,
        count_correlation=float(np.corrcoef(counts, predicted_counts)[0, 1]),
        units_with_positive_gain=int((unit > 0).sum()), units=int(len(unit)))
    with np.errstate(divide="ignore", invalid="ignore"):
        unit_gain = np.where(observed > 0, unit/observed, np.nan)
    arrays = dict(unit_gain_bits_per_spike=unit_gain, unit_predicted=p.sum(axis=0), unit_recorded=observed,
                  window_predicted=predicted_counts, window_recorded=counts.astype(float),
                  window_reference=reference_counts)
    return facts, arrays
