"""Generalized EM with a variational Gaussian trajectory for the idle V5 model (fit document, Sections 3 to 5).

    x[n+1] = A x[n] + eps[n],            eps ~ N(0, I_D)
    eta[i,n] = beta[i] + C[i] x[n] - gamma[i] R[i,n]
    P(spike) = E[i,n] {1 - exp(-Delta lambda_ref exp(eta[i,n]))}

The log intensity is not clipped during the fit.  The banded solves, the
per-neuron Newton update and the start are copied from V4 ``model_v4.py``.
The trajectory inference is the variational Gaussian approximation of the fit
document, not the Laplace approximation of V4.
"""
import time

import numpy as np
import torch
from scipy.linalg import cholesky_banded, cho_solve_banded, solve_discrete_lyapunov

from banded_v5 import build_banded_precision, posterior_moments_torch
from convergence_v5 import assess, policy
from observations_v5 import terms, torch_terms


class TimeLimit(Exception):
    """The time allowed for this call has passed; checkpoints remain valid."""


def check_time(deadline):
    if deadline is not None and time.monotonic() > deadline:
        raise TimeLimit("time limit of this call reached")


def spectral_radius(A):
    return float(np.max(np.abs(np.linalg.eigvals(A)))) if len(A) else 0.


def stationary(A):
    """Stationary covariance Sigma = A Sigma A^T + I (V5 Eq. cov)."""
    if not len(A):
        return np.empty((0, 0))
    if spectral_radius(A) >= 1:
        raise ValueError("Unstable latent matrix.")
    P = solve_discrete_lyapunov(A, np.eye(len(A)))
    np.linalg.cholesky(P)
    return (P+P.T)/2


class Data:
    """Training spikes, history and eligibility, held on one device."""

    def __init__(self, y, r, gate, logdt, device="cpu"):
        y = np.asarray(y)
        if y.shape != r.shape or y.shape != gate.shape:
            raise ValueError("Spikes, history and eligibility must share one shape.")
        if np.any((y == 1) & ~gate):
            raise ValueError("A recorded spike lies in a blocked bin.")
        self.T, self.N = y.shape
        self.device = device
        self.logdt = float(logdt)
        self.dt_lambda = float(np.exp(logdt))
        self.spike = torch.as_tensor(y == 1, device=device)
        self.gate = torch.as_tensor(gate, dtype=torch.bool, device=device)
        self.silent = self.gate & ~self.spike
        self.r = torch.as_tensor(r, dtype=torch.float64, device=device)
        self.spike_t, self.spike_n = self.spike.nonzero(as_tuple=True)
        self.spike_r = self.r[self.spike_t, self.spike_n]
        self.spike_count = np.asarray(y.sum(axis=0), dtype=np.int64)
        self.exposure = np.asarray(gate.sum(axis=0), dtype=np.int64)
        self.y_np, self.r_np, self.gate_np = y, r, gate
        self._spike_t_np = self.spike_t.cpu().numpy()      # ascending

    def spike_range(self, left, right):
        """Positions in the spike list of the spikes in rows left:right."""
        first, last = np.searchsorted(self._spike_t_np, (left, right))
        return int(first), int(last)

    def ten(self, a):
        return torch.as_tensor(a, dtype=torch.float64, device=self.device)


# ---------------------------------------------------------------------------
# Hidden states (fit document, Section 3)

def expected_terms(data, eta, var, left, right, quad, derivatives=True):
    """Sum of the one-bin log probability over rows left:right, with slope and curvature per unit-bin.

    Each term is averaged over a Gaussian log intensity of mean ``eta`` and
    variance ``var``: exactly for silent bins, by quadrature for bins with a
    spike (fit document Eq. silent).
    """
    lam = data.dt_lambda*torch.exp(eta+.5*var)
    lam = torch.where(data.silent[left:right], lam, torch.zeros_like(lam))
    total = -lam.sum()
    first, last = data.spike_range(left, right)
    ti = data.spike_t[first:last]-left
    ni = data.spike_n[first:last]
    centre = eta[ti, ni]
    one = torch.ones(len(ti), dtype=torch.bool, device=eta.device)
    width = torch.sqrt(2*var[ti, ni].clamp_min(0.))
    ell = torch.zeros_like(centre)
    score = torch.zeros_like(centre)
    weight = torch.zeros_like(centre)
    for node, w in quad:
        l, sc, ww = torch_terms(centre+width*node, one, one, data.logdt)
        ell += w*l
        score += w*sc
        weight += w*ww
    total = total+ell.sum()
    if not derivatives:
        return total, None, None
    slope = -lam
    slope[ti, ni] = score
    lam[ti, ni] = weight
    return total, slope, lam


def smooth(data, model, x0=None, v0=None, initial=None, max_newton=80, tol=1e-5, tol_v=1e-4,
           order=16, chunk=32768, deadline=None):
    """Gaussian approximation of the latent trajectory given the spikes, and the evidence.

    Returns the Gaussian that maximizes the lower bound on the log evidence
    (fit document Eq. evidence).  Its mean and precision solve Eq. (fixed):
    the equations of the most probable trajectory with slope and curvature
    averaged over the Gaussian itself.  ``v`` is the variance of each unit's
    log intensity under the Gaussian.  Each pass takes one Newton step in the
    mean and one damped update of ``v``.  The returned evidence is a valid
    lower bound for the returned Gaussian whether or not the passes have
    settled.

    The first state has a Gaussian prior.  By default it is the stationary one,
    N(0, Sigma).  ``initial`` = (mean, covariance) replaces it; the evaluation
    uses this to continue from the end of the training slice.
    """
    A, C, beta, gamma = [model[k] for k in ("A", "C", "beta", "gamma")]
    T, N = data.T, data.N
    d = len(A)
    m0, P0 = (np.zeros(d), stationary(A)) if initial is None else initial
    ip0 = np.linalg.inv(P0)
    ten = data.ten
    device = data.device
    at, ct, bt, gt, ip, mt = map(ten, (A, C, beta, gamma, ip0, m0))
    x = torch.zeros((T, d), dtype=torch.float64, device=device) if x0 is None else ten(x0).clone()
    cp = (ct[:, :, None]*ct[:, None, :]).reshape(N, d*d)
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    quad = list(zip(nodes.tolist(), (weights/np.sqrt(np.pi)).tolist()))
    v = torch.zeros((T, N), dtype=torch.float64, device=device) if v0 is None else ten(v0).clone()

    def objective(z, var, derivatives=True):
        ll = torch.zeros((), dtype=z.dtype, device=device)
        grad = torch.empty_like(z) if derivatives else None
        H = torch.empty((T, d, d), dtype=z.dtype, device=device) if derivatives else None
        for left in range(0, T, chunk):
            check_time(deadline)
            right = min(T, left+chunk)
            eta = bt+z[left:right]@ct.T-data.r[left:right]*gt
            l, s, w = expected_terms(data, eta, var[left:right], left, right, quad, derivatives)
            ll += l
            if derivatives:
                grad[left:right] = s@ct
                H[left:right] = (w@cp).reshape(-1, d, d)
        dx = z[1:]-z[:-1]@at.T
        e0 = z[0]-mt
        ll -= .5*(e0@ip@e0+(dx*dx).sum())
        if derivatives:
            grad[0] -= ip@e0
            grad[:-1] += dx@at
            grad[1:] -= dx
        return float(ll), grad, H

    def drive_variance(P):
        out = torch.empty((T, N), dtype=torch.float64, device=device)
        for left in range(0, T, chunk):
            right = min(T, left+chunk)
            pc = torch.einsum("tij,nj->tni", P[left:right], ct)
            out[left:right] = (pc*ct).sum(axis=2)
        return out

    backtracks = 0
    stalled = False
    previous = None
    damping = .5
    dampings = []
    for iteration in range(max_newton+1):
        obj, grad, H = objective(x, v)
        if not np.isfinite(obj):
            raise FloatingPointError("Nonfinite trajectory objective.")
        factor = cholesky_banded(build_banded_precision(A, ip0, H.cpu().numpy()), lower=True, check_finite=False)
        step_np = cho_solve_banded((factor, True), grad.cpu().numpy().reshape(-1),
                                   check_finite=False).reshape(T, d)
        delta = float(np.max(np.abs(step_np)))
        logdet, P, Plag = posterior_moments_torch(factor, T, d, device)
        v_new = drive_variance(P)
        change = float((v_new-v).abs().max())
        settled = delta < tol and change < tol_v
        if settled or stalled or iteration == max_newton:
            break
        step = ten(step_np)
        # Limit the move to three stationary standard deviations.
        scale = min(1., 3./max(float(np.sqrt(np.maximum(
            np.einsum("ti,ij,tj->t", step_np, ip0, step_np), 0.)).max()), 1e-12))
        slope = float((grad*step).sum())
        if delta >= tol:
            accepted = False
            for backtrack in range(35):
                candidate = x+scale*step
                trial, _, _ = objective(candidate, v, False)
                slack = 64*np.finfo(float).eps*(1+abs(obj))
                if np.isfinite(trial) and trial >= obj+1e-4*scale*slope-slack:
                    x = candidate
                    accepted = True
                    break
                scale *= .5
                backtracks += 1
            stalled = not accepted
        # Damped update of the variances.  The damping follows Aitken's rule
        # from two successive residuals and is kept within [0.1, 1].
        residual = v_new-v
        if previous is not None:
            difference = previous-residual
            denominator = float((difference*difference).sum())
            if denominator > 0:
                damping = float(np.clip(damping*float((previous*difference).sum())/denominator, .1, 1.))
            del difference
        v = v+damping*residual
        previous = residual
        dampings.append(damping)
    # Lower bound for the Gaussian with mean x and the precision just factorized.
    value, _, _ = objective(x, v_new, False)
    trace = float((H*P.transpose(1, 2)).sum())
    evidence = value+.5*trace-.5*np.linalg.slogdet(P0)[1]-.5*logdet
    v = v_new
    return dict(x=x.cpu().numpy(), P=P.cpu().numpy(), Plag=Plag.cpu().numpy(), v=v, log_joint=value,
                evidence=float(evidence), converged=bool(settled), iterations=iteration+1,
                backtracks=backtracks, gradient_max=float(grad.abs().max()), newton_step_max=delta,
                variance_change_max=change, damping_last=dampings[-1] if dampings else None,
                damping_min=min(dampings) if dampings else None)


def recentre(post, model):
    """Move a constant offset of the latent trajectory into the baselines (fit document, Section 4.1).

    Replacing x_n by x_n - m and beta by beta + C m leaves every log intensity
    unchanged, so only the prior term of the objective changes.  The offset m
    that maximizes it solves a D x D linear system.  The move never lowers the
    objective.  It removes a direction along which the alternation is slow.
    """
    A = model["A"]
    d = len(A)
    x = post["x"]
    B = np.eye(d)-A
    inverse = np.linalg.inv(stationary(A))
    innovation = (x[1:]-x[:-1]@A.T).sum(axis=0)
    m = np.linalg.solve((len(x)-1)*B.T@B+inverse, B.T@innovation+inverse@x[0])
    post["x"] = x-m
    return dict(model, beta=model["beta"]+model["C"]@m), m


# ---------------------------------------------------------------------------
# Projection, baseline and suppression (fit document, Section 4.3)

def observation_step(data, post, model, iterations, ridge_c, ridge_gamma, order,
                     gamma_min=0., chunk=16384, deadline=None):
    """Raise the expected log likelihood of every neuron in (beta_i, C_i, gamma_i).

    Silent bins have an exact Gaussian average.  Bins with a spike use
    Gauss-Hermite quadrature in the scalar log intensity.
    """
    N, d = model["C"].shape
    p = d+2
    T = data.T
    ten = data.ten
    device = data.device
    theta = ten(np.column_stack((model["beta"], model["C"], model["gamma"])))
    penalty = ten(np.r_[0., np.full(d, ridge_c), ridge_gamma])
    xx_all = ten(post["x"])
    pp_all = ten(post["P"])
    if d == 0:
        # No latent variance: a single point is exact.
        nodes, weights = np.array([0.]), np.array([1.])
    else:
        nodes, weights = np.polynomial.hermite.hermgauss(order)
        weights = weights/np.sqrt(np.pi)
    ti, ni = data.spike_t, data.spike_n
    spike_x = xx_all[ti]
    spike_p = pp_all[ti]
    spike_base = torch.cat((torch.ones((len(ti), 1), device=device, dtype=theta.dtype),
                            spike_x, -data.spike_r[:, None]), axis=1)
    one = torch.ones(len(ti), dtype=torch.bool, device=device)

    def compute(th, deriv=True):
        obj = -.5*(penalty*th*th).sum(axis=1)
        grad = -penalty*th
        H = torch.diag_embed(penalty.expand(N, -1)).clone()
        C = th[:, 1:1+d]
        # Silent eligible bins: E exp(eta) = exp(mean + variance / 2).
        for left in range(0, T, chunk):
            check_time(deadline)
            right = min(T, left+chunk)
            xx, pp, rr = xx_all[left:right], pp_all[left:right], data.r[left:right]
            pc = torch.einsum("tij,nj->tni", pp, C)
            v = torch.einsum("ni,tni->tn", C, pc)
            mean = th[:, 0]+xx@C.T-rr*th[:, -1]
            em = data.dt_lambda*torch.exp(mean+.5*v)
            ew = torch.where(data.silent[left:right], em, torch.zeros_like(em))
            obj -= ew.sum(axis=0)
            if deriv:
                feat = torch.cat((torch.ones((*mean.shape, 1), device=device, dtype=th.dtype),
                                  xx[:, None, :].expand(-1, N, -1)+pc,
                                  -rr[:, :, None]), axis=2)
                weighted = feat*ew[:, :, None]
                grad -= weighted.sum(axis=0)
                H += torch.einsum("tnp,tnq->npq", weighted, feat)
                H[:, 1:1+d, 1:1+d] += torch.einsum("tn,tij->nij", ew, pp)
        # Bins with a spike: quadrature over the Gaussian log intensity.
        if len(ti):
            cs = C[ni]
            ppc = torch.einsum("sij,sj->si", spike_p, cs)
            vv = (cs*ppc).sum(axis=1).clamp_min(0.)
            mean = th[ni, 0]+(spike_x*cs).sum(axis=1)-data.spike_r*th[ni, -1]
            safe_v = torch.where(vv > 1e-16, vv, torch.ones_like(vv))
            residual = spike_p-ppc[:, :, None]*ppc[:, None, :]/safe_v[:, None, None]
            for node, weight in zip(nodes, weights):
                shift = np.sqrt(2.)*node*torch.sqrt(vv)
                ell, sc, ww = torch_terms(mean+shift, one, one, data.logdt)
                obj.index_add_(0, ni, weight*ell)
                if deriv:
                    feature = spike_base.clone()
                    feature[:, 1:1+d] += ppc*(shift/safe_v)[:, None]
                    grad.index_add_(0, ni, weight*sc[:, None]*feature)
                    curvature = ww[:, None, None]*feature[:, :, None]*feature[:, None, :]
                    curvature[:, 1:1+d, 1:1+d] += ww[:, None, None]*residual
                    H.index_add_(0, ni, weight*curvature)
        return obj, grad, H

    steps_used = 0
    for iteration in range(iterations):
        obj, grad, H = compute(theta)
        if not bool(torch.isfinite(obj).all()):
            raise FloatingPointError("Nonfinite expected observation objective.")
        steps_used = iteration+1
        # gamma >= gamma_min: hold a neuron at the bound while its slope points outward.
        blocked = (theta[:, -1] <= gamma_min+1e-10) & (grad[:, -1] < 0)
        grad[blocked, -1] = 0
        H[blocked, -1, :] = 0
        H[blocked, :, -1] = 0
        H[blocked, -1, -1] = 1
        H += torch.eye(p, dtype=theta.dtype, device=device)*1e-8
        step = torch.linalg.solve(H, grad[:, :, None]).squeeze(-1)
        if float(step.abs().max()) < 1e-5:
            break
        scale = torch.minimum(torch.ones(N, dtype=theta.dtype, device=device),
                              2./step.abs().amax(axis=1).clamp_min(1e-12))
        accepted = torch.zeros(N, dtype=torch.bool, device=device)
        candidate = theta.clone()
        for backtrack in range(20):
            trial = theta+scale[:, None]*step
            trial[:, -1].clamp_(min=gamma_min)
            trial_obj, _, _ = compute(trial, False)
            ok = torch.isfinite(trial_obj) & (trial_obj >= obj-1e-8) & ~accepted
            candidate[ok] = trial[ok]
            accepted |= ok
            if bool(accepted.all()):
                break
            scale[~accepted] *= .5
        change = float((candidate-theta).abs().max())
        theta = candidate
        if change < 1e-5:
            break
    result = theta.cpu().numpy()
    updated = dict(model, beta=result[:, 0].copy(), C=result[:, 1:1+d].copy(), gamma=result[:, -1].copy())
    return updated, dict(newton_steps=steps_used)


def reference_fit(data, cfg, deadline=None):
    """beta and gamma with no latent modes (fit document, Section 5.1)."""
    N = data.N
    exposure = np.maximum(data.exposure, 1)
    empirical_p = (data.spike_count+.5)/(exposure+1.)
    model = dict(A=np.empty((0, 0)), C=np.empty((N, 0)),
                 beta=np.log(-np.log1p(-empirical_p))-data.logdt, gamma=np.full(N, .5))
    post = dict(x=np.empty((data.T, 0)), P=np.empty((data.T, 0, 0)))
    model, record = observation_step(data, post, model, cfg["reference_newton_steps"], cfg["ridge_C"],
                                     cfg["ridge_gamma"], cfg["quadrature_nodes"], cfg["gamma_min"],
                                     cfg["observation_chunk_bins"], deadline)
    eta = model["beta"]-data.r_np*model["gamma"]
    ll, sc, _ = terms(eta, data.y_np, data.gate_np, data.logdt)
    grad = np.column_stack((sc.sum(axis=0), -(sc*data.r_np).sum(axis=0)-cfg["ridge_gamma"]*model["gamma"]))
    grad[(model["gamma"] < cfg["gamma_min"]+1e-8) & (grad[:, 1] < 0), 1] = 0
    kkt = float(np.max(np.abs(grad)/(1+data.spike_count[:, None])))
    info = dict(kkt_residual=kkt, kkt_tolerance=cfg["reference_kkt_tolerance"],
                converged=bool(kkt <= cfg["reference_kkt_tolerance"]),
                newton_steps=record["newton_steps"], ridge_gamma=cfg["ridge_gamma"],
                log_likelihood=float(ll.sum()), log_likelihood_per_unit=ll.sum(axis=0))
    return model, info


# ---------------------------------------------------------------------------
# Recurrence (fit document, Section 4.2)

def dynamics_step(post, A, ridge, max_rho):
    """Move A toward the regression solution without lowering Q_A, under the cap on rho(A).

    The step frees the noise covariance Q of the latent modes, estimates it
    together with A (fit document Eq. QA), and then changes latent coordinates
    by x' = L^-1 x with Q = L L^T, which restores identity noise:
    A' = L^-1 A L and C' = C L (Eq. expand).  The spike probabilities and the
    eigenvalues of A are unchanged.  Returns the new A, a record and L.
    """
    x, P, Plag = post["x"], post["P"], post["Plag"]
    d = len(A)
    n = len(x)-1
    s00 = x[:-1].T@x[:-1]+P[:-1].sum(axis=0)
    s10 = x[1:].T@x[:-1]+Plag.sum(axis=0)
    s11 = x[1:].T@x[1:]+P[1:].sum(axis=0)
    initial_second = P[0]+np.outer(x[0], x[0])
    eye = np.eye(d)

    def innovation(candidate):
        value = s11-candidate@s10.T-s10@candidate.T+candidate@s00@candidate.T
        return (value+value.T)/2

    def cost(candidate, Q):                    # minus the objective for (A, Q)
        if spectral_radius(candidate) >= max_rho:
            return np.inf
        try:
            np.linalg.cholesky(Q)
            S = solve_discrete_lyapunov(candidate, Q)
            S = (S+S.T)/2
            np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            return np.inf
        return .5*(n*np.linalg.slogdet(Q)[1]+np.trace(np.linalg.solve(Q, innovation(candidate)))
                   +np.trace(np.linalg.solve(S, initial_second))+np.linalg.slogdet(S)[1]
                   +ridge*np.sum(candidate*candidate))

    proposal = np.linalg.solve(s00+ridge*eye, s10.T).T
    radius = spectral_radius(proposal)
    if radius >= max_rho:
        proposal *= (max_rho-1e-10)/radius
    target = innovation(proposal)/n
    before = cost(A, eye)
    if not np.isfinite(before):
        raise ValueError("Current A is outside the stable feasible set.")
    selected, noise = A.copy(), eye
    after = before
    accepted = False
    for backtrack in range(40):
        fraction = 2.**(-backtrack)
        candidate = A+(proposal-A)*fraction
        Q = eye+(target-eye)*fraction
        value = cost(candidate, Q)
        if np.isfinite(value) and value <= before:
            selected, noise = candidate, Q
            after = value
            accepted = True
            break
    L = np.linalg.cholesky(noise)
    moved = np.linalg.solve(L, selected@L)
    return moved, dict(accepted=accepted, objective_gain=float(before-after),
                       maximum_parameter_change=float(np.max(np.abs(selected-A))),
                       proposed_radius=radius, radius=spectral_radius(moved), backtracks=backtrack,
                       noise_eigenvalues=np.linalg.eigvalsh(noise)), L


def change_coordinates(post, L):
    """Trajectory approximation in the coordinates x' = L^-1 x."""
    inverse = np.linalg.inv(L)
    return dict(post, x=post["x"]@inverse.T, P=inverse@post["P"]@inverse.T,
                Plag=inverse@post["Plag"]@inverse.T)


# ---------------------------------------------------------------------------
# Start (fit document, Section 5.2)

def loading_patterns(y, d, block):
    """Leading d patterns across units of the centred log counts in blocks of ``block`` bins."""
    N = y.shape[1]
    counts = y[:len(y)//block*block].reshape(-1, block, N).sum(axis=1)
    z = np.log(counts+.5)
    z -= z.mean(axis=0)
    _, singular, vt = np.linalg.svd(z, full_matrices=False)
    return vt[:d].T, singular


def start_model(y, reference, d, seed, cfg):
    """A and C of fit document Eq. (start); beta and gamma from the reference fit.

    Random numbers are drawn from ``seed`` in this order: decay times and the
    rotation (kind "spread" only), then G_A, then G_C.  Kind "uniform" with
    decay factor 0.97 reproduces the V4 start.
    """
    dt = cfg["time_step_ms"]/1000.
    rule = cfg["starts"][str(seed)]
    max_rho = cfg["max_rho"]
    rng = np.random.default_rng(seed)
    W, singular = loading_patterns(y, d, cfg["start_count_block_bins"])
    if rule["kind"] == "uniform":
        decay = np.full(d, min(rule["decay_factor"], max_rho-.005))
        rotation = np.eye(d)
    elif rule["kind"] == "spread":
        low, high = rule["decay_time_range_sec"]
        tau = np.exp(rng.uniform(np.log(low), np.log(high), size=d))
        decay = np.exp(-dt/tau)
        q, upper = np.linalg.qr(rng.normal(size=(d, d)))
        rotation = q*np.sign(np.diag(upper))
    else:
        raise ValueError(f"Unknown start kind {rule['kind']}")
    sigma = 1/np.sqrt(1-decay**2)
    A = np.diag(decay)
    C = W@rotation*(cfg["start_loading_scale"]/sigma)
    A = A+rng.normal(size=(d, d))*cfg["start_noise_A"]/np.sqrt(d)
    radius = spectral_radius(A)
    rescaled = radius >= max_rho
    if rescaled:
        A *= (max_rho-1e-10)/radius
    C = C+rng.normal(size=C.shape)*np.linalg.norm(C)*cfg["start_noise_C"]/np.sqrt(C.size)
    model = dict(A=A, C=C, beta=reference["beta"].copy(), gamma=reference["gamma"].copy())
    record = dict(kind=rule["kind"], seed=int(seed), decay_factor=decay, decay_time_sec=-dt/np.log(decay),
                  rotation=rotation, radius_before_rescaling=radius, rescaled_to_cap=bool(rescaled),
                  radius=spectral_radius(A), norm2=float(np.linalg.norm(A, 2)),
                  leading_singular_values=singular[:d+2])
    return model, record


# ---------------------------------------------------------------------------
# The iteration (fit document, Section 5.3)

def fit(data, model, cfg, history=None, guess=None, pause_after=None, deadline=None, checkpoint=None, log=print):
    """Iterate trajectory inference, recurrence update and observation update.

    ``history`` continues an earlier run.  ``pause_after`` and ``deadline``
    interrupt the run so that a later call can continue it; they do not end
    the fit.

    Stopping.  The agreed rule (fit document Eq. stop) is checked after every
    iteration and the first iteration at which it holds is recorded.  The fit
    then runs on until each of the last ``em_window`` evidence gains is below
    ``em_strict_absolute_tolerance`` (Eq. strict), or to the iteration limit.

    Returns the model for which the last evidence was computed, the final
    trajectory approximation (None when interrupted), a record, and the best
    available starting trajectory for the returned model.
    """
    rule = policy(cfg["em_tolerance"], cfg["em_window"], cfg["em_min_iterations"])
    strict = cfg["em_strict_absolute_tolerance"]
    max_rho = cfg["max_rho"]
    if not 0 < max_rho < 1:
        raise ValueError("max_rho must lie strictly between zero and one.")
    if spectral_radius(model["A"]) >= max_rho:
        raise ValueError("The starting A violates the cap on its largest eigenvalue magnitude.")
    limit = cfg["em_max_iterations"]
    state = dict(evidence=[], states=[], dynamics=[], seconds=[], agreed_rule_first_met=None)
    if history is not None:
        state = {k: (list(history[k]) if isinstance(history[k], list) else history[k]) for k in state}
    evidence, records, dynamics, seconds = [state[k] for k in ("evidence", "states", "dynamics", "seconds")]
    post = None
    reason = None
    variance = None
    warm = False
    while True:
        if len(evidence) >= limit:
            reason = "iteration_limit"
            break
        if pause_after is not None and len(evidence) >= pause_after:
            reason = "paused"
            break
        started = time.monotonic()
        try:
            check_time(deadline)
            # The first inference of a call starts without the previous variances
            # (and after a restart from an older trajectory), so it may take more passes.
            post = smooth(data, model, x0=guess, v0=variance,
                          max_newton=cfg["state_max_steps"]*(1 if warm else 5), tol=cfg["state_tolerance"],
                          tol_v=cfg["state_variance_tolerance"], order=cfg["quadrature_nodes"],
                          chunk=cfg["state_chunk_bins"], deadline=deadline)
        except TimeLimit:
            reason = "time_limit"
            post = None
            break
        warm = True
        evidence.append(float(post["evidence"]))
        records.append({k: post[k] for k in ("converged", "iterations", "backtracks", "gradient_max",
                                              "newton_step_max", "variance_change_max",
                                              "damping_last", "damping_min")})
        if not post["converged"]:
            reason = "state_solver_failure"
            break
        if state["agreed_rule_first_met"] is None and assess(evidence, records, rule)["converged"]:
            state["agreed_rule_first_met"] = len(evidence)
        if state["agreed_rule_first_met"] is not None:
            gains = np.abs(np.diff(evidence[-(rule["window"]+1):]))
            if len(gains) == rule["window"] and bool(np.all(gains < strict)):
                reason = "evidence_flat"
                break
        if len(evidence) >= limit:
            reason = "iteration_limit"
            break
        model, offset = recentre(post, model)
        guess = post["x"]
        variance = post["v"]
        try:
            A, dynamics_info, L = dynamics_step(post, model["A"], cfg["ridge_A"], max_rho)
            moved = change_coordinates(post, L)
            candidate = dict(model, A=A, C=model["C"]@L)
            candidate, observation_info = observation_step(
                data, moved, candidate, cfg["observation_newton_steps"], cfg["ridge_C"], cfg["ridge_gamma"],
                cfg["quadrature_nodes"], cfg["gamma_min"], cfg["observation_chunk_bins"], deadline)
        except TimeLimit:
            # The evidence of this iteration has no matching update: drop it so a later run repeats it.
            evidence.pop()
            records.pop()
            if state["agreed_rule_first_met"] is not None and state["agreed_rule_first_met"] > len(evidence):
                state["agreed_rule_first_met"] = None
            reason = "time_limit"
            post = None
            break
        post = moved
        guess = post["x"]
        model = candidate
        dynamics.append(dict(dynamics_info, observation_newton_steps=observation_info["newton_steps"],
                             recentring_offset=offset))
        seconds.append(time.monotonic()-started)
        gain = evidence[-1]-evidence[-2] if len(evidence) > 1 else float("nan")
        log(f"EM {len(evidence):3d}  evidence {evidence[-1]:.9g}  gain {gain:9.3f}  rho {dynamics_info['radius']:.7f}  "
            f"norm2 {np.linalg.norm(model['A'], 2):.6f}  passes {records[-1]['iterations']:2d}  "
            f"{seconds[-1]:.1f} s")
        if checkpoint:
            checkpoint(len(evidence), model, state, post["x"])
    assessment = assess(evidence, records, rule) if evidence else None
    met = state["agreed_rule_first_met"] is not None
    converged = bool(met and assessment["converged"] and reason in ("evidence_flat", "iteration_limit"))
    info = dict(state, converged=converged, stopping_reason=reason, iterations=len(evidence),
                strict_rule_met=reason == "evidence_flat", strict_absolute_tolerance=strict,
                convergence_policy=rule, convergence_assessment=assessment, max_rho=max_rho,
                noise_covariance="identity", initial_state="zero mean, stationary covariance",
                observation="Bernoulli with absolute refractory time, log intensity not clipped",
                inference="variational Gaussian", evidence_kind="lower bound on the log evidence",
                updates="recentring; parameter-expanded recurrence update; per-neuron Newton update",
                method="generalized EM; exact Gaussian average for silent bins, "
                       f"{cfg['quadrature_nodes']}-node Gauss-Hermite quadrature for bins with a spike")
    return model, post, info, guess
