"""Spike probability of one bin in the idle V5 model, without clipping.

For an eligible bin, P(spike) = 1 - exp(-Lambda) with Lambda = Delta lambda_ref exp(eta)
(V5 Eq. rate and Eq. spikes; fit document Eqs. ell, score, curv).  Every function
takes ``logdt`` = ln(Delta lambda_ref).  Numerics copied from V4 ``observations_v4.py``.
"""
import numpy as np
from scipy.signal import lfilter


def histories(y, K, alpha):
    """History R and eligibility E from binary spikes y of shape (bins, units).

    R[n+1] = alpha R[n] + y[n] with R[0] = 0.  E[n] is False for the K-1 bins
    after a spike and True otherwise.  A spike in a blocked bin is an error:
    preprocessing must have removed it.
    """
    y = np.asarray(y)
    if y.ndim != 2 or not np.all((y == 0) | (y == 1)):
        raise ValueError("Binary spikes of shape (bins, units) are required.")
    r = lfilter([0., 1.], [1., -alpha], y.astype(float), axis=0)
    blocked = np.zeros(y.shape, dtype=bool)
    for k in range(1, K):
        blocked[k:] |= y[:-k] == 1
    if np.any((y == 1) & blocked):
        raise ValueError("A recorded spike lies in a blocked bin.")
    return r, ~blocked


def log_terms(eta, logdt):
    """ln P(spike) and ln P(no spike) of an eligible bin, exact within rounding."""
    z = np.asarray(eta, dtype=float)+logdt
    small = z < -18.
    huge = z > np.log(np.finfo(float).max)
    m = np.exp(np.minimum(z, np.log(np.finfo(float).max)))
    m = np.where(huge, np.inf, m)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        logp = np.log(-np.expm1(-m))
    # ln(1-exp(-m)) = ln(m) - m/2 + m^2/24 + O(m^4)
    ms = np.where(small, m, 0.)
    logp = np.where(small, z-.5*ms+ms*ms/24., logp)
    return logp, -m


def terms(eta, y, gate, logdt):
    """Log probability, its slope and its negative curvature in eta; zero in blocked bins."""
    eta, y, gate = np.broadcast_arrays(eta, y, gate)
    if np.any((y == 1) & ~gate):
        raise ValueError("A recorded spike lies in a blocked bin.")
    z = eta+logdt
    with np.errstate(over="ignore"):
        m = np.exp(z)
    lp, lq = log_terms(eta, logdt)
    ll = np.where(y == 1, lp, lq)
    small = m < 1e-4
    mm = np.minimum(m, 750.)
    a = np.exp(-mm)
    den = -np.expm1(-mm)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        sp = mm*a/den
        wp = mm*a*(mm-1+a)/(den*den)
    ms = np.where(small, m, 0.)
    sp = np.where(small, 1-ms/2+ms*ms/12, sp)
    wp = np.where(small, ms/2-ms*ms/6, wp)
    sp = np.where(m > 750., 0., sp)
    wp = np.where(m > 750., 0., wp)
    score = np.where(y == 1, sp, -m)
    weight = np.where(y == 1, wp, m)
    return np.where(gate, ll, 0.), np.where(gate, score, 0.), np.where(gate, weight, 0.)


def torch_terms(eta, y, gate, logdt):
    """Same as ``terms`` for torch tensors."""
    import torch
    z = eta+logdt
    m = torch.exp(z)
    # Finite inactive branches keep the selection free of NaN.  The silent-bin
    # term uses the true m without any ceiling.
    mm = torch.minimum(m, torch.full_like(m, 750.))
    tiny = mm < 1e-4
    safe = torch.where(tiny, torch.ones_like(mm), mm)
    a = torch.exp(-safe)
    den = -torch.expm1(-safe)
    sp = safe*a/den
    wp = safe*a*(safe-1+a)/(den*den)
    sp = torch.where(tiny, 1-mm/2+mm*mm/12, sp)
    wp = torch.where(tiny, mm/2-mm*mm/6, wp)
    sp = torch.where(m > 750, torch.zeros_like(sp), sp)
    wp = torch.where(m > 750, torch.zeros_like(wp), wp)
    logp = torch.log(-torch.expm1(-safe))
    logp = torch.where(tiny, z-mm/2+mm*mm/24, logp)
    logp = torch.where(m > 750, torch.zeros_like(logp), logp)
    spike = y == 1
    ll = torch.where(spike, logp, -m)
    score = torch.where(spike, sp, -m)
    weight = torch.where(spike, wp, m)
    zero = torch.zeros_like(ll)
    return torch.where(gate, ll, zero), torch.where(gate, score, zero), torch.where(gate, weight, zero)


def torch_log_terms(eta, logdt):
    """ln P(spike) and ln P(no spike) of an eligible bin for torch tensors."""
    import torch
    z = eta+logdt
    huge = z > 700.
    m = torch.exp(torch.where(huge, torch.zeros_like(z), z))
    series = z-m/2.+m*m/24.
    stable = torch.log(-torch.expm1(-torch.clamp(m, min=1e-300, max=750.)))
    logp = torch.where(m < 1e-4, series, stable)
    logp = torch.where(huge, torch.zeros_like(z), logp)
    logq = torch.where(huge, torch.full_like(z, -torch.inf), -m)
    return logp, logq
