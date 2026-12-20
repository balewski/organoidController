"""Idle V5 model: spikes without stimulation (V5 Sections 2 and 6).

    x[n+1] = A x[n] + eps[n],  eps ~ N(0, I_D),  x[0] ~ N(0, Sigma)
    eta[i,n] = beta[i] + C[i] x[n] - gamma[i] R[i,n]
    lambda = lambda_ref exp(clip(eta, eta_min, eta_max))
    P(spike) = E[i,n] {1 - exp(-Delta lambda)}
    R[i,n+1] = alpha R[i,n] + y[i,n];  E = 0 for K-1 bins after a spike

Order within a bin: draw spikes from x[n], R[n], E[n], then update R.
Without stimulation the latent state does not depend on the spikes, so it is
generated first.
"""
import numpy as np

from model_v5 import stationary


def latent_path(A, bins, rng, x0=None):
    """Latent states x[0..bins-1]; x[0] is a stationary draw unless given."""
    d = len(A)
    x = np.empty((bins, d))
    if d == 0:
        return x
    x[0] = rng.multivariate_normal(np.zeros(d), stationary(A)) if x0 is None else x0
    noise = rng.normal(size=(bins-1, d))
    for n in range(bins-1):
        x[n+1] = A@x[n]+noise[n]
    return x


def simulate(model, bins, seed, *, dt, K, alpha, lambda_ref=1., eta_min=-8., eta_max=6.,
             clip=True, warmup_bins=0, x0=None, chunk=20000):
    """Generate ``bins`` bins of spikes after ``warmup_bins`` discarded bins.

    Returns the spikes, the latent states and counts of unit-bins in which the
    log intensity lies outside the clipping limits.
    """
    A, C, beta, gamma = [np.asarray(model[k], dtype=float) for k in ("A", "C", "beta", "gamma")]
    N = len(beta)
    total = bins+warmup_bins
    rng = np.random.default_rng(seed)
    x = latent_path(A, total, rng, x0)
    y = np.zeros((total, N), dtype=np.uint8)
    R = np.zeros(N)
    age = np.full(N, K, dtype=np.int64)          # bins since the last spike, saturating at K
    low = high = low_eligible = high_eligible = eligible_bins = 0
    scale = dt*lambda_ref
    for left in range(0, total, chunk):
        right = min(total, left+chunk)
        base = beta+x[left:right]@C.T
        uniform = rng.random((right-left, N))
        for j in range(right-left):
            eta = base[j]-gamma*R
            eligible = age >= K
            if left+j >= warmup_bins:
                below, above = eta < eta_min, eta > eta_max
                low += int(below.sum())
                high += int(above.sum())
                low_eligible += int((below & eligible).sum())
                high_eligible += int((above & eligible).sum())
                eligible_bins += int(eligible.sum())
            if clip:
                eta = np.minimum(eta_max, np.maximum(eta_min, eta))
            with np.errstate(over="ignore"):
                p = -np.expm1(-scale*np.exp(eta))
            spike = (uniform[j] < p) & eligible
            y[left+j] = spike
            R = alpha*R+spike
            age = np.where(spike, 1, np.minimum(age+1, K))
    unit_bins = bins*N
    return dict(y=y[warmup_bins:], x=x[warmup_bins:],
                clip=dict(applied=bool(clip), unit_bins=unit_bins, eligible_unit_bins=eligible_bins,
                          below_eta_min=low, above_eta_max=high,
                          below_eta_min_eligible=low_eligible, above_eta_max_eligible=high_eligible,
                          fraction_below=low/unit_bins, fraction_above=high/unit_bins,
                          fraction_changed=(low+high)/unit_bins))


def population_counts(y, window_bins):
    """Population spike count in consecutive windows of ``window_bins`` bins."""
    usable = len(y)//window_bins*window_bins
    return y[:usable].reshape(-1, window_bins, y.shape[1]).sum(axis=(1, 2)).astype(np.int64)


def burst_starts(counts, threshold):
    """Index of the first window of each run of consecutive windows at or above the threshold."""
    above = counts >= threshold
    if not len(above):
        return np.empty(0, dtype=np.int64)
    first = np.r_[above[0], above[1:] & ~above[:-1]]
    return np.flatnonzero(first)


def burst_table(y, window_bins, threshold, dt):
    """One row per burst: a run of consecutive windows with at least ``threshold`` spikes.

    Returns the start time, the duration, the largest window count, the number
    of spikes and the fraction of units that fire at least once in the burst,
    and the intervals between successive burst starts.
    """
    counts = population_counts(y, window_bins)
    above = np.r_[False, counts >= threshold, False]
    first = np.flatnonzero(above[1:] & ~above[:-1])
    last = np.flatnonzero(~above[1:] & above[:-1])                # one past the final window of each run
    length = last-first
    peak = np.array([counts[a:b].max() for a, b in zip(first, last)], dtype=np.int64)
    spikes = np.array([counts[a:b].sum() for a, b in zip(first, last)], dtype=np.int64)
    participation = np.array([(y[a*window_bins:b*window_bins].sum(axis=0) > 0).mean() for a, b in zip(first, last)])
    seconds = window_bins*dt
    return dict(start_sec=first*seconds, duration_sec=length*seconds, peak_count=peak, spikes=spikes,
                participation=participation.astype(float), interval_sec=np.diff(first)*seconds)
