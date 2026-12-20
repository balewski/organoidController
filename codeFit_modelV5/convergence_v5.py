"""Stopping rule of the fit; fit document Eq. (stop).  Copied from V4 ``convergence_v4.py``.

A fit has converged when it has run at least ``minimum_iterations`` and each
of the last ``window`` relative changes of the evidence is below the tolerance.
The rule looks only at the final window, never at an earlier quiet stretch.
"""
import math
import numpy as np

VERSION = 'idleV5_em_1'


def policy(tolerance, window, minimum_iterations):
    if isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('EM tolerance must be finite and positive')
    if any(type(x) is not int or x < 1 for x in (window, minimum_iterations)):
        raise ValueError('EM window and minimum iterations must be positive integers')
    if minimum_iterations < window + 1:
        raise ValueError('EM minimum iterations must cover the evidence-change window')
    return dict(version=VERSION, relative_tolerance=float(tolerance),
                window=window, minimum_iterations=minimum_iterations)


def assess(evidence, states, rule):
    """Judge the evidence trace.  ``states`` holds one trajectory-search record per iteration."""
    expected = policy(rule['relative_tolerance'], rule['window'], rule['minimum_iterations'])
    if rule != expected:
        raise ValueError('Unknown or incomplete EM convergence policy')
    values = np.asarray(evidence, dtype=float)
    finite = values.ndim == 1 and bool(np.isfinite(values).all())
    valid = finite and len(states) == len(values) and all(s.get('converged') is True for s in states)
    enough = len(values) >= rule['minimum_iterations'] and len(values) > rule['window']
    changes = np.diff(values)/(1+abs(values[:-1])) if finite else np.array([])
    tail = changes[-rule['window']:]
    settled = valid and enough and bool(np.all(abs(tail) < rule['relative_tolerance']))
    return dict(policy=dict(rule), converged=bool(settled), iterations=len(values),
                state_history_valid=bool(valid), sufficient_history=bool(enough),
                maximum_relative_change=float(max(abs(tail))) if len(tail) else None,
                signed_window_change=float(sum(tail)) if len(tail) else None,
                decreasing_changes=int(sum(tail < 0)),
                status='evidence_stable' if settled else
                ('numerically_invalid' if not valid else
                 ('insufficient_history' if not enough else 'evidence_unsettled')))
