"""Banded precision of the latent trajectory and selected blocks of its inverse.

Copied from V4 ``banded_v4.py`` (itself from codeV2) without change of the
numerics.  The precision of the trajectory X = (x_0, ..., x_{T-1}) is block
tridiagonal with d x d blocks; fit document Section 3.
"""
import numpy as np


def build_banded_precision(A, sigma0_inv, H_obs):
    """Lower-banded precision (shape (2d, Td)) for ``cholesky_banded(lower=True)``.

    Diagonal blocks D_t and subdiagonal blocks -A:
      D_0     = sigma0_inv + A^T A + H_obs[0]
      D_t     = I + A^T A + H_obs[t]      (1 <= t <= T-2)
      D_{T-1} = I + H_obs[T-1]
    """
    T, d, _ = H_obs.shape
    ata = A.T @ A
    eye_d = np.eye(d, dtype=np.float64)

    D = H_obs.copy()
    if T == 1:
        D[0] += sigma0_inv
    else:
        D[0] += sigma0_inv + ata
        if T > 2:
            D[1:-1] += eye_d + ata
        D[-1] += eye_d

    ab = np.zeros((2 * d, T * d), dtype=np.float64)
    col_base = np.arange(T, dtype=np.int64) * d
    for j in range(d):
        cols = col_base + j
        for i in range(j, d):
            ab[i - j, cols] = D[:, i, j]

    if T > 1:
        col_base_sub = np.arange(T - 1, dtype=np.int64) * d
        for j in range(d):
            cols = col_base_sub + j
            for i in range(d):
                ab[d + i - j, cols] = -A[i, j]

    return ab


def extract_posterior_moments(L_banded, T, d, compute_lag1=True):
    """Return log det of the precision, Cov(x_t) and Cov(x_{t+1}, x_t) from its Cholesky factor."""
    logdet_lambda = 2.0 * float(np.sum(np.log(np.maximum(L_banded[0, :], 1e-30))))

    # Block-bidiagonal blocks L_{t,t} (T, d, d) and L_{t+1,t} (T-1, d, d)
    L_tt = np.zeros((T, d, d), dtype=np.float64)
    col_base = np.arange(T, dtype=np.int64) * d
    for j in range(d):
        cols = col_base + j
        for i in range(j, d):
            L_tt[:, i, j] = L_banded[i - j, cols]

    L_sub = np.zeros((max(T - 1, 0), d, d), dtype=np.float64)
    if T > 1:
        col_base_sub = np.arange(T - 1, dtype=np.int64) * d
        for j in range(d):
            cols = col_base_sub + j
            for i in range(d):
                L_sub[:, i, j] = L_banded[d + i - j, cols]

    L_tt_inv = np.linalg.inv(L_tt)
    del L_tt
    # S_t = L_{t,t}^{-T} L_{t,t}^{-1}
    S_t = np.einsum('tki,tkj->tij', L_tt_inv, L_tt_inv)

    if T == 1:
        return logdet_lambda, S_t, (np.zeros((0, d, d), dtype=np.float64) if compute_lag1 else None)

    # U_t = L_{t,t}^{-T} L_{t+1,t}^T
    U_t = np.einsum('tki,tjk->tij', L_tt_inv[:-1], L_sub)
    del L_tt_inv, L_sub

    # Doubling recursion for P_{t,t} = S_t + U_t P_{t+1,t+1} U_t^T
    P_diag = S_t
    A_step = np.zeros((T, d, d), dtype=np.float64)
    A_step[:-1] = U_t
    for k in range(40):
        h = 1 << k
        if h >= T:
            break
        A_cur = A_step[:-h]
        P_diag[:-h] = P_diag[:-h] + (A_cur @ P_diag[h:] @ np.swapaxes(A_cur, 1, 2))
        A_step[:-h] = A_cur @ A_step[h:]
        if float(np.max(np.abs(A_step[:-h]))) < 1e-6:
            break

    P_diag = 0.5 * (P_diag + np.swapaxes(P_diag, 1, 2))
    if not compute_lag1:
        return logdet_lambda, P_diag, None
    P_lag1 = -np.einsum('tik,tjk->tij', P_diag[1:], U_t)  # P_{t+1,t} = -P_{t+1,t+1} U_t^T
    return logdet_lambda, P_diag, P_lag1


def posterior_moments_torch(L_banded, T, d, device):
    """Same as ``extract_posterior_moments`` with the block algebra on ``device``.

    Returns the log determinant and torch tensors Cov(x_t), Cov(x_{t+1}, x_t).
    """
    import torch
    logdet_lambda = 2.0 * float(np.sum(np.log(np.maximum(L_banded[0, :], 1e-30))))
    L_tt = np.zeros((T, d, d), dtype=np.float64)
    col_base = np.arange(T, dtype=np.int64) * d
    for j in range(d):
        cols = col_base + j
        for i in range(j, d):
            L_tt[:, i, j] = L_banded[i - j, cols]
    L_sub = np.zeros((max(T - 1, 0), d, d), dtype=np.float64)
    if T > 1:
        col_base_sub = np.arange(T - 1, dtype=np.int64) * d
        for j in range(d):
            cols = col_base_sub + j
            for i in range(d):
                L_sub[:, i, j] = L_banded[d + i - j, cols]
    L_tt = torch.as_tensor(L_tt, device=device)
    L_sub = torch.as_tensor(L_sub, device=device)
    eye = torch.eye(d, dtype=torch.float64, device=device).expand(T, d, d)
    L_tt_inv = torch.linalg.solve_triangular(L_tt, eye, upper=False)
    P_diag = torch.einsum('tki,tkj->tij', L_tt_inv, L_tt_inv)
    if T == 1:
        return logdet_lambda, P_diag, torch.zeros((0, d, d), dtype=torch.float64, device=device)
    U_t = torch.einsum('tki,tjk->tij', L_tt_inv[:-1], L_sub)
    del L_tt_inv, L_sub, L_tt
    A_step = torch.zeros((T, d, d), dtype=torch.float64, device=device)
    A_step[:-1] = U_t
    for k in range(40):
        h = 1 << k
        if h >= T:
            break
        A_cur = A_step[:-h]
        P_diag[:-h] = P_diag[:-h] + A_cur @ P_diag[h:] @ A_cur.transpose(1, 2)
        A_step[:-h] = A_cur @ A_step[h:]
        if float(A_step[:-h].abs().max()) < 1e-6:
            break
    P_diag = 0.5 * (P_diag + P_diag.transpose(1, 2))
    P_lag1 = -torch.einsum('tik,tjk->tij', P_diag[1:], U_t)
    return logdet_lambda, P_diag, P_lag1
