"""V5 organoid with stimulation and, optionally, plastic input gains.

Equations of docs/organoid_modelV5.tex and docs/train_RL_plant_modelV5_take1.tex.
Order within bin n:

    spikes      y[n] ~ Bernoulli(E[n] {1 - exp(-Delta lambda_ref exp(clip(eta[n])))}),
                eta[n] = beta + C x[n] - gamma R[n];   R[n+1] = alpha R[n] + y[n]
    drive       p[n] = g d[n] u[n];   d[n+1] = 1 - a_D {1 - d[n] (1 - U u[n])}
    filters     h_j[n+1] = a_j h_j[n] + (1 - a_j) p[n],   j = fast, slow
    state       x[n+1] = A x[n] + sum_a m_a[n] sum_j B0_aj h_aj[n+1] + eps[n],  eps ~ N(0, I)
    weights     phi_c = (r_c . e[n]) (l_c . f[n]),  f[n] = sum_a p_a[n] (w1 b_a1 + w2 b_a2)
                G_c = sigmoid(kappa_c . x[n] + psi z[n]),  J_c = tanh(delta G_c phi_c)
                w_c[n+1] = (1 - |J_c|) a_w w_c[n] + J_c,   m_c = 1 + rho_g w_c
                e[n+1] = a_e (e[n] + p[n]),   z[n+1] = a_z z[n] + sqrt(1 - a_z^2) xi[n]

A pulse in bin n first changes the spike probabilities of bin n+1.  Without
``plastic`` the multipliers stay at ``gain``.

All state arrays carry a leading batch shape, so many independent copies of
the organoid advance together.  Random numbers are drawn with shape
``shared`` and broadcast to the batch, which lets copies that differ only in
their input map see the same spontaneous fluctuations.
"""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov


def stationary(A):
    """Stationary covariance Sigma = A Sigma A^T + I."""
    if np.max(np.abs(np.linalg.eigvals(A))) >= 1:
        raise ValueError("Unstable latent matrix.")
    P = solve_discrete_lyapunov(A, np.eye(len(A)))
    return (P+P.T)/2


def perpendicular(nu, rng):
    """Random unit vectors perpendicular to the unit vectors ``nu`` (V5 Eq. directions)."""
    v = rng.normal(size=nu.shape)
    v -= nu*(nu*v).sum(axis=-1, keepdims=True)
    return v/np.linalg.norm(v, axis=-1, keepdims=True)


def unit_rows(C_rows):
    return C_rows/np.linalg.norm(C_rows, axis=-1, keepdims=True)


def input_directions(C_rows, zeta, perp):
    """Unit input directions b_aj = zeta c_a + sqrt(1-zeta^2) perp_aj (V5 Eq. target).

    ``C_rows`` (M, D) are the rows of C of the target units and ``perp``
    (M, 2, D) unit vectors perpendicular to them.  Returns (M, 2, D).
    """
    return zeta*unit_rows(C_rows)[:, None, :]+np.sqrt(1-zeta**2)*perp


def baseline_map(directions, chi, omega):
    """Columns of B(0): chi omega_j b_aj, shape (..., M, 2, D)."""
    return chi*np.asarray(omega)[:, None]*directions


def plasticity_draws(M, D, sigma, rng):
    """Fixed sensitivities r (M, M), unit directions l (M, D) and gate weights kappa (M, D).

    kappa_c = 0.5 l_c / sd(l_c . x), so the activity term of the gate has standard deviation 0.5.
    """
    r = rng.uniform(-1, 1, size=(M, M))
    l = rng.normal(size=(M, D))
    l /= np.linalg.norm(l, axis=1, keepdims=True)
    kappa = 0.5*l/np.sqrt(np.einsum("cd,de,ce->c", l, sigma, l))[:, None]
    return r, l, kappa


class Organoid:
    def __init__(self, fit, B0, cfg, rng, shape=(), shared=None, plastic=None):
        """``fit``: A, C, beta, gamma.  ``B0``: array broadcastable to shape+(M, 2, D).

        ``plastic``: None, or a dictionary with r, l, kappa, bbar (M, D), delta, rho_g, psi.
        """
        self.A, self.C = np.asarray(fit["A"], float), np.asarray(fit["C"], float)
        self.beta, self.gamma = np.asarray(fit["beta"], float), np.asarray(fit["gamma"], float)
        self.N, self.D = self.C.shape
        self.B0 = np.asarray(B0, float)
        self.M = self.B0.shape[-3]
        self.shape = tuple(shape)
        self.shared = self.shape if shared is None else tuple(shared)
        np.broadcast_shapes(self.shared, self.shape)
        self.rng = rng
        ms = cfg["time_step_ms"]
        self.dt = ms/1000.
        self.K = int(round(cfg["tau_abs_ms"]/ms))
        self.alpha = np.exp(-ms/cfg["history_ms"])
        self.scale = self.dt*cfg["lambda_ref_hz"]
        self.eta_min, self.eta_max = cfg["eta_min"], cfg["eta_max"]
        self.g, self.U = cfg["channel_gain"], cfg["depletion_per_pulse"]
        self.a_D = np.exp(-ms/cfg["recovery_ms"])
        self.a_h = np.exp(-ms/np.array([cfg["tau_fast_ms"], cfg["tau_slow_ms"]]))
        self.sigma = stationary(self.A)
        self.root = np.linalg.cholesky(self.sigma)
        self.gain = np.ones(self.shape+(self.M,))                          # m_a when not plastic
        self.plastic = plastic
        if plastic is not None:
            self.a_e = np.exp(-ms/cfg["tau_e_ms"])
            self.a_w = np.exp(-self.dt/cfg["tau_w_sec"])
            self.a_z = np.exp(-self.dt/cfg["tau_z_sec"])
            self.b_z = np.sqrt(1-self.a_z**2)
            self.w = np.zeros(self.shape+(self.M,))
            self.z = rng.normal(size=self.shape)
        self.reset_fast()

    def reset_fast(self):
        """Stationary latent state; empty histories, filters, traces; full availability."""
        self.x = np.broadcast_to(self.rng.normal(size=self.shared+(self.D,))@self.root.T, self.shape+(self.D,)).copy()
        self.R = np.zeros(self.shape+(self.N,))
        self.age = np.full(self.shape+(self.N,), self.K, dtype=np.int16)   # bins since the last spike, at most K
        self.d = np.ones(self.shape+(self.M,))
        self.h = np.zeros(self.shape+(self.M, 2))
        if self.plastic is not None:
            self.e = np.zeros(self.shape+(self.M,))

    def rest(self, seconds, cfg):
        """A rest without pulses, in closed form: weights decay, the slow state moves, the rest is redrawn."""
        if self.plastic is not None:
            self.w *= np.exp(-seconds/cfg["tau_w_sec"])
            rho = np.exp(-seconds/cfg["tau_z_sec"])
            self.z = rho*self.z+np.sqrt(1-rho**2)*self.rng.normal(size=self.shape)
        self.reset_fast()

    def multipliers(self):
        return self.gain if self.plastic is None else 1+self.plastic["rho_g"]*self.w

    def step(self, u=None):
        """Advance one bin.  ``u``: pulses of this bin, broadcastable to shape+(M,), or None.  Returns the spikes."""
        eta = self.beta+self.x@self.C.T-self.gamma*self.R
        np.clip(eta, self.eta_min, self.eta_max, out=eta)
        p = -np.expm1(-self.scale*np.exp(eta))
        spike = (self.rng.random(self.shared+(self.N,)) < p) & (self.age >= self.K)
        self.R = self.alpha*self.R+spike
        self.age = np.where(spike, 1, np.minimum(self.age+1, self.K)).astype(np.int16)
        drive_term = 0.
        if self.M:
            pl = self.plastic
            gain = self.multipliers()                                       # uses w[n]
            if u is None:
                self.d = 1-self.a_D*(1-self.d)
                self.h = self.a_h*self.h
                if pl is not None:
                    self.w *= self.a_w
                    self.e *= self.a_e
            else:
                drive = self.g*self.d*u
                self.d = 1-self.a_D*(1-self.d*(1-self.U*u))
                self.h = self.a_h*self.h+(1-self.a_h)*drive[..., None]
                if pl is not None:
                    f = drive@pl["bbar"]
                    phi = (self.e@pl["r"].T)*(f@pl["l"].T)
                    G = 1/(1+np.exp(-(self.x@pl["kappa"].T+pl["psi"]*self.z[..., None])))
                    J = np.tanh(pl["delta"]*G*phi)
                    self.w = (1-np.abs(J))*self.a_w*self.w+J
                    self.e = self.a_e*(self.e+drive)
            if pl is not None:
                self.z = self.a_z*self.z+self.b_z*self.rng.normal(size=self.shape)
            drive_term = np.einsum("...mjd,...mj->...d", self.B0, gain[..., None]*self.h)
        self.x = self.x@self.A.T+drive_term+self.rng.normal(size=self.shared+(self.D,))
        return spike
