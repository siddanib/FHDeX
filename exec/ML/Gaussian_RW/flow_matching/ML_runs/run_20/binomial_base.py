"""
Nbar-dependent base source for the face flow model (pure torch / numpy, no model code).

Instead of a constant Student-t base, each face draws its base value from a symmetric binomial whose number of
trials follows the local density, so the base is coarse at small Nbar and tends to N(0, 1) as Nbar grows:
    Nbar = (N_L + N_R) / 2  (current snapshot),   M = floor(Nbar + 1/2),   B ~ Binomial(M, 1/2),
    x0   = (2B - M + U(-1, 1)) / sqrt(M + 1/3)           (M >= 1),
    x0   ~ N(0, 1)                                       (M = 0, i.e. Nbar < 1/2).
The atoms 2B - M are 2 apart; the uniform jitter fills each cell (a discrete base could not change probabilities
under a deterministic ODE) and adds variance 1/3, hence the normalization: mean 0, variance 1, symmetric, excess
kurtosis -2/M (atoms) -> 0. Training and inference must use the same rule on the same current-snapshot counts.

Cell model (multinomial_n): the base is the free-particle multinomial of the cell's own count, mapped linearly into the
tangent coordinates (a, s) of the sphere chart at the free centre mu0 = sqrt(p0, p0, 1 - 2 p0):
    M = floor(N_i + 1/2),   (b_L, b_R, b_stay) ~ Multinomial(M; p0, p0, 1 - 2 p0),   d_j = b_j + U_j(-1/2, 1/2) - M p0  (j = L, R),
    d_stay = -d_L - d_R,    x = W [sum_k e_k d_k / sqrt(M p_k)]  (e_k = components of the tangent basis e_a, e_s at mu0),
    x ~ N(0, I_2)           (M = 0).
Without the jitter the bracket has mean 0 and covariance I exactly (the multinomial covariance is isotropic in the chart);
W = C^{-1/2} removes the extra covariance C - I of the jitter, so x has mean 0 and covariance I. The atoms (b_L, b_R)
are the lattice of departure counts; s is skewed (few departures at small M), a is symmetric.
"""
import numpy as np
import torch

STUDENT_T = "student_t"
BINOMIAL_NBAR = "binomial_nbar"
MULTINOMIAL_N = "multinomial_n"
BASES = (STUDENT_T, BINOMIAL_NBAR, MULTINOMIAL_N)
P0_FREE = 0.05641895835477563          # free hop probability per side, dt = 0.01, dx = 1, D = 1


def trials(NL, NR):
    """M = floor(Nbar + 1/2) for real or integer counts (negative counts clamp to 0)."""
    mod = np if isinstance(NL, np.ndarray) else torch
    nbar = 0.5 * (mod.clip(NL, 0, None) + mod.clip(NR, 0, None)) if mod is np else \
        0.5 * (NL.clamp(min=0) + NR.clamp(min=0))
    return mod.floor(nbar + 0.5)


def binomial_base(NL, NR, generator=None):
    """torch: x0 with the shape of NL (float32 on NL's device)."""
    M = trials(NL, NR).float()
    B = torch.binomial(M, torch.full_like(M, 0.5), generator=generator)
    U = 2.0 * torch.rand(M.shape, device=M.device, generator=generator) - 1.0
    G = torch.randn(M.shape, device=M.device, generator=generator)
    x = (2.0 * B - M + U) / torch.sqrt(M + 1.0 / 3.0)
    return torch.where(M > 0, x, G)


def binomial_base_np(NL, NR, rng):
    """numpy twin of binomial_base (float64)."""
    M = trials(np.asarray(NL, dtype=np.float64), np.asarray(NR, dtype=np.float64)).astype(np.int64)
    B = rng.binomial(M, 0.5)
    U = rng.uniform(-1.0, 1.0, size=M.shape)
    G = rng.standard_normal(M.shape)
    x = (2.0 * B - M + U) / np.sqrt(M + 1.0 / 3.0)
    return np.where(M > 0, x, G)


def _cell_map(p0):
    """2 x 2 maps from (d_L, d_R) to tangent coordinates (a, s) at mu0, per unit 1/sqrt(M), and the jitter covariance."""
    p = np.array([p0, p0, 1.0 - 2.0 * p0])
    mu = np.sqrt(p)
    stay = np.array([0.0, 0.0, 1.0])
    es = stay - stay.dot(mu) * mu
    es /= np.linalg.norm(es)
    ea = np.cross(mu, es)                           # same construction as cell_geometry.tangent_basis
    E = np.stack([ea, es])                          # (2, 3)
    S = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])   # (d_L, d_R) -> (d_L, d_R, d_stay)
    A = (E / np.sqrt(p)) @ S                        # x * sqrt(M) = A d
    return A, A @ A.T / 12.0                        # jitter: Cov(d) gains I/12, so Cov(x) gains A A^T / (12 M)


def _whiten(M, K):
    """W = (I + K / M)^{-1/2} for each M (..., 2, 2) (numpy)."""
    C = np.eye(2) + K / np.maximum(M, 1.0)[..., None, None]
    w, V = np.linalg.eigh(C)
    return V @ (V.swapaxes(-1, -2) / np.sqrt(w)[..., :, None])


def cell_multinomial_base_np(Ni, rng, p0=P0_FREE):
    """numpy: x0 (..., 2) for cell counts Ni (...)."""
    Ni = np.clip(np.asarray(Ni, dtype=np.float64), 0, None)
    M = np.floor(Ni + 0.5).astype(np.int64)
    bL = rng.binomial(M, p0)
    bR = rng.binomial(M - bL, p0 / (1.0 - p0))
    A, K = _cell_map(p0)
    d = np.stack([bL, bR], -1) + rng.uniform(-0.5, 0.5, size=M.shape + (2,)) - (M * p0)[..., None]
    x = (d @ A.T) / np.sqrt(np.maximum(M, 1))[..., None]
    x = (_whiten(M.astype(np.float64), K) @ x[..., None])[..., 0]
    return np.where((M > 0)[..., None], x, rng.standard_normal(M.shape + (2,)))


def cell_multinomial_base(Ni, generator=None, p0=P0_FREE, min_trials=0):
    """torch: x0 (..., 2) float32 on Ni's device for cell counts Ni (...). min_trials = 1 (dequantized model):
    M = max(1, floor(N + 1/2)) for every N > 0, so a dilute cell gets the one-trial base, not a Gaussian."""
    dev = Ni.device
    M = torch.floor(Ni.double().clamp(min=0) + 0.5)
    if min_trials > 0:
        M = torch.where(Ni > 0, M.clamp(min=float(min_trials)), M)
    bL = torch.binomial(M, torch.full_like(M, p0), generator=generator)
    bR = torch.binomial(M - bL, torch.full_like(M, p0 / (1.0 - p0)), generator=generator)
    A, K = _cell_map(p0)
    A = torch.as_tensor(A, dtype=torch.float64, device=dev)
    U = torch.rand(M.shape + (2,), dtype=torch.float64, device=dev, generator=generator) - 0.5
    G = torch.randn(M.shape + (2,), dtype=torch.float64, device=dev, generator=generator)
    d = torch.stack([bL, bR], -1) + U - (M * p0).unsqueeze(-1)
    x = (d @ A.T) / torch.sqrt(M.clamp(min=1)).unsqueeze(-1)
    # W(M) = (I + K/M)^{-1/2}: K is diagonal by the L/R symmetry, checked in the self test
    Kd = torch.as_tensor(np.diag(K).copy(), dtype=torch.float64, device=dev)
    x = x / torch.sqrt(1.0 + Kd / M.clamp(min=1).unsqueeze(-1))
    return torch.where((M > 0).unsqueeze(-1), x, G).float()
