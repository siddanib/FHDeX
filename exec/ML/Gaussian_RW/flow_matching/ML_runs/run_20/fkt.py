"""
Intermediate-scattering-function (F(k,t)) loss for the run_17 face model (non-interacting random walkers).

Particles: periodic system of ncells cells (dx = 1/100, dt = 0.03 dx^2), Gaussian jumps of std sqrt(dt) clamped to
+-dx, as random_walkers_pytorch.random_walk_v2. Start states: Poisson(n) particles per cell, uniform inside the cell,
then n_thermal walker steps. Face i is the left face of cell i (J > 0 left to right), dN_i = J_i - J_{i+1}.

Model rollout: every face draws x0 from Student-t(df) (independently, or with the per-cell correlation of CellNoise), the flow ODE (Euler, ode_steps, as Flow_Base.sample) maps it to
x1, and J = x1 * STD * sqrt(N_L + N_R) + MEAN * (N_L - N_R), with J = 0 noise part where N_L + N_R <= 0 (no 0.5 clamp:
that is only for the training normalisation). With limiter=True the face clamp -N_R <= J <= N_L and the donor-cell
budget are applied (face_cell_limiter; N >= 0 and mass conserved; differentiable almost everywhere). No rounding. The
encoder is evaluated once per step for the original and the mirrored window; only the decoder runs in the ODE loop.

Per-cell base noise (CellNoise, after dk_per_cell.pdf): each cell draws a correlated pair of Gaussian outflows (right,
left) and each face combines the right outflow of the cell on its left with the left outflow of the cell on its right,
which gives adjacent faces a positive correlation (the exclusion: a particle leaves its cell one way only). It is used
as a Gaussian copula: per face a unit normal z = sqrt(kappa) z_cell + sqrt(1 - kappa) z_iid, x0 = F_t4^-1(Phi(z)), so
every face's x0 is still exactly Student-t(4) and only the dependence between faces changes; kappa(N) =
sigmoid(a + b log(1 + Nbar)) with two learnable scalars (a, b) and Nbar the mean count of the face's two cells. The
correlation pattern is built from the detached counts: the gradient reaches (a, b) exactly, but not the counts through
the noise (the counts enter it through square roots, whose derivative is unbounded at empty cells).

Loss: per k-bin b and lag tau, the 2x2 covariance [[1, phi], [phi, s]] of (dN_k(0), dN_k(tau)) normalised by S(k) at
the start, phi = sum Re(A_k(tau) A_k(0)*) / sum |A_k(0)|^2, s = sum |A_k(tau)|^2 / sum |A_k(0)|^2 (A = rfft of
N - mean, sums over the modes of the bin and the replicas). Loss per (tau, b), weighted by c_b (bin_weights) and
averaged: "fisher", the Fisher-normalised MSE 1/2 d^T I d of d = (phi_m - phi_p, s_m - s_p) with the Gaussian Fisher
information I of [[1, phi], [phi, s]] evaluated on the 512-system particle targets (fixed weights, no gradient; the
quadratic part of the KL), "fisher_split", the same with the replicas split into two independent halves A, B (each
with its own same-start reference), 1/2 d_A^T I d_B: its expectation is 1/2 dbar^T I dbar exactly, so neither it nor
its gradient carries the sampling-noise term 1/2 tr(I C)/R of "fisher" (whose gradient pulls the model toward a less
noisy, i.e. less dispersive, estimator), or "kl", KL(particles || model) of the two Gaussians. The particle side is the TRUE continuation of the same start states
the model rolls out from: same estimator, same replicas, same A_k(0) (no finite-sample offset between the two sides).
"""
import math
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

DX = 1.0 / 100
DT = 0.03 * DX * DX
JUMP = math.sqrt(DT) / DX          # jump std in cell units
MEAN, STD = 0.069, 0.2537          # train_3_noise_free.py normalisation


# ------------------------------------------------------------------ base noise

def _t4_icdf(u):
    a = 4 * u * (1 - u)
    c = torch.cos(torch.arccos(torch.sqrt(a)) / 3) / torch.sqrt(a)
    return torch.sign(u - .5) * 2 * torch.sqrt((c - 1).clamp(min=0))


def normal_to_t4(z):
    """x = F_t4^-1(Phi(z)), exactly Student-t(4) for z ~ N(0, 1): value in closed form (float64), derivative
    dx/dz = phi(z) / f_t4(x) supplied explicitly (the closed form is singular at the median)."""
    with torch.no_grad():
        x = _t4_icdf(torch.special.ndtr(z.double()).clamp(1e-15, 1 - 1e-15)).to(z.dtype)
        d = torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) / (0.375 * (1 + 0.25 * x * x) ** -2.5)
    return x + d * (z - z.detach())


class CellNoise(torch.nn.Module):
    """Per-cell correlated base noise as a Student-t(4) copula (module docstring). Each cell i draws (Z1, Z2) and forms
    the outflows a_i = sqrt(N_i)(s_s Z1 + s_d Z2) (right), b_i = sqrt(N_i)(s_s Z1 - s_d Z2) (left), s_s^2 = q(1-2q)/2,
    s_d^2 = q/2, q = MEAN (one-step crossing probability); face i (cells i-1, i) gets z_cell = (a_{i-1} - b_i) / sd, a
    unit normal with Corr(z_cell_i, z_cell_{i+1}) = q N_i / ((1-q) sqrt((N_{i-1}+N_i)(N_i+N_{i+1}))), zero two faces
    apart and next to an empty cell. Fixed noise per step: raw = (Z1, Z2, Z_iid), each (R, nx)."""

    def __init__(self, a=0.45, b=-0.33, q=MEAN):
        super().__init__()
        self.ab = torch.nn.Parameter(torch.tensor([float(a), float(b)]))
        self.q = q

    def kappa(self, nbar):
        return torch.sigmoid(self.ab[0] + self.ab[1] * torch.log1p(nbar))

    def draw(self, shape, gen):
        return torch.randn((3,) + tuple(shape), generator=gen, device=gen.device)

    def forward(self, N, raw):
        """N (R, nx) current counts, raw (3, R, nx) -> x0 (R*nx,)."""
        q, (Z1, Z2, Zi) = self.q, raw
        Np = N.detach().clamp(min=0.0)
        Nl = torch.roll(Np, 1, dims=1)                                  # cell i-1, left of face i
        s_s, s_d = math.sqrt(q * (1 - 2 * q) / 2), math.sqrt(q / 2)
        w = torch.sqrt(Np)
        xi = torch.roll(w * (s_s * Z1 + s_d * Z2), 1, dims=1) - w * (s_s * Z1 - s_d * Z2)
        var = q * (1 - q) * (Nl + Np)
        z_cell = xi / torch.sqrt(var.clamp(min=1e-12))
        k = self.kappa(0.5 * (Nl + Np))
        z = torch.where(var > 0, torch.sqrt(k) * z_cell + torch.sqrt(1 - k) * Zi, Zi)
        return normal_to_t4(z).flatten()


# ------------------------------------------------------------------ particles

def poisson_start(n, ncells, R, gen, n_thermal=50):
    """Positions (cell units) of R systems: Poisson(n) per cell, uniform in the cell, n_thermal steps.
    Returns (u, rep): flat positions in [0, ncells) and replica index."""
    dev = gen.device
    cnt = torch.poisson(torch.full((R, ncells), float(n), device=dev), generator=gen).long()
    rep = torch.repeat_interleave(torch.arange(R, device=dev), cnt.sum(1))
    cell = torch.repeat_interleave(torch.arange(ncells, device=dev).repeat(R), cnt.flatten())
    u = cell + torch.rand(cell.shape, device=dev, generator=gen)
    for _ in range(n_thermal):
        u, _ = _move(u, ncells, gen)
    return u, rep


def _move(u, ncells, gen):
    """One walker step; returns new positions and the face index crossed (+1 / -1 / 0 sign in crossing)."""
    jump = torch.clamp(JUMP * torch.randn(u.shape, device=u.device, generator=gen), -(1 - 1e-6), 1 - 1e-6)
    c0 = torch.floor(u)
    v = u + jump
    d = (torch.floor(v) - c0).long()                       # -1, 0, +1 (|jump| < 1 cell)
    v = torch.remainder(v, ncells)
    v = torch.where(v >= ncells, v - ncells, v)            # float32: remainder of a tiny negative v can round to ncells
    return v, (c0.long(), d)


def walk(u, rep, R, ncells, steps, gen):
    """Density (steps+1, R, ncells), face currents (steps, R, ncells) and final positions of the particle system."""
    def dens(u):
        out = torch.zeros(R * ncells, device=u.device)
        return out.index_add_(0, rep * ncells + torch.floor(u).long() % ncells, torch.ones_like(u)).view(R, ncells)
    N, J = [dens(u)], []
    for _ in range(steps):
        u, (c0, d) = _move(u, ncells, gen)
        face = torch.where(d > 0, (c0 + 1) % ncells, c0)    # right move crosses face c0+1, left move face c0
        f = torch.zeros(R * ncells, device=u.device)
        J.append(f.index_add_(0, rep * ncells + face, d.float()).view(R, ncells))
        N.append(dens(u))
    return torch.stack(N), (torch.stack(J) if J else torch.zeros(0, R, ncells, device=u.device)), u


def particle_windows(n, ncells, R, L, T, gen):
    """True history and continuation: N (L+T+1, R, ncells), J (L+T, R, ncells); the start state is N[L]."""
    u, rep = poisson_start(n, ncells, R, gen)
    return walk(u, rep, R, ncells, L + T, gen)[:2]


def start_states(n, ncells, R, L, T, gen):
    """Rollout inputs and particle reference: hist_N (R, L+1, nx), hist_F (R, L, nx), continuation (T+1, R, nx)."""
    N, J = particle_windows(n, ncells, R, L, T, gen)
    return N[:L + 1].permute(1, 0, 2).contiguous(), J[:L].permute(1, 0, 2).contiguous(), N[L:].contiguous()


# ------------------------------------------------------------------ model

def student_t(shape, df, gen):
    """Student-t(df) from normals only (df even), so that a torch.Generator fixes it."""
    z = torch.randn(shape, device=gen.device, generator=gen)
    chi2 = (torch.randn((int(df),) + tuple(shape), device=gen.device, generator=gen) ** 2).sum(0)
    return z / torch.sqrt(chi2 / df)


def encode(flow, src_N, src_F):
    mN = flow.encoder_N(flow.pos_enc(flow.input_N_proj(src_N))) + flow.type_embed(flow.type_N)
    mF = flow.encoder_F(flow.pos_enc(flow.input_F_proj(src_F))) + flow.type_embed(flow.type_F)
    return torch.cat([mN, mF], dim=-2)


def decode(flow, tgt, memory, t):
    return flow.out(flow.decoder(flow.target_proj(tgt) + flow.time_enc(t), memory))


def _euler_step(flow, x, mem_o, mem_r, t, dt):
    with torch.device(x.device):       # checkpoint recomputation runs in a thread without the default device
        return x + dt * 0.5 * (decode(flow, x, mem_o, t) - decode(flow, -x, mem_r, t))   # = Flow_Transformer.forward


def flow_sample(flow, x0, src_N, src_F, ode_steps, ckpt=False):
    mem_o = encode(flow, src_N, src_F)
    mem_r = encode(flow, src_N.flip(dims=[-1]), -src_F)
    dt, x = 1.0 / ode_steps, x0
    for i in range(ode_steps):
        t = torch.full_like(x0, i * dt)
        x = checkpoint(_euler_step, flow, x, mem_o, mem_r, t, dt, use_reentrant=False) if ckpt \
            else _euler_step(flow, x, mem_o, mem_r, t, dt)
    return x


def _fluxes(flow, hist_N, hist_F, x0, ode_steps, n_scale, ckpt):
    """hist_N (R, L+1, nx), hist_F (R, L, nx), x0 (R*nx,) -> J (R, nx); window of face i = (N_{i-1}, N_i)."""
    with torch.device(hist_N.device):   # checkpoint recomputation runs in a thread without the default device
        return _fluxes_body(flow, hist_N, hist_F, x0, ode_steps, n_scale, ckpt)


def _fluxes_body(flow, hist_N, hist_F, x0, ode_steps, n_scale, ckpt):
    R, Lp1, nx = hist_N.shape
    N_win = torch.stack([torch.roll(hist_N, 1, dims=-1), hist_N], -1).permute(0, 2, 1, 3).reshape(R * nx, Lp1, 2)
    F_win = hist_F.permute(0, 2, 1).reshape(R * nx, Lp1 - 1, 1)
    NL, NR = N_win[:, -1, 0], N_win[:, -1, 1]
    x1 = flow_sample(flow, x0.view(-1, 1, 1), N_win / n_scale, F_win / n_scale, ode_steps, ckpt)[:, 0, 0]
    S = NL + NR
    noise = torch.where(S > 0, x1 * STD * torch.sqrt(torch.clamp(S, min=1e-12)), torch.zeros_like(x1))
    return (noise + MEAN * (NL - NR)).view(R, nx)


def face_cell_limiter(J, N):
    """Face clamp -N_R <= J <= N_L (N_L = cell i-1, N_R = cell i), then the donor-cell budget (a cell cannot give
    away more than it holds: its two outflows are scaled down together); returns (J, N_new), N_new >= 0, mass
    conserved."""
    J = torch.minimum(torch.maximum(J, -N), torch.roll(N, 1, dims=1))
    oR = torch.clamp(torch.roll(J, -1, dims=1), min=0.0)                 # outflow of cell i through face i+1
    oL = torch.clamp(-J, min=0.0)                                        # outflow of cell i through face i
    out = oL + oR
    lim = out > N
    theta = torch.where(lim, N / out.clamp(min=1e-12), torch.ones_like(N))
    oL = theta * oL
    oR = torch.where(lim, (N - oL).clamp(min=0.0), oR)
    J = torch.roll(oR, 1, dims=1) - oL
    return J, (N - oL - oR).clamp(min=0.0) + torch.roll(oR, 1, dims=1) + torch.roll(oL, -1, dims=1)


def rollout(flow, hist_N, hist_F, steps, ode_steps, n_scale, df=4.0, gen=None, x0s=None, grad=False, limiter=True,
            noise=None):
    """Closed-loop rollout from true histories; returns (states (steps+1, R, nx), base noise list, fraction of
    faces changed by the limiter). noise: None (iid Student-t(df)) or a CellNoise; x0s replays the returned noise
    (for a CellNoise the raw normals, from which x0 is rebuilt with the current kappa)."""
    R, _, nx = hist_N.shape
    N, states, used, n_lim = hist_N[:, -1], [hist_N[:, -1]], [], 0
    for k in range(steps):
        if noise is None:
            x0 = x0s[k] if x0s is not None else student_t((R * nx,), df, gen)
            used.append(x0)
        else:
            raw = x0s[k] if x0s is not None else noise.draw((R, nx), gen)
            used.append(raw)
            x0 = noise(N, raw)
        J = checkpoint(_fluxes, flow, hist_N, hist_F, x0, ode_steps, n_scale, True, use_reentrant=False) if grad \
            else _fluxes(flow, hist_N, hist_F, x0, ode_steps, n_scale, False)
        if limiter:
            J_raw = J
            J, N = face_cell_limiter(J, N)
            n_lim += (J != J_raw).sum().item()
        else:
            N = N + J - torch.roll(J, -1, dims=1)
        hist_N = torch.cat([hist_N[:, 1:], N.unsqueeze(1)], 1)
        hist_F = torch.cat([hist_F[:, 1:], J.unsqueeze(1)], 1)
        states.append(N)
    return torch.stack(states), used, n_lim / (steps * R * nx)


# ------------------------------------------------------------------ statistics and loss

def kbin_index(nx, nbins, device=None):
    """rfft mode -> bin over (0, pi] (-1 = k = 0, unused)."""
    k = 2 * math.pi * torch.arange(nx // 2 + 1, device=device) / nx
    idx = torch.clamp((k / math.pi * nbins).long(), max=nbins - 1)
    idx[k <= 0] = -1
    return idx


def bin_sums(states, idx, nbins):
    """states (T+1, R, nx) -> cross, sq (T+1, nb): sums over replicas and bin modes of Re(A_tau A_0*), |A_tau|^2."""
    A = torch.fft.rfft(states - states[0].mean(-1, keepdim=True), dim=-1)
    cross = (A * torch.conj(A[0:1])).real.sum(1)
    sq = (A.real ** 2 + A.imag ** 2).sum(1)
    onehot = torch.zeros(idx.shape[0], nbins, dtype=cross.dtype, device=cross.device)
    ok = idx >= 0
    onehot[torch.nonzero(ok).squeeze(1), idx[ok]] = 1.0
    return cross @ onehot, sq @ onehot


def ratios(cross, sq):
    return cross[1:] / sq[0:1], sq[1:] / sq[0:1]


def gauss_kl(phi_p, s_p, phi_m, s_m, eps=1e-6):
    det_m = torch.clamp(s_m - phi_m ** 2, min=eps)
    det_p = torch.clamp(s_p - phi_p ** 2, min=eps)
    return 0.5 * ((s_m - 2 * phi_m * phi_p + s_p) / det_m - 2.0 + torch.log(det_m) - torch.log(det_p))


def fisher_weights(phi_p, s_p, eps=1e-6):
    """Gaussian Fisher information of [[1, phi], [phi, s]] in (phi, s): (I_pp, I_ps, I_ss) = ((s + phi^2), -phi,
    1/2) / Delta^2, Delta = s - phi^2 (evaluated on the particle targets)."""
    D2 = torch.clamp(s_p - phi_p ** 2, min=eps) ** 2
    return (s_p + phi_p ** 2) / D2, -phi_p / D2, 0.5 / D2


def fisher_mse(phi_p, s_p, phi_m, s_m, W):
    """1/2 d^T I d, d = (phi_m - phi_p, s_m - s_p), elementwise (T, nb)."""
    dp, ds = phi_m - phi_p, s_m - s_p
    return 0.5 * (W[0] * dp ** 2 + 2 * W[1] * dp * ds + W[2] * ds ** 2)


def fisher_cross(phi_p, s_p, phi_m, s_m, W):
    """Split-half Fisher, elementwise (T, nb): 1/2 d_A^T I d_B (symmetrised), arguments are (half A, half B) pairs."""
    pa, pb = phi_m[0] - phi_p[0], phi_m[1] - phi_p[1]
    sa, sb = s_m[0] - s_p[0], s_m[1] - s_p[1]
    return 0.5 * (W[0] * pa * pb + W[1] * (pa * sb + sa * pb) + W[2] * sa * sb)


def bin_weights(phi_p):
    """c_b proportional to 1 / <I(phi) (phi ln phi)^2>_tau (I = (1+phi^2)/(1-phi^2)^2): equal weight of relative
    decay-rate errors in every bin; normalised to mean 1."""
    p = torch.clamp(phi_p.double(), 1e-3, 1 - 1e-9)
    info = ((1 + p ** 2) / (1 - p ** 2) ** 2 * (p * torch.log(p)) ** 2).mean(0)
    c = 1.0 / info
    return (c / c.mean()).to(phi_p.dtype)


def particle_targets(n, ncells, R, T, nbins, gen, chunk=64):
    """(phi_p, s_p) (T, nb) from R independent particle systems (start rule of poisson_start); used for the bin
    weights c_b and for diagnostics (the loss itself uses the continuations of its own start states)."""
    idx = kbin_index(ncells, nbins, device=gen.device)
    cross = sq = 0.0
    for r0 in range(0, R, chunk):
        N, _ = particle_windows(n, ncells, min(chunk, R - r0), 0, T, gen)
        c, q = bin_sums(N.double(), idx, nbins)
        cross, sq = cross + c, sq + q
    phi, s = ratios(cross, sq)
    return phi.float(), s.float()


def dyn_loss(phi_p, s_p, phi_m, s_m, cb, loss="fisher", W=None):
    """c_b-weighted mean over (tau, b) of the Fisher-normalised MSE (W from fisher_weights), of the split-half Fisher
    (arguments are then (half A, half B) pairs) or of the Gaussian KL."""
    if loss == "fisher":
        e = fisher_mse(phi_p, s_p, phi_m, s_m, W)
    elif loss == "fisher_split":
        e = fisher_cross(phi_p, s_p, phi_m, s_m, W)
    else:
        e = gauss_kl(phi_p, s_p, phi_m, s_m)
    return (e * cb).mean()


def dyn_loss_backward(flow, chunks, steps, ode_steps, n_scale, gen, idx, nbins, cb, loss="fisher", W=None,
                      limiter=True, weight=1.0, backward=True, noise=None):
    """F(k,t) loss (dyn_loss) of the rollout statistics against the particle continuations of the same starts;
    chunks: list of (hist_N, hist_F, continuation) at one density (start_states). Phase 1: no-graph rollouts,
    aggregate (phi_m, s_m) and the loss gradient in (phi_m, s_m); phase 2: replay each chunk with the same noise and
    back-propagate the linear surrogate (exact gradient of the aggregate loss, memory of one chunk). For
    "fisher_split" the chunks alternate between the halves A (even) and B (odd), so their number must be even.
    Returns (loss, phi_m, s_m, phi_p, s_p, limited-face fraction), the statistics pooled over all chunks."""
    H = 2 if loss == "fisher_split" else 1
    assert len(chunks) % H == 0, "fisher_split needs an even number of chunks"
    saved, lim, acc = [], [], [[0.0] * 4 for _ in range(H)]     # per half: cross, sq (model), cross_p, sq_p
    with torch.no_grad():
        for j, (hN, hF, Np) in enumerate(chunks):
            st, x0s, fl = rollout(flow, hN, hF, steps, ode_steps, n_scale, gen=gen, limiter=limiter, noise=noise)
            lim.append(fl)
            saved.append(x0s)
            acc[j % H] = [a + v for a, v in zip(acc[j % H], bin_sums(st, idx, nbins) + bin_sums(Np, idx, nbins))]
    den = [a[1][0:1] for a in acc]                         # = sq_p[0:1]: same start states
    pp = [ratios(a[2], a[3]) for a in acc]
    phi_m = [(a[0][1:] / d).clone().requires_grad_(True) for a, d in zip(acc, den)]
    s_m = [(a[1][1:] / d).clone().requires_grad_(True) for a, d in zip(acc, den)]
    if H == 2:
        L = dyn_loss([p[0] for p in pp], [p[1] for p in pp], phi_m, s_m, cb, loss, W)
    else:
        L = dyn_loss(pp[0][0], pp[0][1], phi_m[0], s_m[0], cb, loss, W)
    if backward:
        gr = torch.autograd.grad(L, phi_m + s_m)
        for j, ((hN, hF, _), x0s) in enumerate(zip(chunks, saved)):
            h = j % H
            st, _, _ = rollout(flow, hN, hF, steps, ode_steps, n_scale, x0s=x0s, grad=True, limiter=limiter,
                               noise=noise)
            c, q = bin_sums(st, idx, nbins)
            (weight * ((gr[h] * c[1:] / den[h]).sum() + (gr[H + h] * q[1:] / den[h]).sum())).backward()
    tot = [sum(a[i] for a in acc) for i in range(4)]
    phi_mt, s_mt = ratios(tot[0], tot[1])
    phi_pt, s_pt = ratios(tot[2], tot[3])
    return L.item(), phi_mt, s_mt, phi_pt, s_pt, float(np.mean(lim))
