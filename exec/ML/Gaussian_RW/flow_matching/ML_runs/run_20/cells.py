"""
Particle data for the cell outflow model (non-interacting walkers, the run_17/19 system).

Periodic line of ncells cells, dx = 1/100, dt = 0.03 dx^2, Gaussian jumps of std sqrt(dt) (0.173 dx) clamped to
+-dx, one move per step (fkt.py, copied from run_19). During a step cell i loses d_L particles through its left face and d_R
through its right face; arrivals are a_L(i) = d_R(i-1), a_R(i) = d_L(i+1), and N' = N + a_L + a_R - d_L - d_R.

Crossing channels, in the order of the interacting cell model (FHDeX_ishan model_reflect_cell.py):
    C = (d_L, a_L, a_R, d_R)
so the left/right mirror is a flip of the channel axis (d_L <-> d_R, a_L <-> a_R).
Time reversal of a window (exact at equilibrium by detailed balance): counts in reverse order, and the reversed
crossings of a step are the forward ones with departures and arrivals exchanged, (a_L, d_L, d_R, a_R).

P0 is the free one-step crossing probability per particle and face, q = E[jump+] / dx = (sigma/dx) / sqrt(2 pi),
computed from dx and dt (not the interacting system's constant).
"""
import math
import torch

import fkt                                   # (poisson_start, _move, DX, DT, JUMP)

DX, DT, JUMP = fkt.DX, fkt.DT, fkt.JUMP
P0 = JUMP / math.sqrt(2.0 * math.pi)         # 0.0691 for dt = 0.03 dx^2
Q_DK = 0.5 * JUMP ** 2                       # D dt / dx^2 = 0.015: long-time (DK) departure rate per particle and side
NCELLS = 185
REVERSE = (1, 0, 3, 2)                       # channel permutation of a time-reversed step


def walk(u, rep, R, ncells, steps, gen):
    """Counts N (steps+1, R, ncells) and departures d_L, d_R (steps, R, ncells) of the cell each particle leaves;
    returns (N, d_L, d_R, final positions)."""
    def dens(u):
        out = torch.zeros(R * ncells, device=u.device)
        return out.index_add_(0, rep * ncells + torch.floor(u).long() % ncells, torch.ones_like(u)).view(R, ncells)
    N, dL, dR = [dens(u)], [], []
    for _ in range(steps):
        u, (c0, d) = fkt._move(u, ncells, gen)
        cell = rep * ncells + c0 % ncells
        dL.append(torch.zeros(R * ncells, device=u.device).index_add_(0, cell, (d < 0).float()).view(R, ncells))
        dR.append(torch.zeros(R * ncells, device=u.device).index_add_(0, cell, (d > 0).float()).view(R, ncells))
        N.append(dens(u))
    z = torch.zeros(0, R, ncells, device=u.device)
    return torch.stack(N), (torch.stack(dL) if dL else z), (torch.stack(dR) if dR else z), u


def channels(dL, dR):
    """(..., ncells) departures -> (..., ncells, 4) crossings (d_L, a_L, a_R, d_R)."""
    return torch.stack([dL, torch.roll(dR, 1, dims=-1), torch.roll(dL, -1, dims=-1), dR], -1)


def window(n, ncells, R, steps, gen, n_thermal=50):
    """Poisson(n) start (uniform in cells), n_thermal walker steps, then `steps` recorded steps:
    N (steps+1, R, ncells), C (steps, R, ncells, 4), final positions and replica index."""
    u, rep = fkt.poisson_start(n, ncells, R, gen, n_thermal)
    N, dL, dR, u = walk(u, rep, R, ncells, steps, gen)
    return N, channels(dL, dR), u, rep


def reverse(N, C):
    """Time reversal of a window N (h+2, ...), C (h+1, ..., 4)."""
    return N.flip(0), C.flip(0)[..., list(REVERSE)]


def minibatch(n, h, ncells, gen, time_reversed=False):
    """One system of `ncells` cells at density n with history length h (training sample of the cell model).
    Returns, for the cells with N_i > 0 at the target step:
      hist_N (B, h+1, 1)  counts N_i at steps 0..h (oldest first),
      hist_C (B, h, 4)    crossings of steps 0..h-1,
      d      (B, 2)       target departures (d_L, d_R) of step h,
      Ni     (B,)         N_i at step h."""
    N, C, _, _ = window(n, ncells, 1, h + 1, gen)
    N, C = N[:, 0], C[:, 0]                              # (h+2, nc), (h+1, nc, 4)
    if time_reversed:
        N, C = reverse(N, C)
    hist_N = N[:h + 1].T.unsqueeze(-1)                  # (nc, h+1, 1)
    hist_C = C[:h].permute(1, 0, 2)                     # (nc, h, 4)
    d = C[h][:, [0, 3]]                                 # (nc, 2)
    Ni = N[h]
    keep = Ni > 0
    return hist_N[keep], hist_C[keep], d[keep], Ni[keep]


def dequantize(hN, hC, d, Ni, gen, sigma=1.0 / 3.0, dilute_frac=0.2, dilute_min=0.01, s_min=0.01):
    """Multiplicative-scale dequantization of training samples (one cell each): one factor s per sample multiplies the
    current and past counts, the crossings and the target departures, so continuity and the fractions d / N are
    unchanged (0 <= d <= N, valid chart target) and empty cells stay empty. s = 1 + eps / N_i, eps ~ N(0, sigma^2)
    (a count of 3 becomes 3 +- 3 sigma), clamped at s_min; a fraction dilute_frac of the samples with N_i = 1 instead
    get s log-uniform in [dilute_min, 1] (a dilute mass behaves as a scaled copy of one particle).
    Returns the scaled (hN, hC, d, Ni) and s."""
    n = Ni.double()
    s = (1.0 + sigma * torch.randn(n.shape, dtype=torch.float64, device=n.device, generator=gen) / n).clamp(min=s_min)
    lo = torch.rand(n.shape, dtype=torch.float64, device=n.device, generator=gen) < dilute_frac
    u = torch.rand(n.shape, dtype=torch.float64, device=n.device, generator=gen)
    s = torch.where(lo & (n == 1), torch.exp(u * math.log(dilute_min)), s)
    sf = s.to(hN.dtype)
    return hN * sf[:, None, None], hC * sf[:, None, None], d * sf.to(d.dtype)[:, None], Ni * sf.to(Ni.dtype), s


def start_states(n, ncells, R, L, T, gen):
    """Rollout start states with their true history and particle continuation:
    hist_N (R, L+1, ncells), hist_C (R, L, ncells, 4), continuation N (T+1, R, ncells)."""
    N, C, _, _ = window(n, ncells, R, L + T, gen)
    return N[:L + 1].permute(1, 0, 2).contiguous(), C[:L].permute(1, 0, 2, 3).contiguous(), N[L:].contiguous()


def minibatches(ns, hs, revs, ncells, gen, L=10, n_thermal=50):
    """Several training samples of the cell model from ONE batched walker run (P = len(ns) independent systems, one
    per sample, each at its own density ns[r]); sample r has history length hs[r] <= L, time reversal revs[r], and a
    random offset of its window inside the L + 1 recorded steps. Same law per sample as minibatch(); the walker cost
    is shared. Returns a list of (hist_N, hist_C, d, Ni) as minibatch()."""
    P, dev = len(ns), gen.device
    lam = torch.as_tensor(ns, dtype=torch.float32, device=dev)[:, None].expand(P, ncells)
    cnt = torch.poisson(lam.contiguous(), generator=gen).long()
    rep = torch.repeat_interleave(torch.arange(P, device=dev), cnt.sum(1))
    cell = torch.repeat_interleave(torch.arange(ncells, device=dev).repeat(P), cnt.flatten())
    u = cell + torch.rand(cell.shape, device=dev, generator=gen)
    for _ in range(n_thermal):
        u, _ = fkt._move(u, ncells, gen)
    N, dL, dR, _ = walk(u, rep, P, ncells, L + 1, gen)
    C = channels(dL, dR)                                   # (L+2, P, nc), (L+1, P, nc, 4)
    out = []
    off = torch.randint(0, L + 1, (P,), generator=gen, device=dev).tolist()
    for r in range(P):
        h = hs[r]; o = off[r] % (L - h + 1)
        Nw, Cw = N[o:o + h + 2, r], C[o:o + h + 1, r]
        if revs[r]:
            Nw, Cw = reverse(Nw, Cw)
        keep = Nw[h] > 0
        out.append((Nw[:h + 1].T.unsqueeze(-1)[keep], Cw[:h].permute(1, 0, 2)[keep], Cw[h][:, [0, 3]][keep], Nw[h][keep]))
    return out
