"""
Closed-loop rollout of the cell outflow model (notes/fixing_second_moments.pdf, Sec. 6).

Per step and cell: base sample x0 (free multinomial of the cell count in the tangent chart, p0 = cells.P0), flow
(Euler, cached encoder) or, with zero_flow=True, x1 = x0 (the skeleton centre plus multinomial-shaped noise of the
skeleton's scale: the baseline that tests this code before training); departures from the skeleton's inverse map,
0 <= d_L + d_R <= N_i; N' = N + a_L + a_R - d_L - d_R. Real-valued counts, no limiter, no rounding. The base samples
are returned so that a rollout can be replayed with the same noise (two-phase gradient of the fine-tuning stage).
Cells with 0 < N_i < 1 (real counts below one, never seen in training) are sampled as one particle present with
probability N_i. OP_MODE=round (default): the model sees current count 1, past counts and crossings below 1 drawn
as 0/1 with that probability (saved, so a replay is identical), values >= 1 as they are. OP_MODE=clip: history
divided by N_i, so the current count is 1, and clipped at 1 (a rescaled value is the
probability that this particle was in the cell, or crossed a face, at that lag: one particle cannot exceed 1; larger
values come from other particles that left); base and chart at N = 1, departures multiplied by N_i (mean outflow
p0 N_i, variance ~ p0 (1 - p0) N_i^2; tests/diag_small_N.py). With the clip, d(d)/dN = F - F'(h/N) h/N stays bounded. ONE_PARTICLE=0 in the environment switches this off (for comparisons).
"""
import os
import torch
import cells
from binomial_base import cell_multinomial_base
from cell_geometry import coords_to_fractions

ONE_PARTICLE = os.environ.get("ONE_PARTICLE", "1") != "0"
OP_MODE = os.environ.get("OP_MODE", "round")             # one-particle input map: round (default) | clip (history / N clipped at 1)


def configure(flow, ck):
    """Small-N treatment from the checkpoint: a dequantized model (train_cell.py deq.enabled) was trained on real-valued
    counts down to 0.01 with the one-trial base for N > 0, so it uses no one-particle rule and base_min_trials = 1;
    an integer-trained model uses the rule (unless ONE_PARTICLE=0)."""
    flow.one_particle = ONE_PARTICLE and not ck.get("dequantized", False)
    flow.base_min_trials = int(ck.get("base_min_trials", 0))
    return flow


def one_particle_scale(Ni, enabled=None):
    """Factor c per cell: N_i for 0 < N_i < 1 (sampled as one particle, departures times c), else 1."""
    small = (Ni > 0) & (Ni < 1.0) & (ONE_PARTICLE if enabled is None else enabled)
    return torch.where(small, Ni, torch.ones_like(Ni))


HIST_MAX = 1.0                                            # one particle: rescaled history values are probabilities


def _bernoulli_below_1(h, u=None):
    """Values below 1 replaced by a 0/1 draw with that probability (u: uniforms, drawn here if None; no gradient);
    values >= 1 kept."""
    u = torch.rand_like(h) if u is None else u
    return torch.where(h < 1.0, (u < h).to(h.dtype), h)


def one_particle_history(hN, hC, enabled=None, u=None):
    """(B, L+1, 1), (B, L, 4) -> model inputs for the one-particle cells, and c (B,). OP_MODE=clip: histories divided
    by c and clipped at HIST_MAX = 1. OP_MODE=round: current count set to 1, past counts and crossings below 1 drawn
    as 0/1 with that probability, values >= 1 kept (history continuity is not kept in either mode); u = (uN, uC)
    uniforms of the shapes of hN, hC (rollout() saves them so that a replay draws the same values)."""
    c = one_particle_scale(hN[:, -1, 0], enabled)
    small = (c < 1.0)[:, None, None]
    if OP_MODE == "round":
        uN, uC = (None, None) if u is None else u
        rN = _bernoulli_below_1(hN, uN)
        rN = torch.cat([rN[:, :-1], torch.ones_like(rN[:, -1:])], 1)
        return torch.where(small, rN, hN), torch.where(small, _bernoulli_below_1(hC, uC), hC), c
    return (torch.where(small, (hN / c[:, None, None]).clamp(max=HIST_MAX), hN),
            torch.where(small, (hC / c[:, None, None]).clamp(max=HIST_MAX), hC), c)


class P0Map:
    """Fixed-centre map of the trained model (train_cell.py): departures N_i Exp_mu0(x / (2 sqrt N_i))^2[:2],
    mu0 = sqrt(p0, p0, 1 - 2 p0); a drop-in for the skeleton in step()/rollout()."""
    p0 = cells.P0

    @staticmethod
    def features(hist_N, hist_C):
        return None

    @staticmethod
    def departures(X, Ni, x1):
        n = Ni.double()
        p = torch.tensor((cells.P0, cells.P0, 1.0 - 2.0 * cells.P0), dtype=torch.float64, device=n.device)
        d = n[:, None] * coords_to_fractions(p.expand(n.shape[0], 3), x1.double(), n.clamp(min=1e-12))[:, :2]
        return torch.where((n > 0)[:, None], d, torch.zeros_like(d))


def flat_history(hist_N, hist_C):
    """(R, L+1, nc), (R, L, nc, 4) -> per-cell model inputs (R*nc, L+1, 1), (R*nc, L, 4)."""
    R, Lp1, nc = hist_N.shape
    return (hist_N.permute(0, 2, 1).reshape(R * nc, Lp1, 1),
            hist_C.permute(0, 2, 1, 3).reshape(R * nc, Lp1 - 1, 4))


def _euler(flow, x, memory, memory_refl, t, h):
    return x + h * flow.velocity_from_memory(x, memory, memory_refl, t)


def flow_sample(flow, x0, cN, cF, n_steps, ckpt=False):
    """flow.sample with the cached encoder, same arithmetic (bit-identical samples); ckpt=True with grad enabled:
    the two encoder passes and each Euler step are recomputed in the backward pass, so a rollout step holds only
    their inputs and outputs (the encoder memories), not their internal activations."""
    if cN.size(dim=-2) == 1:
        return flow.sample(x0, cN, cF, n_steps=n_steps)
    ck = ckpt and torch.is_grad_enabled()
    enc = (lambda a, b: torch.utils.checkpoint.checkpoint(flow.encode, a, b, use_reentrant=False)) if ck else flow.encode
    memory = enc(cN, cF)
    memory_refl = enc(cN.flip(dims=[-1]), flow.hist_mirror_sign * cF.flip(dims=[-1]))
    dt, x = 1.0 / n_steps, x0
    for i_t in range(n_steps):
        t = torch.full((x.shape[0], 1, 1), i_t * dt, dtype=x.dtype, device=x.device)
        h = (t + dt) - t
        if ck:
            x = torch.utils.checkpoint.checkpoint(_euler, flow, x, memory, memory_refl, t, h, use_reentrant=False)
        else:
            x = _euler(flow, x, memory, memory_refl, t, h)
    return x


def step(flow, sk, hist_N, hist_C, x0, ode_steps, n_scale, zero_flow=False, ckpt=False, u=None):
    """One closed-loop step: departures (R, nc, 2) for the current state hist_N[:, -1]; u: rounding uniforms
    (one_particle_history)."""
    R, _, nc = hist_N.shape
    hN, hC = flat_history(hist_N, hist_C)
    hN, hC, c = one_particle_history(hN, hC, getattr(flow, "one_particle", None), u)
    if zero_flow:
        x1 = x0
    else:
        x1 = flow_sample(flow, x0.view(-1, 1, 2), hN / n_scale, hC / n_scale, ode_steps, ckpt)[:, 0]
    X = sk.features(hN, hC)
    d = sk.departures(X, hN[:, -1, 0], x1) * c[:, None].double()
    return d.to(hist_N.dtype).view(R, nc, 2)


def rollout(flow, sk, hist_N, hist_C, steps, ode_steps=20, n_scale=51.0, gen=None, x0s=None, zero_flow=False,
            ckpt=False):
    """hist_N (R, L+1, nc), hist_C (R, L, nc, 4) true start states -> states (steps+1, R, nc), the noise per step
    (base sample x0, and with OP_MODE=round the rounding uniforms; pass back as x0s to replay the same rollout).
    ckpt=True (with grad enabled): the encoder passes and Euler steps of every step are recomputed in the backward pass
    (torch.utils.checkpoint; deterministic given x0; flow_sample), so the graph holds per step only the encoder
    memories and the small per-cell tensors."""
    R, _, nc = hist_N.shape
    N = hist_N[:, -1]
    states, used = [N], []
    for k in range(steps):
        Nf = N.detach().reshape(-1)                       # base noise: piecewise constant in N, no gradient
        if x0s is not None:
            x0, u = x0s[k]
        else:
            x0 = cell_multinomial_base(Nf / one_particle_scale(Nf, getattr(flow, "one_particle", None)), gen,
                                       p0=sk.p0, min_trials=getattr(flow, "base_min_trials", 0))
            u = None
            if OP_MODE == "round":
                u = tuple(torch.rand(h.shape, generator=gen, device=h.device, dtype=h.dtype)
                          for h in flat_history(hist_N.detach(), hist_C.detach()))
        used.append((x0, u))
        d = step(flow, sk, hist_N, hist_C, x0, ode_steps, n_scale, zero_flow, ckpt, u)
        dL, dR = d[..., 0], d[..., 1]
        N = N - dL - dR + torch.roll(dR, 1, dims=-1) + torch.roll(dL, -1, dims=-1)
        hist_N = torch.cat([hist_N[:, 1:], N[:, None]], 1)
        if hist_C.shape[1] > 0:                           # history 0 (Markovian): no crossing history to keep
            hist_C = torch.cat([hist_C[:, 1:], cells.channels(dL, dR)[:, None]], 1)
        states.append(N)
    return torch.stack(states), used
