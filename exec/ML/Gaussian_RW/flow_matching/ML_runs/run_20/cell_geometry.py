"""
Geometry of the cell-centric closure (pure torch, no model code).

Departure fractions of a cell f = (f_L, f_R, f_stay), f >= 0, sum f = 1, are represented by the unit
vector y = sqrt(f) on the positive orthant of S^2. The fitted mean p (softmax polynomial from
fit_cell_mean.py) gives the centre mu = sqrt(p); the generative model works in the tangent plane
at mu with two coordinates (a, s):
    e_s  = stay axis projected onto the tangent plane at mu, normalized   (symmetric under L<->R)
    e_a  = mu x e_s                                                      (antisymmetric under L<->R)
    log_map(mu, y1) -> (a, s) with y1 = exp_map(mu, a, s) = cos|v| mu + sin|v| v/|v|,  v = a e_a + s e_s
so that mean + fluctuation, f = exp_map(mu, a, s)^2, is non-negative and sums to one exactly.
Under the left/right swap P (components 0 <-> 1): mu -> P mu, e_s -> P e_s, e_a -> -P e_a, hence
(a, s) -> (-a, s).

Component order everywhere: 0 = left, 1 = right, 2 = stay.
"""
import json
import math

import torch


# ----------------------------------------------------------------------------- mean polynomial
class CellMeanPolynomial:
    """Mean departure probabilities from a fit_cell_mean.py JSON file, on a stencil tensor (..., 2hw+1)
    of counts (not scaled); returns p (..., 3) = (p_L, p_R, p_stay).
      form "stencil": softmax(g(x with -d), g(x), 0), x = (m, s_k, d_k)/scale on the whole window;
      form "pair":    softmax(g(N_i, N_{i-1}), g(N_i, N_{i+1}), 0), g in (m, r)/scale (two-cell form).
    """

    def __init__(self, path_or_dict, device=None, dtype=None):
        m = path_or_dict if isinstance(path_or_dict, dict) else json.load(open(path_or_dict))
        dtype = dtype or torch.get_default_dtype()
        device = device or torch.get_default_device()
        self.hw = int(m["half_window"])
        self.form = m.get("form", "stencil")
        self.scale = float(m["scale"])
        self.exponents = torch.tensor(m["exponents"], dtype=dtype, device=device)      # (nmono, nvar)
        self.coef = torch.tensor(m["coef"], dtype=dtype, device=device)
        self.mirror_sign = (torch.tensor(m["mirror_sign"], dtype=dtype, device=device)
                            if m.get("mirror_sign") is not None else None)
        self.shift = torch.tensor(m.get("feature_shift", [0.0] * len(m["coef"])), dtype=dtype, device=device)
        self.fscale = torch.tensor(m.get("feature_scale", [1.0] * len(m["coef"])), dtype=dtype, device=device)
        self.degree = int(m["degree"])

    def variables(self, stencil):
        hw = self.hw
        m = stencil[..., hw]
        s = [(stencil[..., hw - k] + stencil[..., hw + k]) * 0.5 for k in range(1, hw + 1)]
        d = [(stencil[..., hw + k] - stencil[..., hw - k]) * 0.5 for k in range(1, hw + 1)]
        return torch.stack([m] + s + d, dim=-1) / self.scale                          # (..., nvar)

    def _g(self, x):
        """g(x) for x (..., nvar) already divided by scale: standardized monomials times coefficients."""
        phi = torch.prod(x.unsqueeze(-2) ** self.exponents, dim=-1)                   # (..., nmono)
        return ((phi - self.shift) / self.fscale) @ self.coef

    def logits(self, stencil):
        hw = self.hw
        if self.form == "pair":
            m = stencil[..., hw]
            zR = self._g(torch.stack([m, stencil[..., hw + 1]], dim=-1) / self.scale)
            zL = self._g(torch.stack([m, stencil[..., hw - 1]], dim=-1) / self.scale)
            return zL, zR
        x = self.variables(stencil)                                                   # (..., nvar)
        phi = torch.prod(x.unsqueeze(-2) ** self.exponents, dim=-1)                   # (..., nmono)
        zR = ((phi - self.shift) / self.fscale) @ self.coef
        zL = ((phi * self.mirror_sign - self.shift) / self.fscale) @ self.coef
        return zL, zR

    def probabilities(self, stencil):
        zL, zR = self.logits(stencil)
        z = torch.stack([zL, zR, torch.zeros_like(zL)], dim=-1)
        return torch.softmax(z, dim=-1)                                               # (..., 3)


# ----------------------------------------------------------------------------- sphere geometry
STAY_AXIS = (0.0, 0.0, 1.0)


def tangent_basis(mu, eps=1e-12):
    """mu (..., 3) unit vectors in the positive orthant -> e_a, e_s (..., 3)."""
    stay = torch.tensor(STAY_AXIS, dtype=mu.dtype, device=mu.device).expand_as(mu)
    es = stay - (stay * mu).sum(-1, keepdim=True) * mu
    norm = es.norm(dim=-1, keepdim=True)
    # mu parallel to the stay axis (p_L = p_R = 0): any tangent basis; take the (1,-1,0)/(1,1,0) pair
    fallback_s = torch.tensor((1.0, 1.0, 0.0), dtype=mu.dtype, device=mu.device) / math.sqrt(2.0)
    es = torch.where(norm > eps, es / norm.clamp_min(eps), fallback_s.expand_as(mu))
    ea = torch.cross(mu, es, dim=-1)
    return ea, es


def log_map(mu, y1, eps=1e-12):
    """Tangent coordinates (a, s) (..., 2) of y1 at mu, both unit vectors."""
    ea, es = tangent_basis(mu)
    c = (mu * y1).sum(-1, keepdim=True).clamp(-1.0, 1.0)
    theta = torch.acos(c)
    u = y1 - c * mu                                   # tangent direction, |u| = sin theta
    sin_t = u.norm(dim=-1, keepdim=True)
    # v = theta * u / sin(theta); for theta -> 0, theta/sin(theta) -> 1
    factor = torch.where(sin_t > eps, theta / sin_t.clamp_min(eps), torch.ones_like(theta))
    v = factor * u
    return torch.stack([(v * ea).sum(-1), (v * es).sum(-1)], dim=-1)


def exp_map(mu, coords, eps=1e-12):
    """Unit vector y (..., 3) = Exp_mu(a e_a + s e_s), coords (..., 2)."""
    ea, es = tangent_basis(mu)
    v = coords[..., 0:1] * ea + coords[..., 1:2] * es
    r = v.norm(dim=-1, keepdim=True)
    # sin(r)/r -> 1 for r -> 0
    sinc = torch.where(r > eps, torch.sin(r) / r.clamp_min(eps), torch.ones_like(r))
    y = torch.cos(r) * mu + sinc * v
    return y


def fractions_from_coords(mu, coords):
    """f = y^2: non-negative, sums to one exactly (up to rounding)."""
    return exp_map(mu, coords) ** 2


def target_coords(p, fractions, N):
    """Normalized training target x1 = 2 sqrt(N) Log_mu(sqrt(f)) for p, fractions (..., 3), N (...)."""
    mu = torch.sqrt(p)
    y1 = torch.sqrt(fractions)
    return 2.0 * torch.sqrt(N).unsqueeze(-1) * log_map(mu, y1)


def coords_to_fractions(p, x, N):
    """Inverse of target_coords for sampled x: f = Exp_mu(x / (2 sqrt N))^2."""
    mu = torch.sqrt(p)
    return fractions_from_coords(mu, x / (2.0 * torch.sqrt(N).unsqueeze(-1)))


def swap_lr(t):
    """Left/right swap on the last axis of a (..., 2) or (..., 3) tensor."""
    if t.shape[-1] == 2:
        return t.flip(-1)
    return torch.stack([t[..., 1], t[..., 0], t[..., 2]], dim=-1)


# ----------------------------------------------------------------------------- self test
if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    g = torch.Generator().manual_seed(0)
    B = 20000
    # random points in the positive orthant, including exact boundary points
    y = torch.rand(B, 3, generator=g); y[:B // 4, 0] = 0.0; y[B // 4:B // 2, 1] = 0.0
    y = y / y.norm(dim=-1, keepdim=True)
    mu = torch.rand(B, 3, generator=g) + 0.05; mu = mu / mu.norm(dim=-1, keepdim=True)
    ea, es = tangent_basis(mu)
    assert torch.allclose((ea * mu).sum(-1), torch.zeros(B), atol=1e-12)
    assert torch.allclose((es * mu).sum(-1), torch.zeros(B), atol=1e-12)
    assert torch.allclose((ea * es).sum(-1), torch.zeros(B), atol=1e-12)
    assert torch.allclose(ea.norm(dim=-1), torch.ones(B), atol=1e-12)
    x = log_map(mu, y)
    y2 = exp_map(mu, x)
    print("exp(log(y)) == y:", torch.allclose(y2, y, atol=1e-9), " max err", (y2 - y).abs().max().item())
    f = fractions_from_coords(mu, 3.0 * torch.randn(B, 2, generator=g))
    print("f >= 0:", bool((f >= 0).all()), " |sum f - 1| max:", (f.sum(-1) - 1).abs().max().item())
    # mirror identities
    Pmu = swap_lr(mu); Pea, Pes = tangent_basis(Pmu)
    print("e_s(P mu) == P e_s(mu):", torch.allclose(Pes, swap_lr(es), atol=1e-12),
          " e_a(P mu) == -P e_a(mu):", torch.allclose(Pea, -swap_lr(ea), atol=1e-12))
    xm = log_map(Pmu, swap_lr(y))
    print("coords of mirrored pair == (-a, s):", torch.allclose(xm, x * torch.tensor([-1.0, 1.0]), atol=1e-9))
    # target normalization scale check against the binomial linearization at large N
    p = torch.tensor([[0.05, 0.07, 0.88]]).expand(B, 3)
    N = torch.full((B,), 40.0)
    nL = torch.distributions.Binomial(40, torch.full((B,), 0.05)).sample()
    nR = torch.distributions.Binomial(40, torch.full((B,), 0.07)).sample()
    nR = torch.minimum(nR, 40 - nL)
    fr = torch.stack([nL, nR, 40 - nL - nR], -1) / 40.0
    x1 = target_coords(p, fr, N)
    print("x1 std per coordinate (binomial sample, expect O(1)):", x1.std(0).tolist(), " mean:", x1.mean(0).tolist())
    print("all geometry checks done")
