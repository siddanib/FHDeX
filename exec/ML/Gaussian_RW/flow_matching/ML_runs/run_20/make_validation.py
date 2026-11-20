"""
Fixed validation set for train_cell.py and the later fine-tuning (run_20, cell outflow model, p0 centre).

  fm      : flow-matching minibatches from cells.minibatch (Poisson start + 50 thermal steps, 185 cells) at every
            n = 1..50, FM_PER_N per density with history lengths cycling 0..10, every second one time-reversed. Stored:
            hist_N, hist_C, the target x1 = 2 sqrt(N) Log_mu0(sqrt f_obs) at the fixed centre mu0 = sqrt(p0), the
            fixed base noise x0 (cell_multinomial_base) and flow times t.
  dyn     : rollout start states (true 10-step directional history) and their true T-step particle continuations at
            n in DYN_N, DYN_R per density, and the seed of the fixed rollout noise.
  targets : particle (phi_p, s_p) (T, nb) and bin weights c_b at n = 1..50, taken from run_19's val_set.pt (the same
            walkers, 185 cells, start rule and k-bins), so the two runs share the reference.
Usage (from run_20): python make_validation.py   (writes validation/val_set.pt)
"""
import os, numpy as np, torch
import cells
from cell_geometry import target_coords
from binomial_base import cell_multinomial_base

NC, L, T, NB = cells.NCELLS, 10, 30, 16
N_ALL = range(1, 51)
FM_PER_N, DYN_N, DYN_R = 20, (1,) + tuple(range(5, 51, 5)), 24
SEED = 4321
P3 = (cells.P0, cells.P0, 1.0 - 2.0 * cells.P0)


def x1_target(d, Ni):
    """Flow-matching target (B, 1, 2) at the fixed centre p0 for departures d (B, 2), N_i (B,) > 0."""
    n = Ni.double()
    f = torch.stack([d[:, 0].double() / n, d[:, 1].double() / n, 1.0 - d.double().sum(-1) / n], -1).clamp(min=0)
    p = torch.tensor(P3, dtype=torch.float64, device=d.device).expand_as(f)
    return target_coords(p, f, n).float().unsqueeze(1)


def main():
    dev = torch.device("cuda"); torch.set_default_device(dev)
    g = torch.Generator(device=dev).manual_seed(SEED)
    fm = []
    for n in N_ALL:
        for b in range(FM_PER_N):
            h, rev = b % (L + 1), b % 2 == 1
            hN, hC, d, Ni = cells.minibatch(n, h, NC, g, time_reversed=rev)
            x1 = x1_target(d, Ni)
            fm.append(dict(n=n, h=h, time_reversed=rev, N=hN.cpu(), C=hC.cpu(), x1=x1.cpu(),
                           x0=cell_multinomial_base(Ni, g, p0=cells.P0).unsqueeze(1).cpu(),
                           t=torch.rand(x1.shape[0], 1, 1, device=dev, generator=g).cpu()))
    g_dyn = torch.Generator(device=dev).manual_seed(SEED + 2)
    dyn = {n: tuple(x.cpu() for x in cells.start_states(n, NC, DYN_R, L, T, g_dyn)) for n in DYN_N}
    r19 = torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "run_19", "validation", "val_set.pt"),
                     weights_only=False)
    assert r19["ncells"] == NC and r19["T"] == T and r19["nbins"] == NB
    os.makedirs("validation", exist_ok=True)
    torch.save(dict(fm=fm, dyn=dyn, dyn_seed=SEED + 1, targets=r19["targets"], targets_from="run_19/validation/val_set.pt",
                    ncells=NC, history_length=L, T=T, nbins=NB, p0=cells.P0, seed=SEED), "validation/val_set.pt")
    x1 = torch.cat([b["x1"] for b in fm])
    print(f"validation/val_set.pt: {len(fm)} flow-matching minibatches ({x1.shape[0]} cells; x1 mean "
          f"{x1.mean((0, 1)).tolist()}, std {x1.std((0, 1)).tolist()}), starts at n = {DYN_N} ({DYN_R} each, "
          f"T = {T}), particle targets from run_19")


if __name__ == "__main__":
    main()
