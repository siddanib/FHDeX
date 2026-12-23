"""
Flow-matching training of the run_20 cell outflow model (non-interacting walkers), stage 1 of PLAN.md.

Per cell with N_i > 0 the model samples departure fractions f = Exp_mu0(x / (2 sqrt N_i))^2 at the FIXED centre
mu0 = sqrt(p0, p0, 1 - 2 p0), p0 = cells.P0, so 0 <= d_L + d_R <= N_i by construction. The flow maps the multinomial
base x0 (binomial_base.cell_multinomial_base, the free multinomial of the cell count in the same chart) to the target
x1 = 2 sqrt(N_i) Log_mu0(sqrt f_obs), conditioned on the cell's own count history and the lags of (d_L, a_L, a_R, d_R)
(model_reflect_cell.Flow_Transformer_Cell, mirror-symmetrised). No skeleton, no limiter, no rounding.

Data are generated on the fly: per iteration one 185-cell system at a density n uniform in n_min..n_max, history
length uniform in 0..history_length, time-reversed with probability 1/2 (cells.minibatches, which runs pool_size
independent systems in one batched walker call and serves them as consecutive iterations). Trig path as
run_17 / FHDeX_ishan. Validation after every epoch: flow-matching MSE on the fixed minibatches of
validation/val_set.pt (make_validation.py), total and for n <= 5; the best checkpoint is kept. Learning rate cyclic
between learning_rate and max_lr (block 1: 1e-5 <-> 1e-4; later blocks 1e-6 <-> 1e-5).
With cfg.deq.enabled (dequantized model): every training sample is scaled by one factor s (cells.dequantize; real-valued
counts, dilute masses down to cfg.deq.dilute_min), the base uses min_trials = 1, and a fixed dequantized copy of the
validation set is evaluated as well (total and Ñ < 1); the best checkpoint is then chosen on the dequantized
validation loss. The checkpoint records dequantized = True and base_min_trials = 1: rollouts of such a model use no
one-particle rule.
Usage (from run_20): python train_cell.py [hydra overrides]
"""
import os, math, time, numpy as np, torch
import hydra
from hydra.utils import instantiate
from hydra.core.hydra_config import HydraConfig
import cells
from make_validation import x1_target
from model_reflect_cell import Flow_Transformer_Cell
from binomial_base import cell_multinomial_base


def trig_pair(x0, x1, t):
    c, s = torch.cos(0.5 * math.pi * t), torch.sin(0.5 * math.pi * t)
    return c * x0 + s * x1, 0.5 * math.pi * (c * x1 - s * x0)


class Validator:
    """deq=None: the fixed integer validation set. deq = cfg.deq: a fixed dequantized copy (seed 99): each cell scaled
    as in training (cells.dequantize; x1 scales by sqrt(s), as the chart target 2 sqrt(N) Log), base redrawn at the
    scaled count with min_trials = 1, same t; the second value is then the loss on cells with scaled N < 1."""
    def __init__(self, path, n_scale, dev, deq=None):
        val = torch.load(path, weights_only=False)
        assert abs(val["p0"] - cells.P0) < 1e-12
        self.batches, self.deq = [], deq is not None
        g = torch.Generator(device=dev).manual_seed(99)
        for b in val["fm"]:
            hN, hC, x0, x1, t = (b[k].to(dev) for k in ("N", "C", "x0", "x1", "t"))
            sel = torch.ones(hN.shape[0], dtype=torch.bool, device=dev)
            if deq is not None:
                Ni = hN[:, -1, 0]
                hN, hC, _, Ns, s = cells.dequantize(hN, hC, torch.zeros(hN.shape[0], 2, device=dev), Ni, g,
                                                    deq.sigma, deq.dilute_frac, deq.dilute_min)
                x1 = x1 * torch.sqrt(s).float()[:, None, None]
                x0 = cell_multinomial_base(Ns, g, p0=cells.P0, min_trials=1).unsqueeze(1)
                sel = Ns < 1
            x_t, dx_t = trig_pair(x0, x1, t)
            self.batches.append((b["n"], hN / n_scale, hC / n_scale, x_t, dx_t, t, sel))

    @torch.no_grad()
    def __call__(self, flow):
        was = flow.training; flow.eval()
        tot, low, nlow = 0.0, 0.0, 0
        for n, hN, hC, x_t, dx_t, t, sel in self.batches:
            e = (flow(x_t, hN, hC, t) - dx_t).pow(2)
            tot += e.mean().item()
            if self.deq:
                low += e[sel].sum().item(); nlow += e[sel].numel()
            elif n <= 5:
                low += e.mean().item(); nlow += 1
        flow.train(was)
        return tot / len(self.batches), low / max(nlow, 1)


def save(path, flow, optimizer, cfg, **extra):
    torch.save(dict(model_state_dict=flow.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                    p0=cells.P0, n_scale=cfg.n_scale, history_length=cfg.model.history_length,
                    d_model=cfg.model.d_model, n_layers=cfg.model.n_layers, n_head=cfg.model.n_head,
                    learning_rate=cfg.learning_rate, max_lr=cfg.max_lr, dequantized=bool(cfg.deq.enabled),
                    base_min_trials=1 if cfg.deq.enabled else 0, deq=dict(cfg.deq),
                    pos_newest_first=bool(cfg.model.get("pos_newest_first", False)), **extra), path)


@hydra.main(version_base=None, config_path="./conf", config_name="config_cell")
def main(cfg):
    dev = torch.device("cuda"); torch.set_default_device(dev)
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    g = torch.Generator(device=dev).manual_seed(cfg.seed + 7)
    out = HydraConfig.get().runtime.output_dir
    H = int(cfg.model.history_length)
    flow = Flow_Transformer_Cell(input_N_dim=1, input_F_dim=4, target_dim=2, d_model=cfg.model.d_model,
                                 nhead=cfg.model.n_head, num_encoder_layers=cfg.model.n_layers,
                                 num_decoder_layers=cfg.model.n_layers, dropout=cfg.model.dropout, max_len=50,
                                 d_embed=cfg.model.d_model, n_layers=cfg.model.n_layers,
                                 act_func=instantiate(cfg.model.act_func), residual_con=cfg.model.residual_con,
                                 hist_mirror_sign=1.0,
                                 pos_newest_first=bool(cfg.model.get("pos_newest_first", False)))
    optimizer = torch.optim.AdamW(flow.parameters(), cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, base_lr=cfg.learning_rate, max_lr=cfg.max_lr,
                                                  step_size_up=2 * cfg.n_iter_per_epoch)
    best, epoch_start = float("inf"), 0
    if cfg.model.file_name != "":
        ck = torch.load(cfg.model.file_name, weights_only=False)
        flow.load_state_dict(ck["model_state_dict"]); optimizer.load_state_dict(ck["optimizer_state_dict"])
        for grp in optimizer.param_groups:
            grp["lr"] = cfg.learning_rate
        best, epoch_start = float(ck.get("best_val_loss", ck.get("val_loss", best))), int(cfg.model.epoch_start)
        print(f"resumed from {cfg.model.file_name} at epoch {epoch_start}; best validation loss {best}", flush=True)
    validator = Validator(cfg.val_file, cfg.n_scale, dev)
    deqval = Validator(cfg.val_file, cfg.n_scale, dev, deq=cfg.deq) if cfg.deq.enabled else None
    mt = 1 if cfg.deq.enabled else 0
    print(f"p0 {cells.P0:.5f}; n {cfg.n_min}..{cfg.n_max}; history 0..{H}; lr cyclic {cfg.learning_rate:g} <-> "
          f"{cfg.max_lr:g}, half-period {2 * cfg.n_iter_per_epoch}; {sum(p.numel() for p in flow.parameters())} "
          f"parameters; output {out}", flush=True)
    if cfg.compile:
        flow.compile()
    max_epoch = int(cfg.max_iter // cfg.n_iter_per_epoch)
    for ep in range(epoch_start, max_epoch):
        t0 = time.time(); t_data = 0.0; tot = 0.0; ncell = 0
        torch.cuda.reset_peak_memory_stats()
        pool = []
        for _ in range(cfg.n_iter_per_epoch):
            td = time.time()
            with torch.no_grad():
                if not pool:
                    P = int(cfg.pool_size)
                    pool = cells.minibatches(np.random.randint(cfg.n_min, cfg.n_max + 1, P).tolist(),
                                             np.random.randint(0, H + 1, P).tolist(), (np.random.rand(P) < 0.5).tolist(),
                                             cells.NCELLS, g, L=H)
                hN, hC, d, Ni = pool.pop()
                if cfg.deq.enabled:
                    hN, hC, d, Ni, _ = cells.dequantize(hN, hC, d, Ni, g, cfg.deq.sigma, cfg.deq.dilute_frac,
                                                        cfg.deq.dilute_min)
                x1 = x1_target(d, Ni)
                x0 = cell_multinomial_base(Ni, g, p0=cells.P0, min_trials=mt).unsqueeze(1)
                t = torch.rand(x1.shape[0], 1, 1, generator=g)
                x_t, dx_t = trig_pair(x0, x1, t)
            torch.cuda.synchronize(); t_data += time.time() - td
            optimizer.zero_grad()
            loss = (flow(x_t, hN / cfg.n_scale, hC / cfg.n_scale, t) - dx_t).pow(2).mean()
            loss.backward()
            optimizer.step(); scheduler.step()
            tot += loss.item(); ncell += x1.shape[0]
        dt_ep = time.time() - t0
        val, val_low = validator(flow)
        dq = ""
        if deqval is not None:
            vint, (val, vdil) = val, deqval(flow)
            dq = f"val_loss integer: {vint:.6f}, val_loss deq N<1: {vdil:.6f}, "
        print(f"Epoch: {ep}, loss: {tot / cfg.n_iter_per_epoch:.6f}, val_loss: {val:.6f}, val_loss n<=5: {val_low:.6f}, {dq}| "
              f"{1e3 * dt_ep / cfg.n_iter_per_epoch:.1f} ms/iter (data {100 * t_data / dt_ep:.0f}%), "
              f"{ncell / cfg.n_iter_per_epoch:.0f} cells/batch, lr {scheduler.get_last_lr()[0]:.2e}, "
              f"GPU peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
        if val < best:
            best = val
            save(os.path.join(out, "flow_cell_best.tar"), flow, optimizer, cfg, epoch=ep, val_loss=val, best_val_loss=best)
        if ep % 10 == 0 or ep == max_epoch - 1:
            save(os.path.join(out, "flow_cell_last.tar"), flow, optimizer, cfg, epoch=ep, val_loss=val, best_val_loss=best)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
