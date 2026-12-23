"""
TorchScript export of the run_20 cell outflow model for the C++ solver (FHDeX src_deankow, flux_mode = ml_cell).

The scripted module has three entry points, so that the solver can cache the two history encoders (they do not
depend on the noisy target or the flow time) and run only the decoder inside the Euler loop:
  encode_pair(src_N, src_F)                     -> (memory, memory_refl), original and mirrored history
  velocity_from_memory(tgt, memory, memory_refl, t) -> symmetrized velocity (B, 1, 2)
  forward(tgt, src_N, src_F, t)                 -> the same velocity without caching (needed for history 0,
                                                   where the DeepONet branch has no encoder)
Shapes: tgt (B, 1, 2), src_N (B, S, 1), src_F (B, S-1, 4) with channels (d_L, a_L, a_R, d_R), t (B, 1, 1);
inputs divided by n_scale = 51 as in training.
Usage (from run_20): python script_model_cell.py [single|double] [cpu|gpu] [model folder, default ./outputs/stage1_block1/]
"""
import sys
from typing import Tuple
import torch
from model_reflect_cell import Flow_Transformer_Cell

prec = sys.argv[1] if len(sys.argv) > 1 else "single"
dev = sys.argv[2] if len(sys.argv) > 2 else "gpu"
t_dtype = torch.float32 if prec == "single" else torch.float64
t_device = "cuda" if dev == "gpu" else "cpu"
torch.set_default_dtype(t_dtype)
torch.set_default_device(t_device)
torch.autograd.set_grad_enabled(False)

model_folder = sys.argv[3] if len(sys.argv) > 3 else "./outputs/stage1_block1/"
ck = torch.load(model_folder + "flow_cell_best.tar", map_location=torch.device(t_device), weights_only=False)

flow = Flow_Transformer_Cell(input_N_dim=1, input_F_dim=4, target_dim=2, d_model=ck["d_model"], nhead=ck["n_head"],
                             num_encoder_layers=ck["n_layers"], num_decoder_layers=ck["n_layers"], dropout=0.,
                             max_len=50, d_embed=ck["d_model"], n_layers=ck["n_layers"], act_func=torch.nn.ReLU(),
                             residual_con=True, hist_mirror_sign=1.0,
                             pos_newest_first=bool(ck.get("pos_newest_first", False)))
flow.load_state_dict(ck["model_state_dict"])
# Dropout needs to be turned off for symmetry
flow.train(False)
flow.to(t_dtype)
flow.to(t_device)


class CellFlowInference(torch.nn.Module):
    def __init__(self, flow):
        super().__init__()
        self.flow = flow

    def forward(self, tgt, src_N, src_F, t):
        return self.flow(tgt, src_N, src_F, t)

    @torch.jit.export
    def encode_pair(self, src_N, src_F) -> Tuple[torch.Tensor, torch.Tensor]:
        return (self.flow.encode(src_N, src_F),
                self.flow.encode(src_N.flip(dims=[-1]), self.flow.hist_mirror_sign * src_F.flip(dims=[-1])))

    @torch.jit.export
    def velocity_from_memory(self, tgt, memory, memory_refl, t):
        return self.flow.velocity_from_memory(tgt, memory, memory_refl, t)


wrapped = CellFlowInference(flow)
wrapped.train(False)
scripted_flow = torch.jit.script(wrapped)
scripted_flow = torch.jit.optimize_for_inference(scripted_flow, other_methods=["encode_pair", "velocity_from_memory"])

# checks: scripted == eager, cached velocity == forward, for history 0, 1 and 10
atol = 1.0e-5 if t_dtype == torch.float32 else 1.0e-12
batch_sz = 10
for seq_len in (1, 2, 11):
    x_N = torch.randint(0, 50, (batch_sz, seq_len, 1)).to(t_dtype) / ck["n_scale"]
    x_F = torch.randint(0, 5, (batch_sz, seq_len - 1, 4)).to(t_dtype) / ck["n_scale"]
    x_t = torch.randn(batch_sz, 1, 2)
    t = torch.rand(batch_sz, 1, 1)
    y_1 = flow(x_t, x_N, x_F, t)
    y_2 = scripted_flow(x_t, x_N, x_F, t)
    err = (y_1 - y_2).abs().max().item()
    if seq_len > 1:
        mem, mem_refl = scripted_flow.encode_pair(x_N, x_F)
        y_3 = scripted_flow.velocity_from_memory(x_t, mem, mem_refl, t)
        err = max(err, (y_1 - y_3).abs().max().item())
    # reflection symmetry: v(R x, flip N, flip F, t) = R v(x, N, F, t), R = diag(-1, +1); the crossing channels
    # (d_L, a_L, a_R, d_R) flip to (d_R, a_R, a_L, d_L)
    mirror = torch.tensor([-1.0, 1.0])
    y_m = scripted_flow(x_t * mirror, x_N.flip(dims=[-1]), x_F.flip(dims=[-1]), t)
    sym = (y_m - y_2 * mirror).abs().max().item()
    print(f"history {seq_len - 1:2d}: max |eager - scripted| {err:.2e}, symmetry error {sym:.2e} "
          f"({y_2.device}, {y_2.dtype})")
    assert err < atol and sym < atol

model_name = ("_single_" if t_dtype == torch.float32 else "_double_") + ("cpu" if t_device == "cpu" else "gpu")
torch.jit.save(scripted_flow, model_folder + "scripted_cell_model" + model_name + ".pt")
