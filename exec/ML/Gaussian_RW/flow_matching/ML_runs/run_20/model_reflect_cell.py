"""
Flow-matching velocity network for the CELL-centric closure.

Same architecture as the face model (model_reflect.Flow_Transformer: two transformer encoders for
the count and departure histories, decoder on the noisy target, DeepONet when there is no history),
with these differences:
  * the target has 2 components: the tangent coordinates (a, s) of the departure fractions at the
    mean point on the sphere (see cell_geometry.py);
  * the count stencil is centred on the cell (input_N_dim = 2 hw + 1) and the history channel is the
    cell's own past crossings: input_F_dim = 2 (departures n_L, n_R) or 4 (n_L, a_L, a_R, n_R: departures
    and arrivals through the left / right face, the production choice);
  * reflection (swap of the two half windows and of left/right) acts as
        counts -> flip(counts), crossings -> hist_mirror_sign * flip along the channel axis, (a, s) -> (-a, s),
    which with the channel orders above is exactly n_L <-> n_R (and a_L <-> a_R) for the gross crossings
    (hist_mirror_sign = +1), and (J_L, J_R) -> (-J_R, -J_L) for a signed net-current history
    (input_F_dim = 2, channels (J_L, J_R), hist_mirror_sign = -1); the velocity is symmetrized exactly:
        v(x, N, D, t) = 0.5 * ( f(x, N, D, t) + R f(R x, flip(N), s flip(D), t) ),  R = diag(-1, +1).
The face model files model_reflect.py / no_history_model.py are imported unchanged.
"""
import torch
import torch.nn as nn

from model_reflect import PositionalEncoding, TimeEncoding, Flow_Base
from no_history_model import Flow_DeepONet


class Flow_Transformer_Cell(Flow_Base):
    def __init__(self, input_N_dim=7, input_F_dim=2, target_dim=2, d_model=64,
                 nhead=4, num_encoder_layers=3, num_decoder_layers=3,
                 dim_feedforward=None, dropout=0.1,
                 max_len=1000, d_embed=64, n_layers=2, act_func=nn.ReLU(),
                 residual_con=True, hist_mirror_sign=1.0, pos_newest_first=False):
        super().__init__()
        self.input_N_dim = input_N_dim
        # mirror action on the history channels: flip the channel axis, times this sign (+1 gross, -1 net currents)
        # non-persistent: not part of the state_dict, so checkpoints written before this flag existed still load;
        # the value is restored from the checkpoint's 'history_mirror_sign' metadata at construction
        self.register_buffer("hist_mirror_sign", torch.tensor(float(hist_mirror_sign)), persistent=False)
        # positional codes counted from the newest token (lag k has the same code for every history length);
        # False: from the oldest token, as stage1_block1 was trained
        self.pos_newest_first = bool(pos_newest_first)
        self.input_F_dim = input_F_dim
        self.target_dim = target_dim
        self.d_model = d_model
        if dim_feedforward is None:
            dim_feedforward = d_model * 4
        # mirror action on the target coordinates (a, s) -> (-a, s)
        self.register_buffer("mirror", torch.tensor([-1.0, 1.0]))

        ########################## Transformer related #############################
        self.input_N_proj = nn.Linear(input_N_dim, d_model)
        self.input_F_proj = nn.Linear(input_F_dim, d_model)
        self.target_proj = nn.Linear(target_dim, d_model)

        self.type_embed = nn.Embedding(2, d_model)
        self.register_buffer("type_N", torch.LongTensor([0]))
        self.register_buffer("type_F", torch.LongTensor([1]))

        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)
        self.time_enc = TimeEncoding(d_embed=d_embed, d_model=d_model,
                                     n_layers=n_layers, act_func=act_func)

        self.encoder_layer_N = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                                          dropout=dropout, batch_first=True)
        self.encoder_N = nn.TransformerEncoder(self.encoder_layer_N, num_layers=num_encoder_layers)
        self.encoder_layer_F = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                                          dropout=dropout, batch_first=True)
        self.encoder_F = nn.TransformerEncoder(self.encoder_layer_F, num_layers=num_encoder_layers)
        self.decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                        dropout=dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(self.decoder_layer, num_layers=num_decoder_layers)
        self.out = nn.Linear(d_model, target_dim)
        ########################## End of Transformer related ###############
        ##### DeepONet - only for the no-history case ######################
        self.no_history_model = Flow_DeepONet(cond_size=input_N_dim, output_size=target_dim,
                                              n_layers=n_layers, layer_width=d_model,
                                              act_func=act_func, residual_con=residual_con,
                                              time_embedding=d_embed)

    def sample(self, x_0, c_N, c_F, n_steps=100, cache_encoder=True):
        """Euler integration of the velocity from t = 0 to 1. Overrides Flow_Base.sample, whose
        flow time takes the shape of the target and is therefore only valid for a 1-component
        target; here t is (B, 1, 1) as in training.

        cache_encoder=True (default): the two history encoders depend on (c_N, c_F) only, not on the
        noisy target or the flow time, so their memories (original and mirrored history) are computed
        once and only the one-token decoder runs inside the Euler loop. Same arithmetic in the same
        order as the uncached path, so the samples are identical; cache_encoder=False keeps the plain
        loop (reference for the equivalence test in __main__). Without history the DeepONet branch
        has no encoder and the plain loop is used."""
        dt = 1.0 / n_steps
        x = x_0
        if not cache_encoder or c_N.size(dim=-2) == 1:
            for i_t in range(n_steps):
                t_start = torch.full((x.shape[0], 1, 1), i_t * dt, dtype=x.dtype, device=x.device)
                x = self.step(x, c_N, c_F, t_start, t_start + dt)
            return x
        memory = self.encode(c_N, c_F)
        memory_refl = self.encode(c_N.flip(dims=[-1]), self.hist_mirror_sign * c_F.flip(dims=[-1]))
        for i_t in range(n_steps):
            t_start = torch.full((x.shape[0], 1, 1), i_t * dt, dtype=x.dtype, device=x.device)
            h = (t_start + dt) - t_start          # same rounding as Flow_Base.step, bit-identical samples
            x = x + h * self.velocity_from_memory(x, memory, memory_refl, t_start)
        return x

    def forward(self, tgt, src_N, src_F, t):
        out_org = self.forward_single(tgt, src_N, src_F, t)
        out_refl = self.forward_single(tgt * self.mirror, src_N.flip(dims=[-1]),
                                       self.hist_mirror_sign * src_F.flip(dims=[-1]), t)
        return 0.5 * (out_org + out_refl * self.mirror)

    def velocity_from_memory(self, tgt, memory, memory_refl, t):
        """Symmetrized velocity from precomputed encoder memories: identical to forward(tgt, N, D, t)
        when memory = encode(N, D) and memory_refl = encode(flip(N), hist_mirror_sign * flip(D))."""
        out_org = self.decode(tgt, memory, t)
        out_refl = self.decode(tgt * self.mirror, memory_refl, t)
        return 0.5 * (out_org + out_refl * self.mirror)

    def _pos(self, x):
        """Positional codes: oldest token = position 0 (default, stage1_block1), or with pos_newest_first the
        newest token = position 0, so that lag k has the same code for every history length."""
        if self.pos_newest_first:
            return self.pos_enc(x.flip(dims=[-2])).flip(dims=[-2])
        return self.pos_enc(x)

    def encode(self, src_N, src_F):
        """History encoders -> decoder memory (B, S + S-1, d_model). Independent of target and time."""
        src_N_emb = self._pos(self.input_N_proj(src_N))
        memory_N = self.encoder_N(src_N_emb) + self.type_embed(self.type_N.to(src_N.device))
        src_F_emb = self._pos(self.input_F_proj(src_F))
        memory_F = self.encoder_F(src_F_emb) + self.type_embed(self.type_F.to(src_F.device))
        return torch.cat([memory_N, memory_F], dim=-2)

    def decode(self, tgt, memory, t):
        """Decoder on the noisy target (B, 1, 2) at flow time t (B, 1, 1) -> velocity (B, 1, 2)."""
        tgt_emb = self.target_proj(tgt) + self.time_enc(t)
        dec_out = self.decoder(tgt_emb, memory)
        return self.out(dec_out)

    def forward_single(self, tgt, src_N, src_F, t):
        """
        tgt:   (B, 1, 2)      tangent coordinates (a, s), noisy
        src_N: (B, S, 2hw+1)  count stencil, S = history + 1 snapshots (oldest first)
        src_F: (B, S-1, C)    past crossings of the cell, C = 2 (n_L, n_R) or 4 (n_L, a_L, a_R, n_R)
        t:     (B, 1, 1)      flow time
        Returns: (B, 1, 2)
        """
        if src_N.size(dim=-2) == 1:
            return self.no_history_model(tgt, src_N, t)
        return self.decode(tgt, self.encode(src_N, src_F), t)


if __name__ == "__main__":
    # symmetry self-test with random weights, on the CPU
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    hw, L, B = 3, 10, 16
    mirror = torch.tensor([-1.0, 1.0])
    for C, sign in ((2, 1.0), (4, 1.0), (2, -1.0)):
        mdl = Flow_Transformer_Cell(input_N_dim=2 * hw + 1, input_F_dim=C, d_model=32, nhead=4,
                                    num_encoder_layers=1, num_decoder_layers=1, dropout=0.0,
                                    max_len=50, d_embed=32, n_layers=2, hist_mirror_sign=sign)
        mdl.train(False)
        for hist in (0, 1, L):
            x = torch.randn(B, 1, 2); N = torch.rand(B, hist + 1, 2 * hw + 1); D = torch.rand(B, hist, C)
            t = torch.rand(B, 1, 1)
            v = mdl(x, N, D, t)
            vm = mdl(x * mirror, N.flip(-1), sign * D.flip(-1), t)
            print(f"C={C} sign={sign:+.0f} history {hist:2d}: v(R x, flip N, s flip D) == R v(x, N, D): "
                  f"{torch.allclose(vm, v * mirror, atol=1e-12)}  (max err {(vm - v*mirror).abs().max().item():.1e})")
            # cached sampler == plain sampler (same noise, same history)
            x0 = torch.randn(B, 1, 2)
            xs_plain = mdl.sample(x0, N, D, n_steps=5, cache_encoder=False)
            xs_cache = mdl.sample(x0, N, D, n_steps=5, cache_encoder=True)
            print(f"C={C} sign={sign:+.0f} history {hist:2d}: cached sample == plain sample: "
                  f"{torch.equal(xs_plain, xs_cache)}  (max err {(xs_plain - xs_cache).abs().max().item():.1e})")
