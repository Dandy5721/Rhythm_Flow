"""Single-flow generators of Table II: one flow-matching network conditioned on EEG tokens and the sMRI latent.

Original checkpoint names: full = kuramoto, akorn = rspc. The flow blocks come from the NEST benchmark (NEST_ROOT).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from rhythm_flow.models.kuramoto import GraphVectorKuramoto, KuramotoEEGEncoder
from rhythm_flow.models.vibesync import (RhythmGatedSpikingRNN, SpikingReadout, VibeSyncEEGEncoder, coupling_graph,
                                         coupling_logits)
from rhythm_flow.vae import _import_benchmark

_import_benchmark()
from lib.latent_diffusion.denoiser import TemporalAttention  # noqa: E402
from lib.latent_diffusion.ldm_utils import TimestepEmbedder, modulate  # noqa: E402
from lib.latent_diffusion.vae import ConvBlock, attention_apply, linear_apply, spatial_apply  # noqa: E402

VARIANTS = ("kuramoto", "rspc", "no_rhythm", "no_kuramoto", "eeg_only", "smri_only")
CHECKPOINT_NAMES = {"full": "kuramoto", "akorn": "rspc"}
N_EEG_CH, T_FMRI, N_LATENT_CH = 128, 16, 32


class EEGTokenConditioner(nn.Module):
    """Per-frame learned queries cross-attend to the EEG tokens -> shift and scale of every block."""

    def __init__(self, d_eeg, dim, num_heads, depth, t_fmri):
        super().__init__()
        self.tr_queries = nn.Embedding(t_fmri, dim)
        self.eeg_proj = nn.Linear(d_eeg, dim)
        self.eeg_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.post_norm = nn.LayerNorm(dim)
        self.to_cond = nn.Linear(dim, 2 * depth * dim)
        nn.init.zeros_(self.to_cond.weight)
        nn.init.zeros_(self.to_cond.bias)

    def forward(self, tokens):
        B, T, _ = tokens.shape
        keys = self.eeg_norm(self.eeg_proj(tokens))
        attended, _ = self.cross_attn(self.tr_queries.weight.unsqueeze(0).expand(B, -1, -1), keys, keys)
        return self.to_cond(self.post_norm(attended)).permute(0, 2, 1).view(B, -1, T, 1, 1, 1)


class ConditionalFlow(nn.Module):
    """Flow network over (B, C, T, h, w, d) latents: temporal attention and spatial convolution blocks."""

    def __init__(self, n_channels=N_LATENT_CH, dim=256, depth=6, group_dim=64, num_heads=8, img_cond=True,
                 use_eeg=True, t_fmri=T_FMRI, d_eeg=256):
        super().__init__()
        self.depth = depth
        self.img_cond = img_cond
        self.use_eeg = use_eeg
        self.encoder = nn.Sequential(nn.Linear(n_channels, dim), nn.GELU())
        self.attn_layers = nn.ModuleList(TemporalAttention(dim, n_heads=num_heads, window_size=-1, shift=i % 2 == 1)
                                         for i in range(depth))
        self.conv_layers = nn.ModuleList(ConvBlock(dim, dim, latent_chans=dim, group_dim=group_dim, has_time=False)
                                         for _ in range(depth))
        self.decoder = nn.Sequential(nn.GELU(), nn.Linear(dim, n_channels))
        self.t_embedder = nn.Sequential(TimestepEmbedder(dim), nn.SiLU(), nn.Linear(dim, group_dim),
                                        nn.Linear(group_dim, 2 * depth * dim))
        if use_eeg:
            self.eeg_conditioner = EEGTokenConditioner(d_eeg, dim, num_heads, depth, t_fmri)
        if img_cond:
            self.img_encoder = nn.Sequential(nn.Conv3d(n_channels, dim // 4, kernel_size=3, padding=1), nn.GELU(),
                                             nn.Conv3d(dim // 4, dim, kernel_size=1))
        self.x_pos = TimestepEmbedder(dim)
        self.y_pos = TimestepEmbedder(dim)
        self.z_pos = TimestepEmbedder(dim)
        self.t_pos = TimestepEmbedder(dim)

    def _position(self, x):
        _, _, T, H, W, D = x.shape
        grid = lambda n: torch.linspace(0, 1, n, device=x.device)  # noqa: E731
        return x + (self.x_pos(grid(H)).T.view(1, -1, 1, H, 1, 1) + self.y_pos(grid(W)).T.view(1, -1, 1, 1, W, 1)
                    + self.z_pos(grid(D)).T.view(1, -1, 1, 1, 1, D) + self.t_pos(grid(T)).T.view(1, -1, T, 1, 1, 1))

    def forward(self, x, t, img=None, eeg_tokens=None):
        x = self._position(linear_apply(self.encoder, x))
        cond = self.t_embedder(t.flatten()).view(t.shape[0], -1, 1, 1, 1, 1)
        if self.use_eeg and eeg_tokens is not None:
            cond = cond + self.eeg_conditioner(eeg_tokens)
        img_cond = self.img_encoder(img).unsqueeze(2) if self.img_cond and img is not None else None
        for attn, conv, c in zip(self.attn_layers, self.conv_layers, cond.chunk(self.depth, dim=1)):
            if img_cond is not None:
                x = x + img_cond
            shift, scale = c.chunk(2, dim=1)
            x = attention_apply(attn, modulate(x, shift, scale), temporal_shape=x.shape[2])
            x = spatial_apply(conv, x)
        return linear_apply(self.decoder, x)


class _SpikingEncoder(nn.Module):
    """Shared tail: spiking integration of a per-step input, smoothing, pooling to T tokens, projection."""

    def __init__(self, n_eeg_ch, eeg_hz, target_hz, t_fmri, d_out, branch):
        super().__init__()
        self.n_eeg_ch = n_eeg_ch
        self.t_fmri = t_fmri
        self.ds_factor = eeg_hz // target_hz
        self.branch = branch
        self.d_out = d_out

    def _build_tail(self):
        n = self.n_eeg_ch
        self.rnn = RhythmGatedSpikingRNN(n, n, branch=self.branch, random_state=True)
        self.readout = SpikingReadout(n, n, random_state=True)
        self.temporal_smooth = nn.Conv1d(n, n, kernel_size=5, padding=2)
        self.out_proj = nn.Sequential(nn.Linear(n, self.d_out), nn.LayerNorm(self.d_out))

    def _tokens(self, feats):
        feats = F.adaptive_avg_pool1d(self.temporal_smooth(torch.stack(feats, dim=2)), self.t_fmri)
        return self.out_proj(feats.permute(0, 2, 1).contiguous())


class NoRhythmEncoder(_SpikingEncoder):
    """Kuramoto encoder whose spiking membrane updates at every step (no rhythm gate)."""

    def __init__(self, n_eeg_ch=N_EEG_CH, eeg_hz=200, target_hz=20, t_fmri=T_FMRI, d_out=256, osc_dim=4,
                 k_coupling=1.0, dt=0.1, hidden=64, branch=4, graph="softplus"):
        super().__init__(n_eeg_ch, eeg_hz, target_hz, t_fmri, d_out, branch)
        self.osc_dim = osc_dim
        self.graph = graph
        self.sc_logit = nn.Parameter(coupling_logits(n_eeg_ch, graph))
        self.encoder = nn.Linear(n_eeg_ch, hidden)
        self.projection = nn.Sequential(nn.Linear(hidden, n_eeg_ch), nn.LayerNorm(n_eeg_ch), nn.LeakyReLU(0.1),
                                        nn.Dropout(0.1))
        self.kuramoto = GraphVectorKuramoto(N=n_eeg_ch, D=osc_dim, K=k_coupling, dt=dt)
        self._build_tail()

    def forward(self, eeg):
        B, device = eeg.shape[0], eeg.device
        x = F.avg_pool1d(eeg, self.ds_factor, self.ds_factor).permute(0, 2, 1)
        sc = coupling_graph(self.sc_logit, self.graph).unsqueeze(0).expand(B, -1, -1)
        theta = torch.zeros(B, self.n_eeg_ch, self.osc_dim, device=device)
        self.rnn.reset(B, device)
        self.readout.reset(B, device)
        ones = torch.ones(B, self.n_eeg_ch, device=device)
        feats = []
        for k in range(x.shape[1]):
            theta = self.kuramoto(theta, self.projection(self.encoder(x[:, k])), sc)
            _, spikes = self.rnn(torch.sin(theta).mean(dim=-1), ones)
            feats.append(self.readout(spikes)[0])
        return self._tokens(feats)


class NoKuramotoEncoder(_SpikingEncoder):
    """Phases rotate freely at learned frequencies, without coupling or EEG drive (the tokens ignore the EEG)."""

    def __init__(self, n_eeg_ch=N_EEG_CH, eeg_hz=200, target_hz=20, t_fmri=T_FMRI, d_out=256, osc_dim=4, dt=0.1,
                 branch=4, phase_tau=2):
        super().__init__(n_eeg_ch, eeg_hz, target_hz, t_fmri, d_out, branch)
        self.osc_dim = osc_dim
        self.dt = dt
        self.phase_tau = phase_tau
        self.omega = nn.Parameter(torch.randn(n_eeg_ch, osc_dim) * 0.1)
        self.mask_proj = nn.Linear(n_eeg_ch, n_eeg_ch)
        self._build_tail()

    def forward(self, eeg):
        B, device = eeg.shape[0], eeg.device
        steps = eeg.shape[-1] // self.ds_factor
        theta = torch.zeros(B, self.n_eeg_ch, self.osc_dim, device=device)
        self.rnn.reset(B, device)
        self.readout.reset(B, device)
        history, feats = [], []
        for k in range(steps):
            theta = theta + self.dt * self.omega.unsqueeze(0)
            history.append(theta)
            q = 0.5 * (1.0 + torch.sin(history[max(0, k - self.phase_tau)].mean(dim=-1)))
            _, spikes = self.rnn((torch.sin(theta) * q.unsqueeze(-1)).mean(dim=-1), torch.sigmoid(self.mask_proj(q)))
            feats.append(self.readout(spikes)[0])
        return self._tokens(feats)


class SingleFlowGenerator(nn.Module):
    """EEG encoder (None for smri_only) + ConditionalFlow; forward predicts the clean latent."""

    def __init__(self, eeg_encoder, denoiser):
        super().__init__()
        self.eeg_encoder = eeg_encoder
        self.denoiser = denoiser

    def forward(self, x, t, eeg, smri=None):
        tokens = self.eeg_encoder(eeg) if self.eeg_encoder is not None else None
        return self.denoiser(x, t, img=smri, eeg_tokens=tokens)


def build_single_flow(variant, d_eeg=256, dim=256, depth=6, osc_dim=4, branch=4, graph="softplus"):
    """graph="relu" is the identity-initialised electrode graph of older checkpoints."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown single-flow variant {variant!r}, choose from {VARIANTS}")
    kuramoto = dict(n_eeg_ch=N_EEG_CH, t_fmri=T_FMRI, d_out=d_eeg, osc_dim=osc_dim, branch=branch, graph=graph)
    encoder = {
        "kuramoto": lambda: KuramotoEEGEncoder(**kuramoto, dropout=0.1, random_state=True),
        "eeg_only": lambda: KuramotoEEGEncoder(**kuramoto, dropout=0.1, random_state=True),
        "no_rhythm": lambda: NoRhythmEncoder(**kuramoto),
        "no_kuramoto": lambda: NoKuramotoEncoder(N_EEG_CH, t_fmri=T_FMRI, d_out=d_eeg, osc_dim=osc_dim, branch=branch),
        "rspc": lambda: VibeSyncEEGEncoder(N_EEG_CH, t_fmri=T_FMRI, d_out=d_eeg, osc_dim=osc_dim, branch=branch,
                                           dropout=0.1, random_state=True),
        "smri_only": lambda: None,
    }[variant]()
    denoiser = ConditionalFlow(dim=dim, depth=depth, img_cond=variant != "eeg_only", use_eeg=variant != "smri_only",
                               d_eeg=d_eeg)
    model = SingleFlowGenerator(encoder, denoiser)
    model.config = dict(variant=variant, d_eeg=d_eeg, dim=dim, depth=depth, osc_dim=osc_dim, branch=branch, graph=graph)
    return model


def checkpoint_config(args):
    """Constructor arguments from the training arguments of a release or an original checkpoint."""
    variant = args.get("variant") or CHECKPOINT_NAMES.get(args["ablation"], args["ablation"])
    graph = args.get("graph") or ("softplus" if args.get("graph_param") == "softplus" else "relu")
    return dict(variant=variant, d_eeg=args["d_eeg"], dim=args["dim"], depth=args["depth"], osc_dim=args["osc_dim"],
                branch=args["branch"], graph=graph)


def load_single_flow(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_single_flow(**(ckpt.get("config") or checkpoint_config(ckpt["args"])))
    model.load_state_dict({k.removeprefix("module."): v for k, v in ckpt["model"].items()})
    return model.to(device).eval(), ckpt


@torch.no_grad()
def sample(model, noise, eeg, smri, n_steps=50):
    """Euler sampler from N(0, I): x += (x_pred - x) / (1 - t) / S. The encoder runs at every step."""
    x = noise.clone()
    for step in range(n_steps):
        t_value = step / n_steps
        t = torch.full((x.shape[0],), t_value, device=x.device)
        x = x + (model(x, t, eeg=eeg, smri=smri) - x) / (1 - t_value + 1e-8) / n_steps
    return x
