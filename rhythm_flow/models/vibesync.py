"""VibeSync: RSPC phase dynamics driving a rhythm-gated spiking integrator."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian(x, mu=0.0, sigma=0.5):
    return torch.exp(-((x - mu) ** 2) / (2 * sigma ** 2)) / (torch.sqrt(2 * torch.tensor(math.pi)) * sigma)


class SpikeFn(torch.autograd.Function):
    """Heaviside spike with a multi-Gaussian surrogate gradient."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.gt(0).float()

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        lens, height, scale = 0.5, 0.15, 6.0
        surrogate = (_gaussian(x, 0.0, lens) * (1.0 + height)
                     - _gaussian(x, lens, scale * lens) * height
                     - _gaussian(x, -lens, scale * lens) * height)
        return grad_output * surrogate.float() * 0.5


spike_fn = SpikeFn.apply


def _initial_state(random_state, *shape, device):
    return torch.rand(*shape, device=device) if random_state else torch.zeros(*shape, device=device)


class RhythmGatedSpikingRNN(nn.Module):
    """Recurrent LIF layer with dendritic branches; the membrane update is gated by the rhythm.

    random_state draws the initial membrane and spike state uniformly (single-flow encoders), otherwise zeros.
    """

    def __init__(self, input_dim, output_dim, branch=4, vth=0.5, random_state=False):
        super().__init__()
        self.output_dim = output_dim
        self.branch = branch
        self.vth = vth
        self.random_state = random_state
        self.pad = ((input_dim + output_dim) // branch * branch + branch - (input_dim + output_dim)) % branch
        in_size = input_dim + output_dim + self.pad
        self.dense = nn.Linear(in_size, output_dim * branch)
        self.tau_m = nn.Parameter(torch.empty(output_dim))
        self.tau_n = nn.Parameter(torch.empty(output_dim, branch))
        nn.init.uniform_(self.tau_m, 0, 4)
        nn.init.uniform_(self.tau_n, 0, 4)
        # unused dendritic mask, kept for the state_dict and the seeded initialisation
        mask = torch.zeros(output_dim * branch, in_size)
        for i in range(output_dim):
            perm = torch.randperm(in_size)
            for j in range(branch):
                mask[i * branch + j, perm[j * in_size // branch:(j + 1) * in_size // branch]] = 1
        self.register_buffer("mask", mask)

    def reset(self, batch_size, device):
        self.mem = _initial_state(self.random_state, batch_size, self.output_dim, device=device)
        self.spike = _initial_state(self.random_state, batch_size, self.output_dim, device=device)
        self.d_input = torch.zeros(batch_size, self.output_dim, self.branch, device=device)

    def forward(self, x, gate):
        beta = torch.sigmoid(self.tau_n)
        parts = [x.float(), self.spike]
        if self.pad > 0:
            parts.append(torch.zeros(x.size(0), self.pad, device=x.device))
        drive = self.dense(torch.cat(parts, dim=1)).reshape(-1, self.output_dim, self.branch)
        self.d_input = beta * self.d_input + (1 - beta) * drive
        alpha = torch.sigmoid(self.tau_m)
        gate = gate.expand_as(self.mem)
        lif = self.mem * alpha + (1 - alpha) * self.d_input.sum(dim=2) - self.vth * self.spike
        self.mem = self.mem * (1.0 - gate) + lif * gate
        self.spike = spike_fn(self.mem - self.vth)
        return self.mem, self.spike


class SpikingReadout(nn.Module):
    """Feed-forward LIF layer; its membrane potential is the output feature."""

    def __init__(self, input_dim, output_dim, vth=0.5, random_state=False):
        super().__init__()
        self.output_dim = output_dim
        self.vth = vth
        self.random_state = random_state
        self.dense = nn.Linear(input_dim, output_dim)
        self.tau_m = nn.Parameter(torch.empty(output_dim))
        nn.init.uniform_(self.tau_m, 0, 4)

    def reset(self, batch_size, device):
        self.mem = _initial_state(self.random_state, batch_size, self.output_dim, device=device)
        self.spike = _initial_state(self.random_state, batch_size, self.output_dim, device=device)

    def forward(self, x):
        alpha = torch.sigmoid(self.tau_m)
        self.mem = self.mem * alpha + (1 - alpha) * self.dense(x.float()) - self.vth * self.spike
        self.spike = spike_fn(self.mem - self.vth)
        return self.mem, self.spike


class RSPCOscillator(nn.Module):
    """One Euler step of the phase update on the unit sphere of each node (Eq. 4)."""

    def __init__(self, D=4, init_omg=0.1, step=0.1):
        super().__init__()
        if D % 2:
            raise ValueError("phase dimension must be even")
        self.n_pairs = D // 2
        self.step = step
        self.omg_param = nn.Parameter(init_omg / math.sqrt(2) * torch.ones(self.n_pairs, 2))

    def forward(self, theta, drive, coupling):
        """coupling (B, N, N), or None to drop the coupling term."""
        B, N, D = theta.shape
        theta = F.normalize(theta.view(B * N, D), dim=-1).view(B, N, D)
        y = drive.unsqueeze(-1).expand_as(theta)
        if coupling is not None:
            y = torch.bmm(coupling, theta) + y
        y = y - (theta * y).sum(dim=-1, keepdim=True) * theta
        pairs = theta.view(B, N, self.n_pairs, 2)
        omg = torch.linalg.norm(self.omg_param, dim=1).view(1, 1, self.n_pairs)
        rotation = torch.stack([omg * pairs[..., 1], -omg * pairs[..., 0]], dim=-1).view(B, N, D)
        theta = theta + self.step * (rotation + y)
        return F.normalize(theta.view(B * N, D), dim=-1).view(B, N, D)


def coupling_logits(n, graph="softplus"):
    """Initial logits P. softplus: neighbours carry 10% of a row of softplus(P + P^T); relu: the identity."""
    if graph == "relu":
        return torch.eye(n)
    diagonal = 2.0
    off = 0.1 * F.softplus(torch.tensor(diagonal)).item() / (0.9 * max(n - 1, 1))
    logits = torch.full((n, n), math.log(math.expm1(off)) / 2.0)
    logits.fill_diagonal_(diagonal / 2.0)
    return logits


def coupling_graph(logits, graph="softplus"):
    """Symmetric non-negative affinity softplus(P + P^T); relu(P + P^T) + 1e-6 for the relu graph."""
    s = logits + logits.T
    return torch.relu(s) + 1e-6 if graph == "relu" else F.softplus(s)


def coupling_matrix(logits, batch_size):
    """Row-normalised softplus graph A_e, expanded over the batch."""
    a = coupling_graph(logits)
    a = a / (a.sum(dim=-1, keepdim=True) + 1e-8)
    return a.unsqueeze(0).expand(batch_size, -1, -1)


def random_phase(batch_size, n_nodes, dim, device, dtype=torch.float32, shared=False):
    """Uniformly random unit vectors; shared=True draws one set and repeats it over the batch."""
    rows = 1 if shared else batch_size
    theta = 1e-3 * torch.randn(rows, n_nodes, dim, device=device, dtype=dtype)
    theta = F.normalize(theta.view(rows * n_nodes, dim), dim=-1).view(rows, n_nodes, dim)
    return theta.expand(batch_size, -1, -1).contiguous() if shared else theta


def rhythm_loop(module, drives, batch_size, device, dtype=torch.float32, gate=True, coupled=True, shared_phase=False):
    """Run RSPC + gated spiking integration over drives[k] (B, N); returns (B, N, K) membranes.

    gate=False fixes the rhythm gate at 1, coupled=False drops the coupling term of the phase update.
    """
    coupling = coupling_matrix(module.sc_logit, batch_size) if coupled else None
    theta = random_phase(batch_size, module.sc_logit.shape[0], module.osc_dim, device, dtype, shared_phase)
    module.rnn.reset(batch_size, device)
    module.readout.reset(batch_size, device)
    history, feats = [], []
    for k, drive in enumerate(drives):
        theta = module.akorn(theta, drive, coupling)
        history.append(theta)
        if gate:
            q = 0.5 * (1.0 + torch.sin(history[max(0, k - module.phase_tau)].mean(dim=-1)))
            g = torch.sigmoid(module.mask_proj(q))
        else:
            q = g = torch.ones(theta.shape[:2], device=theta.device, dtype=theta.dtype)
        rhythm = (torch.sin(theta) * q.unsqueeze(-1)).mean(dim=-1)
        _, spikes = module.rnn(rhythm, g)
        mem, _ = module.readout(spikes)
        feats.append(mem)
    return torch.stack(feats, dim=2)


class VibeSyncEEGEncoder(nn.Module):
    """EEG (B, N, L) -> T tokens (B, T, d_out).

    rhythm_gate=False and coupling=False are the encoder ablations. dropout and random_state are used only by the
    single-flow generators (RhythmFlow needs a deterministic encoder state for zero-referencing).
    """

    def __init__(self, n_eeg_ch=63, eeg_hz=200, target_hz=20, t_fmri=16, d_out=128, osc_dim=4, hidden=64, branch=4,
                 phase_tau=2, rhythm_gate=True, coupling=True, dropout=0.0, random_state=False):
        super().__init__()
        self.ds_factor = eeg_hz // target_hz
        self.t_fmri = t_fmri
        self.osc_dim = osc_dim
        self.phase_tau = phase_tau
        self.rhythm_gate = rhythm_gate
        self.coupling = coupling
        self.sc_logit = nn.Parameter(coupling_logits(n_eeg_ch))
        self.encoder = nn.Linear(n_eeg_ch, hidden)
        layers = [nn.Linear(hidden, n_eeg_ch), nn.LayerNorm(n_eeg_ch), nn.LeakyReLU(0.1)]
        self.projection = nn.Sequential(*layers, *([nn.Dropout(dropout)] if dropout > 0 else []))
        self.akorn = RSPCOscillator(D=osc_dim)
        self.mask_proj = nn.Linear(n_eeg_ch, n_eeg_ch)
        self.rnn = RhythmGatedSpikingRNN(n_eeg_ch, n_eeg_ch, branch=branch, random_state=random_state)
        self.readout = SpikingReadout(n_eeg_ch, n_eeg_ch, random_state=random_state)
        self.temporal_smooth = nn.Conv1d(n_eeg_ch, n_eeg_ch, kernel_size=5, padding=2)
        self.out_proj = nn.Sequential(nn.Linear(n_eeg_ch, d_out), nn.LayerNorm(d_out))
        # parameters an ablation leaves unused get no gradient (needed for data-parallel training)
        if not rhythm_gate:
            self.mask_proj.requires_grad_(False)
        if not coupling:
            self.sc_logit.requires_grad_(False)

    def forward(self, eeg):
        x = F.avg_pool1d(eeg, self.ds_factor, self.ds_factor).permute(0, 2, 1).contiguous()
        drives = (self.projection(self.encoder(x[:, k])) for k in range(x.shape[1]))
        feats = rhythm_loop(self, drives, eeg.shape[0], eeg.device, gate=self.rhythm_gate, coupled=self.coupling)
        feats = F.adaptive_avg_pool1d(self.temporal_smooth(feats), self.t_fmri)
        return self.out_proj(feats.permute(0, 2, 1).contiguous())
