"""Sine-difference Kuramoto encoder: the `kuramoto` encoder ablation of RhythmFlow, the `kuramoto` single-flow
generator and the ROI predictor."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from rhythm_flow.models.vibesync import RhythmGatedSpikingRNN, SpikingReadout, coupling_graph, coupling_logits


class GraphVectorKuramoto(nn.Module):
    """Coupled vector Kuramoto step with learned phase lags on a graph A."""

    def __init__(self, N, D=2, K=1.0, dt=0.1, alpha_scale=1.0):
        super().__init__()
        self.K = K
        self.dt = dt
        self.alpha_scale = alpha_scale
        self.omega = nn.Parameter(torch.randn(N, D) * 0.1)
        self.kappa = nn.Parameter(torch.ones(N, D))
        self.direction_learner = nn.Parameter(torch.randn(N, N) * 0.01)

    def forward(self, theta_prev, gamma, A):
        """theta_prev (B, N, D), gamma (B, N), A (B, N, N)."""
        B, H, D = theta_prev.shape
        A_lat = torch.relu(0.5 * (A + A.transpose(1, 2))) + 1e-6
        cost = 1.0 / A_lat
        c_min = cost.min(dim=1, keepdim=True)[0].min(dim=2, keepdim=True)[0]
        c_max = cost.max(dim=1, keepdim=True)[0].max(dim=2, keepdim=True)[0]
        norm_cost = (cost - c_min) / (c_max - c_min + 1e-6)
        direction = self.direction_learner - self.direction_learner.T
        alpha = (self.alpha_scale * torch.tanh(direction).unsqueeze(0) * norm_cost).unsqueeze(-1)

        phase_diff = theta_prev.unsqueeze(1) - theta_prev.unsqueeze(2) - alpha
        coupling = (self.K / float(H)) * torch.sum(A_lat.unsqueeze(-1) * torch.sin(phase_diff), dim=2)
        drive = self.kappa.view(1, H, D) * torch.sin(gamma.unsqueeze(-1) - theta_prev)
        return theta_prev + self.dt * (self.omega.view(1, H, D) + coupling + drive)


class KuramotoEEGEncoder(nn.Module):
    """Kuramoto + rhythm gate + spiking RNN encoder: EEG (B, N, L) -> tokens (B, T, d_out).

    graph="relu" is the identity-initialised graph of the ROI predictor checkpoint.
    """

    def __init__(self, n_eeg_ch=128, eeg_hz=200, target_hz=20, t_fmri=16, d_out=256, osc_dim=4, k_coupling=1.0,
                 dt=0.1, hidden=64, branch=4, phase_tau=2, graph="softplus", dropout=0.0, random_state=False):
        super().__init__()
        self.n_eeg_ch = n_eeg_ch
        self.t_fmri = t_fmri
        self.phase_tau = phase_tau
        self.osc_dim = osc_dim
        self.ds_factor = eeg_hz // target_hz
        self.graph = graph
        self.sc_logit = nn.Parameter(coupling_logits(n_eeg_ch, graph))
        self.encoder = nn.Linear(n_eeg_ch, hidden)
        layers = [nn.Linear(hidden, n_eeg_ch), nn.LayerNorm(n_eeg_ch), nn.LeakyReLU(0.1)]
        self.projection = nn.Sequential(*layers, *([nn.Dropout(dropout)] if dropout > 0 else []))
        self.kuramoto = GraphVectorKuramoto(N=n_eeg_ch, D=osc_dim, K=k_coupling, dt=dt)
        self.mask_proj = nn.Linear(n_eeg_ch, n_eeg_ch)
        self.rnn = RhythmGatedSpikingRNN(n_eeg_ch, n_eeg_ch, branch=branch, random_state=random_state)
        self.readout = SpikingReadout(n_eeg_ch, n_eeg_ch, random_state=random_state)
        self.temporal_smooth = nn.Conv1d(n_eeg_ch, n_eeg_ch, kernel_size=5, padding=2)
        self.out_proj = nn.Sequential(nn.Linear(n_eeg_ch, d_out), nn.LayerNorm(d_out))

    def forward(self, eeg):
        B, device = eeg.shape[0], eeg.device
        x = F.avg_pool1d(eeg, self.ds_factor, self.ds_factor).permute(0, 2, 1).contiguous()
        sc = coupling_graph(self.sc_logit, self.graph).unsqueeze(0).expand(B, -1, -1)
        theta = torch.zeros(B, self.n_eeg_ch, self.osc_dim, device=device)
        self.rnn.reset(B, device)
        self.readout.reset(B, device)
        history, feats = [], []
        for k in range(x.shape[1]):
            theta = self.kuramoto(theta, self.projection(self.encoder(x[:, k])), sc)
            history.append(theta)
            q = 0.5 * (1.0 + torch.sin(history[max(0, k - self.phase_tau)].mean(dim=-1)))
            _, spikes = self.rnn((torch.sin(theta) * q.unsqueeze(-1)).mean(dim=-1), torch.sigmoid(self.mask_proj(q)))
            mem, _ = self.readout(spikes)
            feats.append(mem)
        feats = F.adaptive_avg_pool1d(self.temporal_smooth(torch.stack(feats, dim=2)), self.t_fmri)
        return self.out_proj(feats.permute(0, 2, 1).contiguous())
