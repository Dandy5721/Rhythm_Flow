"""ROI predictor of the HBN benchmark: Kuramoto EEG encoder at the EEG rate + per-frame MLP -> 64 region series."""

import torch
import torch.nn as nn

from rhythm_flow.models.kuramoto import KuramotoEEGEncoder


class ROIDecoder(nn.Module):
    """Per-frame MLP d_eeg -> n_rois."""

    def __init__(self, d_eeg, n_rois, hidden=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_eeg, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_rois))

    def forward(self, feats):
        return self.net(feats)


class ROIPredictor(nn.Module):
    """EEG (B, n_eeg_ch, samples) -> region series (B, t_fmri, n_rois)."""

    def __init__(self, n_eeg_ch=128, eeg_hz=200, t_fmri=16, n_rois=64, d_eeg=256, osc_dim=4, branch=4, hidden=256,
                 dropout=0.1):
        super().__init__()
        self.config = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        self.eeg_encoder = KuramotoEEGEncoder(n_eeg_ch, eeg_hz=eeg_hz, target_hz=eeg_hz, t_fmri=t_fmri, d_out=d_eeg,
                                              osc_dim=osc_dim, k_coupling=1.0, dt=0.1, hidden=64, branch=branch,
                                              graph="relu", dropout=dropout, random_state=True)
        self.roi_decoder = ROIDecoder(d_eeg, n_rois, hidden=hidden, dropout=dropout)

    def forward(self, eeg):
        return self.roi_decoder(self.eeg_encoder(eeg))


def load_roi_predictor(path, device):
    """Model of a release or original checkpoint (strict loading), in eval mode, and the checkpoint dict."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    config = ckpt.get("config")
    if config is None:
        args = ckpt["args"]
        config = dict(n_eeg_ch=ckpt["n_eeg_ch"], t_fmri=ckpt["t_fmri"], n_rois=ckpt["n_rois"], d_eeg=args["d_eeg"],
                      osc_dim=args["osc_dim"], branch=args["branch"])
    model = ROIPredictor(**config).to(device)
    model.load_state_dict({k.removeprefix("module."): v for k, v in ckpt["model"].items()}, strict=True)
    return model.eval(), ckpt
