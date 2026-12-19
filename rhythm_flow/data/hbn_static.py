"""Static images (temporal mean of the decoded first window) of the HBN training subjects, for the voxel static.

S(x) = S_bar + k(x)^T (K + lambda I)^-1 (S_train - S_bar) with the anatomy kernel; seen subjects add kappa (S_own - S).
"""

import argparse
from pathlib import Path

import torch

from rhythm_flow.data.hbn_dataset import HBNDataset
from rhythm_flow.models.anatomy import squared_distances
from rhythm_flow.vae import load_vae


class VoxelStatic:
    def __init__(self, kernel_path, statics_path, device, aligned_smri_dir=None, seen=False, kappa=0.985):
        kd = torch.load(kernel_path, map_location="cpu", weights_only=False)
        st = torch.load(statics_path, map_location="cpu", weights_only=False)
        self.device = device
        self.features = kd.get("features", "old")
        self.aligned_smri_dir = Path(aligned_smri_dir) if aligned_smri_dir else None
        if self.features != "old" and self.aligned_smri_dir is None:
            raise ValueError(f"{kernel_path} uses {self.features!r} sMRI features: give aligned_smri_dir")
        self.Zt = kd["Zt"].to(device).double()
        self.mu, self.sd, self.gamma = kd["mu"].to(device), kd["sd"].to(device), kd["gamma"]
        self.median = squared_distances(self.Zt, self.Zt).median()
        K = torch.exp(-self.gamma * squared_distances(self.Zt, self.Zt) / self.median)
        self.K_inv = torch.linalg.inv(K + kd["lam"] * torch.eye(len(self.Zt), device=device, dtype=torch.double))
        Y = st["static"].to(device)
        self.mean = Y.float().mean(0)
        self.Y_centered = (Y.float() - self.mean).half().flatten(1)
        self.own = {s: i for i, s in enumerate(st["subject_ids"])} if seen else {}
        self.statics, self.kappa = st["static"], kappa

    def _features(self, smri, subject_ids):
        x = smri.flatten(1).float().to(self.device)
        if self.features != "old":
            aligned = torch.stack([torch.load(self.aligned_smri_dir / f"{s}.pt", map_location="cpu", weights_only=False)
                                   ["smri_bold_enc"].float() for s in subject_ids]).flatten(1).to(self.device)
            x = aligned if self.features == "aligned" else torch.cat([x, aligned], 1)
        return ((x - self.mu) / self.sd).double()

    @torch.no_grad()
    def __call__(self, smri, subject_ids):
        """(B, H, W, D) static images for the sMRI latents (B, C, h, w, d) of the given subjects."""
        z = self._features(smri, subject_ids)
        W = (torch.exp(-self.gamma * squared_distances(z, self.Zt) / self.median) @ self.K_inv).half()
        S = (W @ self.Y_centered).float().view(len(subject_ids), *self.mean.shape) + self.mean
        for b, s in enumerate(subject_ids):
            if s in self.own:
                S[b] = S[b] + self.kappa * (self.statics[self.own[s]].to(self.device).float() - S[b])
        return S


@torch.no_grad()
@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--split_file", default=None, help="default: splits/hbn_cohort.json")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    vae = load_vae(device)
    dataset = HBNDataset(args.cache_dir, "training", args.split_file)
    ids, statics = [], []
    for i in range(len(dataset)):
        item = dataset[i]
        z = item["fmri_enc"][None].to(device)
        frames = torch.stack([vae.decode(z[:, :, t])[:, 0] for t in range(z.shape[2])], dim=-1)
        statics.append(frames.mean(-1)[0].half().cpu())
        ids.append(item["subject_id"])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"subject_ids": ids, "static": torch.stack(statics)}, args.output)


if __name__ == "__main__":
    main()
