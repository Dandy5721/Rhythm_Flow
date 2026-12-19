"""Region-level HBN cache (64 benchmark regions of both decoded windows) for the ROI predictor and NeuroBOLT.

Stages: extract (GPU) -> <out_dir>/raw, finalize (z-scoring from the training subjects), apply (another cache's
statistics). Layout: <out_dir>/<split>/<subject>/windows.npz with eeg (1, 128, 6000) and roi (1, 16, 64).
"""

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from rhythm_flow.data.hbn_dataset import assign_split

SPLIT = Path(__file__).resolve().parents[2] / "splits" / "hbn_cohort.json"
# subject split -> names of its (first, later) fMRI window
WINDOWS = {"train": ("train", "temporal_gen"), "val": ("val", None), "test": ("subject_gen", "joint_gen")}
ALL_SPLITS = ("train", "val", "temporal_gen", "subject_gen", "joint_gen")


class ROIWindowDataset(Dataset):
    """Items {eeg (n_ch, samples), roi (t_fmri, n_rois), subject_id} of one split, in sorted subject order."""

    def __init__(self, cache_dir, split):
        split_dir = Path(cache_dir) / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"{split_dir} not found")
        self.items = []
        for sid in sorted(os.listdir(split_dir)):
            path = split_dir / sid / "windows.npz"
            if path.is_file():
                d = np.load(path)
                self.items.append((sid, d["eeg"][0], d["roi"][0]))
        if not self.items:
            raise RuntimeError(f"no windows in {split_dir}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        sid, eeg, roi = self.items[index]
        return {"eeg": torch.from_numpy(eeg), "roi": torch.from_numpy(roi), "subject_id": sid}


def region_statistics(cache_dir):
    """(mean, std) per region from manifest.json, to undo the z-scoring before scoring."""
    manifest = json.loads((Path(cache_dir) / "manifest.json").read_text())
    return np.asarray(manifest["roi_mean"], np.float32), np.asarray(manifest["roi_std"], np.float32)


def extract(files, raw, device, num_shards, shard_index):
    from rhythm_flow.metrics.benchmark import roi_series
    from rhythm_flow.vae import decode_latents, load_vae

    raw.mkdir(parents=True, exist_ok=True)
    vae = load_vae(device)
    mine = files[shard_index::num_shards]
    with torch.inference_mode():
        for i, path in enumerate(mine, 1):
            sid = Path(path).stem
            out = raw / f"{sid}.npz"
            if out.exists():
                continue
            d = torch.load(path, map_location="cpu", weights_only=False)
            eeg = d["eeg"].float().numpy()
            lo, hi = eeg.min(), eeg.max()
            eeg = (eeg - lo) / (hi - lo) if hi > lo else eeg * 0.0
            rois = [roi_series(decode_latents(vae, d[key].float()[None].to(device))[0].numpy()).astype(np.float32)
                    for key in ("fmri_enc_0", "fmri_enc_16")]
            np.savez(raw / f"{sid}.tmp.npz", eeg=eeg.astype(np.float32), roi0=rois[0], roi16=rois[1])
            os.replace(raw / f"{sid}.tmp.npz", out)
            if i % 50 == 0 or i == len(mine):
                print(f"shard {shard_index}: {i}/{len(mine)}", flush=True)


def write_splits(out_dir, raw, subjects, labels, scale, mean, std, splits):
    counts = {}
    for sid in subjects:
        r = np.load(raw / f"{sid}.npz")
        for name, roi in zip(WINDOWS[labels[sid]], (r["roi0"], r["roi16"])):
            if name is None or name not in splits:
                continue
            (out_dir / name / sid).mkdir(parents=True, exist_ok=True)
            np.savez(out_dir / name / sid / "windows.npz", eeg=r["eeg"][None],
                     roi=(((roi / scale) - mean) / std).astype(np.float32)[None])
            counts[name] = counts.get(name, 0) + 1
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("extract", "finalize", "apply"), required=True)
    p.add_argument("--cache_dir", required=True, help="HBN latent cache")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--raw_dir", default=None, help="region series of the extract stage (default: <out_dir>/raw)")
    p.add_argument("--split_file", default=str(SPLIT))
    p.add_argument("--stats_manifest", default=None, help="apply: manifest.json of the cache whose statistics are used")
    p.add_argument("--splits", nargs="+", default=list(ALL_SPLITS), choices=ALL_SPLITS)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_index", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    raw = Path(args.raw_dir) if args.raw_dir else out_dir / "raw"
    files = sorted(glob.glob(os.path.join(args.cache_dir, "*.pt")))
    if args.stage == "extract":
        extract(files, raw, torch.device(args.device), args.num_shards, args.shard_index)
        return
    subjects = [Path(f).stem for f in files]
    labels = assign_split(subjects, args.split_file)
    if args.stage == "apply":
        subjects = [s for s in subjects if set(WINDOWS[labels[s]]) & set(args.splits)]
    missing = [s for s in subjects if not (raw / f"{s}.npz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} subjects not extracted yet, e.g. {missing[:3]}")
    if args.stage == "finalize":
        train = np.stack([np.load(raw / f"{s}.npz")["roi0"] for s in subjects if labels[s] == "train"])
        scale = float(train.std()) or 1.0
        z = (train / scale).reshape(-1, train.shape[-1])
        mean, std = z.mean(0), z.std(0)
        source = "training subjects of this cache"
    else:
        if not args.stats_manifest:
            p.error("--stage apply needs --stats_manifest")
        stats = json.loads(Path(args.stats_manifest).read_text())
        scale = float(stats["roi_scale"])
        mean, std = np.asarray(stats["roi_mean"], np.float32), np.asarray(stats["roi_std"], np.float32)
        source = str(args.stats_manifest)
    counts = write_splits(out_dir, raw, subjects, labels, scale, mean, std, set(args.splits))
    manifest = {"roi_scale": scale, "roi_mean": np.asarray(mean).tolist(), "roi_std": np.asarray(std).tolist(),
                "statistics_from": source, "counts": counts,
                "subjects": {split: [s for s in subjects if labels[s] == split] for split in WINDOWS}}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("done", counts, "roi_scale", scale)


if __name__ == "__main__":
    main()
