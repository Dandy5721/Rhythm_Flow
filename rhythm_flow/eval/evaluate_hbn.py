"""HBN benchmark evaluation of RhythmFlow (Table II and the EEG input on HBN).

Seeded per condition. Keep --batch_size 2: the encoder draws its phases per call. --eeg_inputs cross zero reuse the
anatomy and the noise of the correct EEG. scripts/eval_hbn.sh lists the kernel of each condition.
"""

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from rhythm_flow.checkpoints import add_checkpoint_arguments, resolve_checkpoint  # noqa: E402
from rhythm_flow.data.hbn_dataset import HBNDataset  # noqa: E402
from rhythm_flow.data.hbn_static import VoxelStatic  # noqa: E402
from rhythm_flow.metrics.benchmark import aggregate, evaluate_volume, roi_series  # noqa: E402
from rhythm_flow.models.anatomy import KernelAnatomy  # noqa: E402
from rhythm_flow.models.ops import temporal_center  # noqa: E402
from rhythm_flow.models.rhythm_flow import generate, load_model  # noqa: E402
from rhythm_flow.vae import decode_latents, load_vae  # noqa: E402

SEED_OFFSET = {"temporal_gen": 0, "subject_gen": 1_000_003, "joint_gen": 2_000_003, "validation": 3_000_017,
               "validation_temporal": 4_000_037}
EEG_INPUTS = ("correct", "cross", "zero")
METRICS = ("mse", "psnr", "ssim", "rsa_roi", "rsa_temporal")


def result_key(condition, eeg_input):
    return condition if eeg_input == "correct" else f"{condition}_{eeg_input}_eeg"


def _pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def _upper(m):
    return m[np.triu_indices(m.shape[0], 1)]


def extra_metrics(pred, gt):
    """RSA-ROI without the zero rule, and with regional means removed (regions constant in either volume dropped)."""
    p, g = roi_series(pred).astype(np.float64), roi_series(gt).astype(np.float64)

    def cosine(x):
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-300)
        return x @ x.T

    def correlation(x):
        x = x - x.mean(1, keepdims=True)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        return x @ x.T

    keep = (g.std(0) > 1e-10) & (p.std(0) > 1e-10)
    centered = (_pearson(_upper(correlation(p[:, keep].T)), _upper(correlation(g[:, keep].T)))
                if keep.sum() >= 3 else float("nan"))
    return {"rsa_roi_unthresholded": _pearson(_upper(cosine(p.T)), _upper(cosine(g.T))),
            "rsa_roi_centered": centered}


def summarize_extra(rows):
    out = {}
    for key in ("rsa_roi_unthresholded", "rsa_roi_centered"):
        v = np.array([r[key] for r in rows], dtype=float)
        out[key] = {"mean": float(np.nanmean(v)), "n_defined": int(np.isfinite(v).sum()), "n": int(v.size)}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_checkpoint_arguments(p)
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--split_file", default=None, help="default: splits/hbn_cohort.json")
    p.add_argument("--kernel", required=True, help="anatomy kernel (rhythm_flow.train.fit_anatomy hbn)")
    p.add_argument("--aligned_smri_dir", default=None, help="T1 in the functional grid (aligned kernels)")
    p.add_argument("--voxel_static", default=None, help="training statics (rhythm_flow.data.hbn_static)")
    p.add_argument("--voxel_seen", action="store_true", help="random effect for subjects in the statics file")
    p.add_argument("--voxel_kappa", type=float, default=0.985)
    p.add_argument("--conditions", nargs="+", default=["subject_gen", "joint_gen"], choices=list(SEED_OFFSET))
    p.add_argument("--eeg_inputs", nargs="+", default=["correct"], choices=EEG_INPUTS)
    p.add_argument("--extra_metrics", action="store_true")
    p.add_argument("--n_steps", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--cross_seed", type=int, default=2027, help="subject mapping of the cross-subject EEG")
    p.add_argument("--max_subjects", type=int, default=0, help="first N subjects per condition (0 = all)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if args.eeg_inputs[0] != "correct":
        p.error("--eeg_inputs must start with correct")

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device)
    checkpoint = resolve_checkpoint(args)
    model, ckpt = load_model(checkpoint, device, cohort="hbn")
    kernel = KernelAnatomy(args.kernel, device, args.aligned_smri_dir)
    vox = (VoxelStatic(args.kernel, args.voxel_static, device, args.aligned_smri_dir, args.voxel_seen, args.voxel_kappa)
           if args.voxel_static else None)
    vae = load_vae(device)
    cross = "cross" in args.eeg_inputs

    out = {"model": "rhythm_flow", "checkpoint": checkpoint, "checkpoint_epoch": ckpt.get("epoch"),
           "kernel": args.kernel, "voxel_static": bool(vox), "voxel_seen": args.voxel_seen, "seed": args.seed,
           "n_steps": args.n_steps, "per_subject": {}}
    if args.extra_metrics:
        out["extra"] = {}
    for condition in args.conditions:
        seed = args.seed + SEED_OFFSET[condition]
        random.seed(seed)
        np.random.seed(seed % (2 ** 32 - 1))
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        dataset = HBNDataset(args.cache_dir, condition, args.split_file, cross_seed=args.cross_seed if cross else None)
        if args.max_subjects > 0:
            dataset = Subset(dataset, range(min(args.max_subjects, len(dataset))))
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                            pin_memory=True)
        rows = {e: [] for e in args.eeg_inputs}
        with torch.no_grad():
            for batch in loader:
                sids = list(batch["subject_id"])
                eeg, target, smri = batch["eeg"].to(device), batch["fmri_enc"].to(device), batch["smri_enc"].to(device)
                inputs = {"correct": eeg, "zero": torch.zeros_like(eeg)}
                if cross:
                    inputs["cross"] = batch["cross_eeg"].to(device)
                anatomy = kernel(smri, sids)
                features = model.encode_eeg(torch.cat([inputs[e] for e in args.eeg_inputs]))
                noise = torch.randn_like(temporal_center(target))
                target_vox = decode_latents(vae, target)
                static = vox(smri, sids) if vox is not None else None
                for e, f in zip(args.eeg_inputs, features.chunk(len(args.eeg_inputs))):
                    pred_vox = decode_latents(vae, generate(model, noise, f, anatomy, args.n_steps))
                    if static is not None:
                        pred_vox = pred_vox.to(device)
                        pred_vox = (pred_vox - pred_vox.mean(-1, keepdim=True) + static[..., None]).cpu()
                    for b, sid in enumerate(sids):
                        pv, gv = pred_vox[b].numpy(), target_vox[b].numpy()
                        row = {"subject_id": sid, **evaluate_volume(pv, gv)}
                        if args.extra_metrics:
                            row.update(extra_metrics(pv, gv))
                        rows[e].append(row)
        for e, r in rows.items():
            key = result_key(condition, e)
            out[key] = aggregate([{k: x[k] for k in METRICS} for x in r])
            out["per_subject"][key] = r
            if args.extra_metrics:
                out["extra"][key] = summarize_extra(r)
            print(key, {k: round(v["mean"], 4) for k, v in out[key].items()}, flush=True)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
