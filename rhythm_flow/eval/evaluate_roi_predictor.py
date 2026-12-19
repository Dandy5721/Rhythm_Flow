"""Benchmark scores of the ROI predictor on the de-standardised region-level HBN cache.

Seeded per condition; keep --batch_size 8 (the encoder draws its spiking state per batch).
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, Subset

from rhythm_flow.checkpoints import add_checkpoint_arguments, resolve_checkpoint
from rhythm_flow.data.hbn_roi_cache import ROIWindowDataset, region_statistics
from rhythm_flow.metrics.benchmark import aggregate, compute_rsa_roi, compute_rsa_temporal
from rhythm_flow.models.roi_predictor import load_roi_predictor

SEED_OFFSET = {"temporal_gen": 0, "subject_gen": 1_000_003, "joint_gen": 2_000_003}


def window_metrics(pred, gt):
    """Scores of one (T, R) prediction against its target; regions where either series is flat are skipped."""
    kept = [r for r in range(gt.shape[1]) if gt[:, r].std() >= 1e-8 and pred[:, r].std() >= 1e-8]
    r_vals = [pearsonr(pred[:, r], gt[:, r])[0] for r in kept]
    sq = (pred - gt) ** 2
    return {"rsa_roi": compute_rsa_roi(gt, pred), "rsa_temporal": compute_rsa_temporal(gt, pred),
            "pearson_r": float(np.mean(r_vals)) if r_vals else 0.0,
            "roi_mse": float(sq[:, kept].mean(0).mean()) if kept else float(sq.mean())}


def summarize(per_subject):
    """Mean and population standard deviation of every score, per condition."""
    return {cond: aggregate([{k: v for k, v in r.items() if k != "subject_id"} for r in rows])
            for cond, rows in per_subject.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_checkpoint_arguments(p)
    p.add_argument("--cache_dir", required=True, help="region-level HBN cache")
    p.add_argument("--conditions", nargs="+", default=list(SEED_OFFSET), choices=list(SEED_OFFSET))
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--max_subjects", type=int, default=0, help="0 = all")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", required=True)
    args = p.parse_args()

    device = torch.device(args.device)
    checkpoint = resolve_checkpoint(args)
    model, ckpt = load_roi_predictor(checkpoint, device)
    mean, std = region_statistics(args.cache_dir)
    per_subject = {}
    for condition in args.conditions:
        seed = args.seed + SEED_OFFSET[condition]
        random.seed(seed)
        np.random.seed(seed % (2 ** 32 - 1))
        torch.manual_seed(seed)
        dataset = ROIWindowDataset(args.cache_dir, condition)
        if args.max_subjects > 0:
            dataset = Subset(dataset, range(min(args.max_subjects, len(dataset))))
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        rows = []
        with torch.no_grad():
            for batch in loader:
                pred = model(batch["eeg"].to(device)).float().cpu().numpy() * std + mean
                gt = batch["roi"].numpy() * std + mean
                for b, sid in enumerate(batch["subject_id"]):
                    rows.append({"subject_id": sid, **window_metrics(pred[b], gt[b])})
        per_subject[condition] = rows
    out = {"model": "roi_predictor", "checkpoint": checkpoint, "checkpoint_epoch": ckpt.get("epoch"),
           "per_subject": per_subject, **summarize(per_subject)}
    for condition in args.conditions:
        print(condition, {k: round(v["mean"], 4) for k, v in out[condition].items()}, flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
