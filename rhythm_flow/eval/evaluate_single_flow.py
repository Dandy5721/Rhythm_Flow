"""HBN benchmark evaluation of a single-flow generator (Table II), one subject per batch, 50 Euler steps.

--n_shards K --shard k scores subjects k, k + K, ... with the seed + 7919 k stream (K = 1: sequential run); --merge
combines the shards.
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
from rhythm_flow.eval.evaluate_hbn import SEED_OFFSET  # noqa: E402
from rhythm_flow.metrics.benchmark import aggregate, evaluate_volume  # noqa: E402
from rhythm_flow.models.single_flow import load_single_flow, sample  # noqa: E402
from rhythm_flow.vae import decode_latents, load_vae  # noqa: E402

SHARD_SEED_STRIDE = 7919


def evaluate(args):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device)
    model, ckpt = load_single_flow(args.checkpoint, device)
    vae = load_vae(device)
    out = {"model": "single_flow", "variant": model.config["variant"], "checkpoint": args.checkpoint,
           "checkpoint_epoch": ckpt.get("epoch"), "seed": args.seed, "n_steps": args.n_steps, "n_shards": args.n_shards,
           "shard": args.shard, "conditions": args.conditions, "per_subject": {}}
    for condition in args.conditions:
        seed = args.seed + SEED_OFFSET[condition] + SHARD_SEED_STRIDE * args.shard
        random.seed(seed)
        np.random.seed(seed % (2 ** 32 - 1))
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        dataset = HBNDataset(args.cache_dir, condition, args.split_file)
        n = min(args.max_subjects, len(dataset)) if args.max_subjects > 0 else len(dataset)
        indices = list(range(args.shard, n, args.n_shards))
        loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False, num_workers=args.num_workers,
                            pin_memory=True)
        rows = []
        with torch.no_grad():
            for index, batch in zip(indices, loader):
                target, eeg, smri = batch["fmri_enc"].to(device), batch["eeg"].to(device), batch["smri_enc"].to(device)
                prediction = sample(model, torch.randn_like(target), eeg, smri, args.n_steps)
                metrics = evaluate_volume(decode_latents(vae, prediction)[0].numpy(),
                                          decode_latents(vae, target)[0].numpy())
                rows.append({"subject_id": batch["subject_id"][0], "index": index, **metrics})
        out["per_subject"][condition] = rows
        print(condition, len(rows), "subjects", flush=True)
        write(out, args.output)
    out["complete"] = True
    if args.n_shards == 1:
        out = merge([out])
    write(out, args.output)


def merge(shards):
    """Combine complete shards into one result in dataset order."""
    first = shards[0]
    shard_ids = sorted(s["shard"] for s in shards)
    if not all(s.get("complete") for s in shards) or shard_ids != list(range(first["n_shards"])):
        raise SystemExit("merge needs every shard, each complete")
    out = {k: first[k] for k in ("model", "variant", "checkpoint", "checkpoint_epoch", "seed", "n_steps", "n_shards")}
    out["per_subject"] = {}
    for condition in first["conditions"]:
        rows = sorted((r for s in shards for r in s["per_subject"][condition]), key=lambda r: r["index"])
        if [r["index"] for r in rows] != list(range(len(rows))):
            raise SystemExit(f"{condition}: subjects missing from the shards")
        rows = [{k: v for k, v in r.items() if k != "index"} for r in rows]
        out[condition] = aggregate([{k: v for k, v in r.items() if k != "subject_id"} for r in rows])
        out["per_subject"][condition] = rows
        print(condition, {k: round(v["mean"], 4) for k, v in out[condition].items()})
    return out


def write(out, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path + ".tmp").write_text(json.dumps(out, indent=1))
    os.replace(path + ".tmp", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--merge", nargs="+", default=None, help="shard files to combine")
    add_checkpoint_arguments(p)
    p.add_argument("--cache_dir")
    p.add_argument("--split_file", default=None, help="default: splits/hbn_cohort.json")
    p.add_argument("--conditions", nargs="+", default=["temporal_gen", "subject_gen", "joint_gen"],
                   choices=list(SEED_OFFSET))
    p.add_argument("--n_shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_subjects", type=int, default=0, help="first N subjects per condition (0 = all)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if args.merge:
        write(merge([json.loads(Path(f).read_text()) for f in args.merge]), args.output)
    elif not args.cache_dir:
        p.error("give --cache_dir, or --merge")
    elif not 0 <= args.shard < args.n_shards:
        p.error("--shard must lie in [0, n_shards)")
    else:
        args.checkpoint = resolve_checkpoint(args)
        evaluate(args)


if __name__ == "__main__":
    main()
