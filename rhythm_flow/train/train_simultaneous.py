"""Train RhythmFlow on ds002336, ds002338 or both (multi); torchrun --nproc_per_node=N for data parallel.

--variant selects a model of Table I or an ablation of Fig. 3a, --spatial_rank sets K, --split a fold or a lag.
"""

import argparse
import datetime
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Subset

from rhythm_flow.checkpoints import FINAL, save_checkpoint
from rhythm_flow.data.simultaneous_dataset import SimultaneousDataset
from rhythm_flow.models.rhythm_flow import COHORTS, VARIANTS, build_model
from rhythm_flow.train.losses import compute_losses_simultaneous

DATASETS = {"ds002336": ("ds002336",), "ds002338": ("ds002338",), "multi": ("ds002336", "ds002338")}
# variants that also change loss weights
LOSS_SETTINGS = {"no_leeg": dict(lambda_anchor=0.0, lambda_rank=0.0),
                 "conditional_flow": dict(lambda_anchor=0.0, lambda_rank=0.0)}
SPLITS = Path(__file__).resolve().parents[2] / "splits"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cohort", choices=sorted(DATASETS), required=True)
    p.add_argument("--variant", choices=sorted(VARIANTS), default="full")
    p.add_argument("--data_root", required=True, help="contains <dataset>/ and <dataset>_aligned/")
    p.add_argument("--split", nargs="+", default=None,
                   help="split file per dataset of the cohort (default splits/<dataset>.json)")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--num_epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=2, help="per GPU")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--val_every", type=int, default=2)
    p.add_argument("--patience", type=int, default=8, help="validations without a lower validation loss")
    p.add_argument("--flow_warmup_epochs", type=int, default=3)
    p.add_argument("--d_eeg", type=int, default=128)
    p.add_argument("--osc_dim", type=int, default=4)
    p.add_argument("--branch", type=int, default=4)
    p.add_argument("--anatomy_hidden", type=int, default=64)
    p.add_argument("--anatomy_depth", type=int, default=3)
    p.add_argument("--spatial_rank", type=int, default=12, help="K")
    p.add_argument("--direct_scale", type=float, default=0.1)
    p.add_argument("--lambda_static", type=float, default=1.0)
    p.add_argument("--lambda_flow", type=float, default=1.0)
    p.add_argument("--lambda_direct", type=float, default=1.0)
    p.add_argument("--lambda_derivative", type=float, default=0.5)
    p.add_argument("--lambda_anchor", type=float, default=0.1)
    p.add_argument("--lambda_rank", type=float, default=0.05)
    p.add_argument("--lambda_cond_gap", type=float, default=0.1)
    p.add_argument("--cond_gap_margin", type=float, default=0.03)
    p.add_argument("--lambda_orthogonal", type=float, default=1e-3)
    p.add_argument("--lambda_direct_smoothness", type=float, default=1e-4)
    p.add_argument("--lambda_fc", type=float, default=0.1)
    p.add_argument("--fc_pool", type=int, nargs=3, default=(2, 2, 2))
    p.add_argument("--rank_margin", type=float, default=0.03)
    p.add_argument("--rank_temperature", type=float, default=0.1)
    p.add_argument("--no_amp", action="store_true")
    args = p.parse_args(argv)
    for key, value in LOSS_SETTINGS.get(args.variant, {}).items():
        setattr(args, key, value)
    args.eeg_secs = COHORTS[args.cohort][1]
    datasets = DATASETS[args.cohort]
    args.split = args.split or [str(SPLITS / f"{d}.json") for d in datasets]
    if len(args.split) != len(datasets):
        p.error(f"--split needs one file per dataset of {args.cohort}: {datasets}")
    return args


def make_dataset(args, split):
    parts = [SimultaneousDataset(args.data_root, f, split, eeg_samples=args.eeg_secs * 200, cross_seed=args.seed)
             for f in args.split]
    return parts[0] if len(parts) == 1 else ConcatDataset(parts)


def reduce_stats(sums, count, device):
    keys = sorted(sums)
    values = torch.tensor([sums[k] for k in keys] + [float(count)], device=device)
    if dist.is_initialized():
        dist.all_reduce(values)
    return {k: values[i].item() / max(values[-1].item(), 1.0) for i, k in enumerate(keys)}


def run_epoch(model, loader, device, args, epoch, training, use_amp, optimizer=None):
    sums, count = {}, 0
    for batch in loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, stats = compute_losses_simultaneous(model, batch, device, args, epoch, training=training)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
        n = batch["eeg"].shape[0]
        count += n
        for k, v in stats.items():
            sums[k] = sums.get(k, 0.0) + float(v.item()) * n
    return reduce_stats(sums, count, device)


def main():
    args = parse_args()
    distributed = "LOCAL_RANK" in os.environ
    if distributed:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rank, world = 0, 1
    is_main = rank == 0
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    torch.set_float32_matmul_precision("high")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_set, val_set = make_dataset(args, "train"), make_dataset(args, "validation")
    sampler = (torch.utils.data.distributed.DistributedSampler(train_set, world, rank, shuffle=True, seed=args.seed)
               if distributed else None)
    val_part = Subset(val_set, range(rank, len(val_set), world)) if distributed else val_set
    workers = dict(num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_set, args.batch_size, sampler=sampler, shuffle=sampler is None, drop_last=True,
                              **workers)
    val_loader = DataLoader(val_part, args.batch_size, shuffle=False, **workers)

    model = build_model(args, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.num_epochs, 1))
    raw_model = model
    if distributed:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False)
    use_amp = device.type == "cuda" and not args.no_amp
    if is_main:
        print(f"{args.cohort} [{args.variant}, K={args.spatial_rank}] train={len(train_set)} val={len(val_set)} "
              f"world={world}", flush=True)

    best_loss, stale, val = float("inf"), 0, None
    for epoch in range(args.num_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        train = run_epoch(model, train_loader, device, args, epoch, True, use_amp, optimizer)
        scheduler.step()
        record = {"epoch": epoch + 1, "lr": optimizer.param_groups[0]["lr"], "train": train}
        stop = False
        if epoch == 0 or (epoch + 1) % args.val_every == 0:
            model.eval()
            # validation noise from a constant seed; this also sets the RNG state of the following epochs
            torch.manual_seed(args.seed + 100_000 + rank)
            torch.cuda.manual_seed_all(args.seed + 100_000 + rank)
            with torch.no_grad():
                val = record["validation"] = run_epoch(model, val_loader, device, args, epoch, False, use_amp)
            if val["total"] < best_loss:
                best_loss, stale = val["total"], 0
            else:
                stale += 1
            flag = torch.tensor(int(is_main and args.patience > 0 and stale >= args.patience), device=device)
            if dist.is_initialized():
                dist.broadcast(flag, src=0)
            stop = bool(flag.item())
        if is_main:
            print(json.dumps(record), flush=True)
            with open(save_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")
        if dist.is_initialized():
            dist.barrier()
        if stop:
            break
    if is_main:
        save_checkpoint(save_dir / FINAL, raw_model, args, epoch + 1, validation=val)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
