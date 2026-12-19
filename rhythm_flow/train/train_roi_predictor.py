"""Train the ROI predictor on the region-level HBN cache: MSE + 0.5 (1 - Pearson r), AdamW, warm-restart cosine.

The reported model: 20 epochs, batch 8 per GPU on two GPUs (--gpus 0,1), last epoch.
"""

import argparse
import os
import random
import socket
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from rhythm_flow.checkpoints import FINAL, save_checkpoint
from rhythm_flow.data.hbn_roi_cache import ROIWindowDataset
from rhythm_flow.models.roi_predictor import ROIPredictor


def pearson_loss(pred, target):
    """1 - mean Pearson r over frames, per window and region."""
    p = pred - pred.mean(dim=1, keepdim=True)
    t = target - target.mean(dim=1, keepdim=True)
    r = (p * t).mean(dim=1) / (p.std(dim=1).clamp(min=1e-6) * t.std(dim=1).clamp(min=1e-6))
    return 1.0 - r.mean()


def roi_loss(pred, target, w_mse, w_corr):
    return w_mse * F.mse_loss(pred, target) + w_corr * pearson_loss(pred, target)


def worker(rank, gpus, args, port):
    world = len(gpus)
    if world > 1:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        dist.init_process_group("nccl", rank=rank, world_size=world)
    if args.seed is not None:
        random.seed(args.seed + rank)
        np.random.seed(args.seed + rank)
        torch.manual_seed(args.seed + rank)
    torch.cuda.set_device(gpus[rank])
    device = torch.device(f"cuda:{gpus[rank]}")

    train_set = ROIWindowDataset(args.cache_dir, "train")
    val_set = ROIWindowDataset(args.cache_dir, "val")
    train_sampler = DistributedSampler(train_set, world, rank, shuffle=True) if world > 1 else None
    val_sampler = DistributedSampler(val_set, world, rank, shuffle=False) if world > 1 else None
    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=train_sampler,
                              shuffle=train_sampler is None, num_workers=args.num_workers, pin_memory=True,
                              drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, sampler=val_sampler, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    eeg, roi = train_set[0]["eeg"], train_set[0]["roi"]
    model = ROIPredictor(n_eeg_ch=eeg.shape[0], t_fmri=roi.shape[0], n_rois=roi.shape[1], d_eeg=args.d_eeg,
                         osc_dim=args.osc_dim, branch=args.branch).to(device)
    net = DistributedDataParallel(model, device_ids=[gpus[rank]]) if world > 1 else model
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=200, T_mult=2)
    if rank == 0:
        print(f"train {len(train_set)} windows, val {len(val_set)} windows", flush=True)

    def mean_over_ranks(x):
        if world > 1:
            dist.all_reduce(x, op=dist.ReduceOp.SUM)
            x = x / world
        return x.item()

    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        net.train()
        total, n = torch.zeros((), device=device), 0
        for batch in train_loader:
            loss = roi_loss(net(batch["eeg"].to(device)), batch["roi"].to(device), args.w_mse, args.w_corr)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            total += loss.detach()
            n += 1
        train_loss = mean_over_ranks(total / max(n, 1))
        if epoch == 0 or (epoch + 1) % 10 == 0:
            net.eval()
            total, n = torch.zeros((), device=device), 0
            with torch.no_grad():
                for batch in val_loader:
                    total += roi_loss(net(batch["eeg"].to(device)), batch["roi"].to(device), args.w_mse, args.w_corr)
                    n += 1
            val_loss = mean_over_ranks(total / max(n, 1))
            if rank == 0:
                print(f"epoch {epoch + 1}: train {train_loss:.4f}, val {val_loss:.4f}", flush=True)
    if rank == 0:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        save_checkpoint(Path(args.output_dir) / FINAL, model, args, args.epochs)
        print(f"wrote {Path(args.output_dir) / FINAL}", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache_dir", required=True, help="region-level HBN cache")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--gpus", default="0", help="comma-separated GPU indices, one process each")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=8, help="per GPU")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--w_mse", type=float, default=1.0)
    p.add_argument("--w_corr", type=float, default=0.5)
    p.add_argument("--d_eeg", type=int, default=256)
    p.add_argument("--osc_dim", type=int, default=4)
    p.add_argument("--branch", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=None, help="unset for the reported model")
    args = p.parse_args()
    gpus = [int(g) for g in args.gpus.split(",")]
    if len(gpus) == 1:
        worker(0, gpus, args, None)
    else:
        mp.spawn(worker, args=(gpus, args, free_port()), nprocs=len(gpus), join=True)


if __name__ == "__main__":
    main()
