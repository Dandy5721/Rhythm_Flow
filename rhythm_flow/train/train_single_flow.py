"""Train a single-flow generator on HBN (flow matching in the VAE latent, velocity loss, t = sigmoid(N(-0.6, 0.9))).

The reported models: 300 epochs, batch 4 on one GPU, seeds 2027, 1 and 2, last epoch.
"""

import argparse
import json
import os
import random
import socket
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from rhythm_flow.checkpoints import FINAL, save_checkpoint
from rhythm_flow.data.hbn_dataset import HBNDataset
from rhythm_flow.models.single_flow import VARIANTS, build_single_flow
from rhythm_flow.train.losses import sample_flow_time


def flow_matching_loss(model, batch, device):
    x1 = batch["fmri_enc"].to(device)
    eeg, smri = batch["eeg"].to(device), batch["smri_enc"].to(device)
    b = x1.shape[0]
    x0 = torch.randn_like(x1)
    t = sample_flow_time(b, device).view(b, 1, 1, 1, 1, 1)
    xt = t * x1 + (1 - t) * x0
    v_pred = (model(xt, t.view(b), eeg=eeg, smri=smri) - xt) / (1 - t).clamp(min=1e-3)
    return (v_pred - (x1 - x0)).pow(2).mean()


def make_optimizer(model, args):
    """The softplus graph logits get their own group (no weight decay, eps 1e-16): their gradients are tiny."""
    graph = [p for n, p in model.named_parameters() if n.endswith("sc_logit")] if args.graph == "softplus" else []
    graph_ids = {id(p) for p in graph}
    groups = [{"params": [p for p in model.parameters() if id(p) not in graph_ids]}]
    if graph:
        groups.append({"params": graph, "weight_decay": 0.0, "eps": 1e-16})
    return torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)


def worker(rank, gpus, args, port):
    world = len(gpus)
    if world > 1:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        dist.init_process_group("nccl", rank=rank, world_size=world)
    seed = args.seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_device(gpus[rank])
    device = torch.device(f"cuda:{gpus[rank]}")

    train_set = HBNDataset(args.cache_dir, "training", args.split_file)
    val_set = HBNDataset(args.cache_dir, "validation", args.split_file)
    train_sampler = DistributedSampler(train_set, world, rank, shuffle=True)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=train_sampler,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, sampler=DistributedSampler(val_set, world, rank,
                            shuffle=False), num_workers=args.num_workers, pin_memory=True)

    model = build_single_flow(args.variant, d_eeg=args.d_eeg, dim=args.dim, depth=args.depth, osc_dim=args.osc_dim,
                              branch=args.branch, graph=args.graph).to(device)
    net = DistributedDataParallel(model, device_ids=[gpus[rank]], find_unused_parameters=True) if world > 1 else model
    optimizer = make_optimizer(model, args)
    steps_per_epoch = len(train_set) // (args.batch_size * world)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=args.cosine_epochs * steps_per_epoch, T_mult=2)
    save_dir = Path(args.save_dir)
    if rank == 0:
        save_dir.mkdir(parents=True, exist_ok=True)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"single flow [{args.variant}] seed {args.seed}: {n_params / 1e6:.1f}M parameters, {world} GPU(s)",
              flush=True)

    def mean_over_ranks(x):
        if world > 1:
            dist.all_reduce(x, op=dist.ReduceOp.SUM)
            x = x / world
        return x.item()

    for epoch in range(args.num_epochs):
        train_sampler.set_epoch(epoch)
        net.train()
        total, n = torch.zeros((), device=device), 0
        for batch in train_loader:
            loss = flow_matching_loss(net, batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            total += loss.detach()
            n += 1
        record = {"epoch": epoch + 1, "train": mean_over_ranks(total / max(n, 1))}
        if epoch == 0 or (epoch + 1) % args.val_every == 0:
            net.eval()
            total, n = torch.zeros((), device=device), 0
            with torch.no_grad():
                for batch in val_loader:
                    total += flow_matching_loss(net, batch, device)
                    n += 1
            record["validation"] = mean_over_ranks(total / max(n, 1))
            record["lr"] = optimizer.param_groups[0]["lr"]
            if rank == 0:
                print(json.dumps(record), flush=True)
                with open(save_dir / "metrics.jsonl", "a") as f:
                    f.write(json.dumps(record) + "\n")
    if rank == 0:
        save_checkpoint(save_dir / FINAL, model, args, args.num_epochs)
        print(f"wrote {save_dir / FINAL}", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=VARIANTS, default="kuramoto")
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--split_file", default=None, help="default: splits/hbn_cohort.json")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--gpus", default="0", help="comma-separated GPU indices, one process each")
    p.add_argument("--seed", type=int, default=2027, help="process r uses seed + r")
    p.add_argument("--num_epochs", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=4, help="per GPU")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--cosine_epochs", type=int, default=500, help="first period of the cosine schedule")
    p.add_argument("--val_every", type=int, default=10)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--d_eeg", type=int, default=256)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--osc_dim", type=int, default=4)
    p.add_argument("--branch", type=int, default=4)
    p.add_argument("--graph", choices=("softplus", "relu"), default="softplus", help="electrode-graph parameterisation")
    args = p.parse_args()
    gpus = [int(g) for g in args.gpus.split(",")]
    if len(gpus) == 1:
        worker(0, gpus, args, None)
    else:
        mp.spawn(worker, args=(gpus, args, free_port()), nprocs=len(gpus), join=True)


if __name__ == "__main__":
    main()
