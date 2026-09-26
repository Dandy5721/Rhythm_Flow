"""Train Rhythm Flow on HBN.

    python -m rhythm_flow.train.train_hbn --cache_dir <hbn cache> --seed 0 --save_dir runs/hbn_seed0

Checkpoints: ckpt_final.pth (last epoch), ckpt_best.pth (lowest validation loss) and
ckpt_best_conditioning.pth (highest validation score gap).
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from rhythm_flow.data.hbn_dataset import HBNDataset
from rhythm_flow.models.rhythm_flow import build_model
from rhythm_flow.train.losses import compute_losses_hbn

SPLIT = Path(__file__).resolve().parents[2] / "splits" / "hbn_cohort.json"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--split_file", default=str(SPLIT), help="cohort split or the benchmark split file")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_epochs", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--val_every", type=int, default=5)
    p.add_argument("--patience", type=int, default=10, help="validations without a lower validation loss")
    p.add_argument("--flow_warmup_epochs", type=int, default=3)
    p.add_argument("--d_eeg", type=int, default=256)
    p.add_argument("--osc_dim", type=int, default=4)
    p.add_argument("--branch", type=int, default=4)
    p.add_argument("--anatomy_hidden", type=int, default=64)
    p.add_argument("--anatomy_depth", type=int, default=3)
    p.add_argument("--spatial_rank", type=int, default=16)
    p.add_argument("--direct_scale", type=float, default=0.1)
    p.add_argument("--lambda_static", type=float, default=1.0)
    p.add_argument("--lambda_flow", type=float, default=1.0)
    p.add_argument("--lambda_direct", type=float, default=1.0)
    p.add_argument("--lambda_derivative", type=float, default=0.5)
    p.add_argument("--lambda_anchor", type=float, default=0.1)
    p.add_argument("--lambda_rank", type=float, default=0.05)
    p.add_argument("--lambda_orthogonal", type=float, default=1e-3)
    p.add_argument("--lambda_direct_smoothness", type=float, default=1e-4)
    p.add_argument("--rank_margin", type=float, default=0.03)
    p.add_argument("--rank_temperature", type=float, default=0.1)
    return p.parse_args(argv)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    workers = dict(num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(HBNDataset(args.cache_dir, "training", args.split_file, cross_seed=args.seed),
                              args.batch_size, shuffle=True, drop_last=True, **workers)
    val_loader = DataLoader(HBNDataset(args.cache_dir, "validation", args.split_file, cross_seed=args.seed),
                            args.batch_size, shuffle=False, **workers)

    model = build_model(args, device, cohort="hbn")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=max(args.num_epochs // 4, 1))
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    amp = device.type == "cuda"

    def save(name, epoch, extra=None):
        torch.save({"epoch": epoch, "model": model.state_dict(), "args": vars(args), **(extra or {})}, save_dir / name)

    best_loss, best_gap, stale = float("inf"), -float("inf"), 0
    for epoch in range(1, args.num_epochs + 1):
        model.train()
        sums, count = {}, 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                loss, stats = compute_losses_hbn(model, batch, device, args, epoch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            for k, v in stats.items():
                sums[k] = sums.get(k, 0.0) + v
            count += 1
        scheduler.step()
        record = {"epoch": epoch, "train": {k: v / max(count, 1) for k, v in sums.items()}}

        if epoch % args.val_every == 0 or epoch == args.num_epochs:
            model.eval()
            sums, count = {}, 0
            with torch.no_grad():
                for batch in val_loader:
                    with torch.autocast(device_type=device.type, enabled=amp):
                        _, stats = compute_losses_hbn(model, batch, device, args, epoch)
                    for k, v in stats.items():
                        sums[k] = sums.get(k, 0.0) + v
                    count += 1
            val = record["val"] = {k: v / max(count, 1) for k, v in sums.items()}
            selection = {"val_loss": val["total"], "val_score_gap": val["score_gap"]}
            if val["total"] < best_loss:
                best_loss, stale = val["total"], 0
                save("ckpt_best.pth", epoch, selection)
            else:
                stale += 1
            if val["score_gap"] > best_gap:
                best_gap = val["score_gap"]
                save("ckpt_best_conditioning.pth", epoch, selection)
            with open(save_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if args.patience > 0 and stale >= args.patience:
            break
    save("ckpt_final.pth", epoch)


if __name__ == "__main__":
    main()
