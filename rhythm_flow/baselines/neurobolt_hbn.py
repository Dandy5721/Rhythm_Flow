"""NeuroBOLT (official recipe, LaBraM-base) on the region-level HBN cache: 32 EGI electrodes, 16-s crops.

Needs https://github.com/soupeeli/NeuroBOLT (commit b51b966, timm 0.4.12, checkpoints/labram-base.pth) via
--neurobolt_root or NEUROBOLT_ROOT. The reported row averages seeds 12345, 0 and 1.
"""

import argparse
import json
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from rhythm_flow.baselines.neurobolt_simultaneous import CROP, PATCH, import_neurobolt, load_labram, train_step
from rhythm_flow.baselines.ridge import normalize_window
from rhythm_flow.checkpoints import FINAL, add_checkpoint_arguments, resolve_checkpoint
from rhythm_flow.data.hbn_roi_cache import ROIWindowDataset, region_statistics
from rhythm_flow.eval.evaluate_roi_predictor import summarize, window_metrics

T, R = 16, 64
# 10-10 site -> nearest electrode of the EGI HydroCel-128 net
CHANNELS = (("FP1", 25), ("FP2", 8), ("AF3", 23), ("AF4", 3), ("F7", 33), ("F3", 24), ("FZ", 5), ("F4", 124),
            ("F8", 122), ("FC5", 34), ("FC1", 13), ("FC2", 112), ("FC6", 116), ("T7", 45), ("C3", 42), ("CZ", 55),
            ("C4", 93), ("T8", 108), ("CP5", 51), ("CP1", 54), ("CP2", 86), ("CP6", 97), ("P7", 58), ("P3", 60),
            ("PZ", 62), ("P4", 85), ("P8", 96), ("PO3", 66), ("PO4", 84), ("O1", 70), ("OZ", 75), ("O2", 83))
EVAL_STARTS = (0, 1400, 2800)


class HBNWindows(Dataset):
    """(32, 16, 200) random crop in training, (3, 32, 16, 200) evaluation crops otherwise; standardised target."""

    def __init__(self, cache_dir, split, eeg_scale, train=False):
        rows = [electrode - 1 for _, electrode in CHANNELS]
        self.items = [(it[0], it[1][rows], it[2]) for it in ROIWindowDataset(cache_dir, split).items]
        self.scale, self.train = np.float32(eeg_scale), train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        sid, eeg, roi = self.items[i]
        e = normalize_window(eeg) * self.scale
        if self.train:
            s = random.randint(0, e.shape[1] - CROP)
            x = e[:, s:s + CROP].reshape(len(CHANNELS), CROP // PATCH, PATCH)
        else:
            x = np.stack([e[:, s:s + CROP] for s in EVAL_STARTS])
            x = x.reshape(len(EVAL_STARTS), len(CHANNELS), CROP // PATCH, PATCH)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(roi), sid


def model_kwargs(args):
    return dict(EEG_channel=len(CHANNELS), num_roi=T * R, drop_rate=args["drop"], drop_path_rate=args["drop_path"],
                attn_drop_rate=0.0, drop_block_rate=None, use_mean_pooling=True, init_scale=0.001,
                use_rel_pos_bias=False, use_abs_pos_emb=True, init_values=0.1, qkv_bias=False)


@torch.no_grad()
def predict(model, loader, input_chans, device):
    """Standardised predictions (n, 16, 64) averaged over the crops, targets and subject ids."""
    model.eval()
    preds, targets, sids = [], [], []
    for x, y, sid in loader:
        B, K = x.shape[:2]
        out = model(x.reshape(B * K, *x.shape[2:]).to(device), input_chans=input_chans).float()
        preds.append(out.reshape(B, K, T, R).mean(1).cpu().numpy())
        targets.append(y.numpy())
        sids += list(sid)
    return np.concatenate(preds), np.concatenate(targets), sids


def train(args):
    nb = import_neurobolt(args.neurobolt_root)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    input_chans = nb.utils.get_input_chans([site for site, _ in CHANNELS])
    train_loader = DataLoader(HBNWindows(args.cache_dir, "train", args.eeg_scale, train=True),
                              batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers)
    val_loader = DataLoader(HBNWindows(args.cache_dir, "val", args.eeg_scale), batch_size=8, num_workers=2)

    model = nb.create_model("neurobolt_default", **model_kwargs(vars(args)))
    load_labram(model, args.labram or os.path.join(nb.root, "checkpoints", "labram-base.pth"), nb)
    model.to(device)
    n = model.get_num_layers()
    decay = nb.optim.LayerDecayValueAssigner([args.layer_decay ** (n + 1 - i) for i in range(n + 2)])
    opt = SimpleNamespace(opt="adamw", lr=args.lr, weight_decay=args.weight_decay, opt_eps=1e-8, opt_betas=None,
                          momentum=0.9)
    optimizer = nb.optim.create_optimizer(opt, model, get_num_layer=decay.get_layer_id, get_layer_scale=decay.get_scale)
    schedule = nb.utils.cosine_scheduler(args.lr, args.min_lr, args.epochs, len(train_loader),
                                         warmup_epochs=min(args.warmup_epochs, args.epochs), warmup_steps=-1,
                                         start_warmup_value=args.warmup_lr)
    step, history = 0, []
    for epoch in range(args.epochs):
        model.train()
        t0, total = time.time(), 0.0
        for x, y, _ in train_loader:
            for group in optimizer.param_groups:
                group["lr"] = schedule[step] * group.get("lr_scale", 1.0)
            total += train_step(model, optimizer, x.to(device), y.reshape(len(y), -1).to(device), input_chans, 1)
            step += 1
        pred, target, _ = predict(model, val_loader, input_chans, device)
        history.append({"epoch": epoch + 1, "train_mse": total / len(train_loader),
                        "val_mse": float(np.mean((pred - target) ** 2))})
        print(f"epoch {epoch + 1}: train MSE {history[-1]['train_mse']:.4f}, val MSE {history[-1]['val_mse']:.4f} "
              f"({time.time() - t0:.0f} s)", flush=True)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": args.epochs, "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "args": vars(args), "history": history}, out / FINAL)
    print(f"wrote {out / FINAL}")


def evaluate(args):
    nb = import_neurobolt(args.neurobolt_root)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = resolve_checkpoint(args)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = nb.create_model("neurobolt_default", **model_kwargs(ck["args"]))
    model.load_state_dict(ck["model"], strict=True)
    model.to(device)
    input_chans = nb.utils.get_input_chans([site for site, _ in CHANNELS])
    mean, std = region_statistics(args.cache_dir)
    per_subject = {}
    for condition in args.conditions:
        loader = DataLoader(HBNWindows(args.cache_dir, condition, ck["args"]["eeg_scale"]),
                            batch_size=args.batch_size, num_workers=args.num_workers)
        pred, target, sids = predict(model, loader, input_chans, device)
        pred, target = pred * std + mean, target * std + mean
        per_subject[condition] = [{"subject_id": sid, **window_metrics(p, g)} for sid, p, g in zip(sids, pred, target)]
    out = {"model": "neurobolt", "checkpoint": checkpoint, "checkpoint_epoch": ck.get("epoch"),
           "seed": ck["args"]["seed"], "per_subject": per_subject, **summarize(per_subject)}
    for condition in args.conditions:
        print(condition, {k: round(v["mean"], 4) for k, v in out[condition].items()}, flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    commands = {"train": train, "evaluate": evaluate}
    for name in commands:
        s = sub.add_parser(name)
        s.add_argument("--cache_dir", required=True, help="region-level HBN cache")
        s.add_argument("--neurobolt_root", default=None, help="clone of the official code (default: NEUROBOLT_ROOT)")
        s.add_argument("--device", default=None)
        if name == "train":
            s.add_argument("--labram", default=None, help="LaBraM-base weights (default: checkpoints/labram-base.pth "
                                                          "of the NeuroBOLT clone)")
            s.add_argument("--seed", type=int, default=12345)
            s.add_argument("--epochs", type=int, default=20)
            s.add_argument("--batch_size", type=int, default=16)
            s.add_argument("--lr", type=float, default=3e-4)
            s.add_argument("--min_lr", type=float, default=1e-6)
            s.add_argument("--warmup_lr", type=float, default=1e-6)
            s.add_argument("--warmup_epochs", type=int, default=5)
            s.add_argument("--weight_decay", type=float, default=0.05)
            s.add_argument("--layer_decay", type=float, default=0.65)
            s.add_argument("--drop_path", type=float, default=0.1)
            s.add_argument("--drop", type=float, default=0.1)
            s.add_argument("--eeg_scale", type=float, default=1.0)
            s.add_argument("--num_workers", type=int, default=4)
            s.add_argument("--output_dir", required=True)
        else:
            add_checkpoint_arguments(s)
            s.add_argument("--conditions", nargs="+", default=["temporal_gen", "subject_gen", "joint_gen"],
                           choices=("temporal_gen", "subject_gen", "joint_gen"))
            s.add_argument("--batch_size", type=int, default=8)
            s.add_argument("--num_workers", type=int, default=2)
            s.add_argument("--output", required=True)
    args = p.parse_args()
    commands[args.command](args)


if __name__ == "__main__":
    main()
