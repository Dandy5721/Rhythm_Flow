"""NeuroBOLT on the simultaneous cohorts, with the folds, EEG windows and regional targets of RhythmFlow.

Model and fine-tuning recipe follow the official implementation. NeuroBOLT reads 16 s: ds002338 windows are used
whole; on ds002336 (32 s) training draws a random 16-s crop and the prediction averages the crops at 0, 8 and 16 s.
--target_norm standardises the targets per region or per scan (as in the official preprocessing).

Needs https://github.com/soupeeli/NeuroBOLT (commit b51b966, timm 0.4.12) with LaBraM's labram-base.pth in its
checkpoints/ folder; pass --neurobolt_root or set NEUROBOLT_ROOT.

    python -m rhythm_flow.baselines.neurobolt_simultaneous targets --data_root <data_root> \
        --split splits/ds002336_cv_fold0.json --target_series_dir <targets>
    python -m rhythm_flow.baselines.neurobolt_simultaneous train --data_root <data_root> \
        --split splits/ds002336_cv_fold0.json --target_series_dir <targets> --target_norm region \
        --output_dir <runs>/neurobolt_ds002336_cv0_region
    python -m rhythm_flow.baselines.neurobolt_simultaneous evaluate --data_root <data_root> \
        --split splits/ds002336_cv_fold0.json --eval_split test --target_series_dir <targets> \
        --checkpoint <runs>/neurobolt_ds002336_cv0_region/ckpt_final.pth \
        --output <out>/neurobolt_ds002336_cv0_region.json
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from rhythm_flow.baselines.ridge import (TRAIN_CROSS_SEED, Targets, eeg_swap_rows, load_eegs, normalize_window,
                                         region_stats)
from rhythm_flow.checkpoints import FINAL
from rhythm_flow.data.simultaneous_dataset import SimultaneousDataset
from rhythm_flow.data.simultaneous_targets import STRIDE
from rhythm_flow.metrics.temporal import swap_statistics, write_json

T, R = 16, 64
PATCH = 200                   # one LaBraM patch: 1 s at 200 Hz
CROP = 16 * PATCH             # NeuroBOLT input length
# channel order of the aligned EEG windows (BrainVision derivatives without the ECG channel)
CHANNELS = ("Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8", "Fz",
            "Cz", "Pz", "Oz", "FC1", "FC2", "CP1", "CP2", "FC5", "FC6", "CP5", "CP6", "TP9", "TP10", "POz", "F1",
            "F2", "C1", "C2", "P1", "P2", "AF3", "AF4", "FC3", "FC4", "CP3", "CP4", "PO3", "PO4", "F5", "F6", "C5",
            "C6", "P5", "P6", "AF7", "AF8", "FT7", "FT8", "TP7", "TP8", "PO7", "PO8", "FT9", "FT10", "Fpz", "CPz")


def import_neurobolt(root):
    """The official code: model factory, utils and optimizer factory."""
    root = root or os.environ.get("NEUROBOLT_ROOT")
    if not root or not os.path.isfile(os.path.join(root, "models", "model.py")):
        raise SystemExit("pass --neurobolt_root or set NEUROBOLT_ROOT to a clone of the official NeuroBOLT code")
    sys.path.insert(0, os.path.abspath(root))
    from timm.models import create_model
    import models.model  # noqa: F401
    import optim_factory
    import utils
    return SimpleNamespace(root=os.path.abspath(root), create_model=create_model, utils=utils, optim=optim_factory)


def crop_starts(n_samples):
    """Crop starts of the prediction: the whole window, or 0, 8 and 16 s of a 32-s window."""
    return [0] if n_samples == CROP else [int(round(k * (n_samples - CROP) / 2)) for k in range(3)]


# targets
def targets(args):
    """Decode the target series of every window of the split's subjects into the cache."""
    with open(args.split, encoding="utf-8") as f:
        manifest = json.load(f)
    get = Targets(args.target_series_dir, args.device)
    for split, key in SimultaneousDataset.SPLITS.items():
        if manifest.get(key):
            windows = list(SimultaneousDataset(args.data_root, args.split, split).all_windows.values())
            get(windows)
            print(f"{split}: {len(windows)} windows")


def standardize(target_norm, train, get):
    """Standardised training targets (n, 1024) and the per-region mu, sd that undo it (P = z * sd + mu)."""
    Y = get(train.records).astype(np.float64)
    if target_norm == "region":
        mu, sd = region_stats(Y)
        return ((Y - mu) / sd).reshape(len(Y), -1).astype(np.float32), mu, sd
    keys = [(w.subject, w.task, w.run) for w in train.records]
    runs = {run: [] for run in set(keys)}
    for w in train.all_windows.values():
        if (w.subject, w.task, w.run) in runs:
            runs[w.subject, w.task, w.run].append(w)
    stats = {}
    for run, windows in sorted(runs.items()):
        frames = {}
        for w, y in zip(windows, get(windows)):
            for t in range(T):
                frames.setdefault(STRIDE * w.window + t, []).append(np.asarray(y[t], np.float64))
        series = np.stack([np.mean(frames[f], 0) for f in sorted(frames)])
        m = series.mean(0)
        stats[run] = m, np.quantile(np.abs(series - m), q=0.95, method="linear", axis=0) + 1e-8
    Z = np.stack([(y - stats[k][0]) / stats[k][1] for k, y in zip(keys, Y)])
    mu, sd = np.mean([v[0] for v in stats.values()], 0), np.mean([v[1] for v in stats.values()], 0)
    return Z.reshape(len(Z), -1).astype(np.float32), mu, sd


# training
class TrainWindows(Dataset):
    """EEG window -> a random 16-s crop (63, 16, 200) and the flattened standardised target."""

    def __init__(self, eegs, z):
        self.eegs, self.z = eegs, z

    def __len__(self):
        return len(self.eegs)

    def __getitem__(self, i):
        e = normalize_window(self.eegs[i])
        s = random.randint(0, e.shape[1] - CROP)
        x = np.ascontiguousarray(e[:, s:s + CROP].reshape(e.shape[0], CROP // PATCH, PATCH))
        return torch.from_numpy(x), torch.from_numpy(self.z[i])


def load_labram(model, path, nb):
    """LaBraM-base weights of the student encoder, without its head and relative position index."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    state = {k[8:]: v for k, v in state.get("model", state).items() if k.startswith("student.")}
    for k in ("head.weight", "head.bias"):
        if k in state and state[k].shape != model.state_dict()[k].shape:
            del state[k]
    nb.utils.load_state_dict(model, {k: v for k, v in state.items() if "relative_position_index" not in k}, prefix="")


def build(args, nb, device):
    """NeuroBOLT initialised from LaBraM-base, and its AdamW with layer-wise learning rate decay."""
    kwargs = dict(EEG_channel=len(CHANNELS), num_roi=T * R, drop_rate=args.drop, drop_path_rate=args.drop_path,
                  attn_drop_rate=0.0, drop_block_rate=None, use_mean_pooling=True, init_scale=0.001,
                  use_rel_pos_bias=False, use_abs_pos_emb=True, init_values=0.1, qkv_bias=False)
    model = nb.create_model("neurobolt_default", **kwargs)
    load_labram(model, args.labram or os.path.join(nb.root, "checkpoints", "labram-base.pth"), nb)
    model.to(device)
    n = model.get_num_layers()
    decay = nb.optim.LayerDecayValueAssigner([args.layer_decay ** (n + 1 - i) for i in range(n + 2)])
    opt = SimpleNamespace(opt="adamw", lr=args.lr, weight_decay=args.weight_decay, opt_eps=1e-8, opt_betas=None,
                          momentum=0.9)
    optimizer = nb.optim.create_optimizer(opt, model, get_num_layer=decay.get_layer_id, get_layer_scale=decay.get_scale)
    return model, kwargs, optimizer


def train_step(model, optimizer, x, y, input_chans, grad_accum):
    """One optimizer step on a batch split into grad_accum micro-batches (the gradient of the batch MSE)."""
    optimizer.zero_grad()
    total = 0.0
    for xc, yc in zip(x.chunk(grad_accum), y.chunk(grad_accum)):
        loss = torch.nn.functional.mse_loss(model(xc, input_chans=input_chans).float(), yc) * (xc.shape[0] / x.shape[0])
        loss.backward()
        total += loss.item()
    optimizer.step()
    return total


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    nb = import_neurobolt(args.neurobolt_root)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_set = SimultaneousDataset(args.data_root, args.split, "train", cross_seed=TRAIN_CROSS_SEED)
    z, mu, sd = standardize(args.target_norm, train_set, Targets(args.target_series_dir, args.device))
    eegs = [x.astype(np.float16) for x in load_eegs(train_set, train_set.records, args.workers)]
    g = torch.Generator()
    g.manual_seed(args.seed)
    loader = DataLoader(TrainWindows(eegs, list(z)), batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.num_workers, generator=g, persistent_workers=args.num_workers > 0)
    model, kwargs, optimizer = build(args, nb, device)
    input_chans = nb.utils.get_input_chans([c.upper() for c in CHANNELS])
    schedule = nb.utils.cosine_scheduler(args.lr, args.min_lr, args.epochs, len(loader),
                                         warmup_epochs=min(args.warmup_epochs, args.epochs), warmup_steps=-1,
                                         start_warmup_value=args.warmup_lr)
    step, history = 0, []
    for epoch in range(args.epochs):
        model.train()
        t0, total = time.time(), 0.0
        for x, y in loader:
            for group in optimizer.param_groups:
                group["lr"] = schedule[step] * group.get("lr_scale", 1.0)
            total += train_step(model, optimizer, x.to(device), y.to(device), input_chans, args.grad_accum)
            step += 1
        history.append({"epoch": epoch + 1, "train_mse": total / len(loader)})
        print(f"epoch {epoch + 1}: train MSE {total / len(loader):.4f} ({time.time() - t0:.0f} s)", flush=True)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "model_kwargs": kwargs,
                "args": vars(args), "dataset": train_set.dataset, "split": Path(args.split).name,
                "train_subjects": sorted({w.subject for w in train_set.records}),
                "n_train_windows": len(train_set.records), "target_norm": args.target_norm,
                "target_stats": {"mu": mu.tolist(), "sd": sd.tolist()},
                "channels": {"names": list(CHANNELS), "kept_indices": list(range(len(CHANNELS)))},
                "input_chans": input_chans,
                "eeg": {"window_samples": train_set.window_samples,
                        "eval_crop_starts": crop_starts(train_set.window_samples)},
                "history": history}, out / FINAL)
    print(f"wrote {out / FINAL}")


# evaluation
@torch.no_grad()
def predict(model, eegs, channels, starts, input_chans, device, batch_size):
    """(n, 16, 64) standardised predictions, each the mean over the crops of its window."""
    out = np.empty((len(eegs), T, R), np.float32)
    for i in range(0, len(eegs), batch_size):
        x = []
        for e in eegs[i:i + batch_size]:
            z = normalize_window(e[channels])
            x.append(np.stack([z[:, s:s + CROP] for s in starts]))
        x = torch.from_numpy(np.stack(x))
        B, K, C, L = x.shape
        y = model(x.reshape(B * K, C, L // PATCH, PATCH).to(device), input_chans=input_chans).float()
        out[i:i + B] = y.reshape(B, K, T, R).mean(1).cpu().numpy()
    return out


def evaluate(args):
    nb = import_neurobolt(args.neurobolt_root)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = nb.create_model("neurobolt_default", **ck["model_kwargs"])
    model.load_state_dict(ck["model"], strict=True)
    model.to(device).eval()
    mu, sd = (np.asarray(ck["target_stats"][k], np.float64) for k in ("mu", "sd"))
    data = SimultaneousDataset(args.data_root, args.split, args.eval_split, cross_seed=args.cross_seed)
    if {w.subject for w in data.records} & set(ck["train_subjects"]):
        raise SystemExit("evaluation subjects overlap the training subjects of the checkpoint")

    def predict_windows(windows):
        eegs = load_eegs(data, windows, args.workers)
        z = predict(model, eegs, ck["channels"]["kept_indices"], ck["eeg"]["eval_crop_starts"], ck["input_chans"],
                    device, args.batch_size)
        return list(z.astype(np.float64) * sd + mu)

    rows = eeg_swap_rows(data, Targets(args.target_series_dir, args.device), predict_windows)
    per_subject, summary = swap_statistics(rows, args.n_permutations, args.perm_seed)
    write_json(args.output, {
        "model": "neurobolt", "target_norm": ck["target_norm"], "dataset": data.dataset, "split": Path(args.split).name,
        "eval_split": args.eval_split, "checkpoint": str(args.checkpoint), "train_subjects": ck["train_subjects"],
        "summary": summary, "per_subject": per_subject, "per_window": rows})
    print(json.dumps({k: summary[k] for k in ("mean_r_correct", "mean_r_within", "mean_advantage", "n_positive",
                                              "n_subjects", "wilcoxon_p")}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    commands = {"targets": targets, "train": train, "evaluate": evaluate}
    for name in commands:
        s = sub.add_parser(name)
        s.add_argument("--data_root", required=True)
        s.add_argument("--split", required=True, help="split file")
        s.add_argument("--target_series_dir", default=None, help="cache of decoded target series")
        s.add_argument("--device", default=None)
        if name == "targets":
            continue
        s.add_argument("--neurobolt_root", default=None, help="clone of the official code (default: NEUROBOLT_ROOT)")
        s.add_argument("--workers", type=int, default=8, help="threads reading the EEG windows")
        if name == "train":
            s.add_argument("--target_norm", choices=("region", "scan"), default="region")
            s.add_argument("--labram", default=None, help="LaBraM-base weights (default: checkpoints/labram-base.pth "
                                                          "of the NeuroBOLT clone)")
            s.add_argument("--seed", type=int, default=12345)
            s.add_argument("--epochs", type=int, default=20)
            s.add_argument("--batch_size", type=int, default=16)
            s.add_argument("--grad_accum", type=int, default=4, help="micro-batches per batch (memory only)")
            s.add_argument("--lr", type=float, default=3e-4)
            s.add_argument("--min_lr", type=float, default=1e-6)
            s.add_argument("--warmup_lr", type=float, default=1e-6)
            s.add_argument("--warmup_epochs", type=int, default=5)
            s.add_argument("--weight_decay", type=float, default=0.05)
            s.add_argument("--layer_decay", type=float, default=0.65)
            s.add_argument("--drop_path", type=float, default=0.1)
            s.add_argument("--drop", type=float, default=0.1)
            s.add_argument("--num_workers", type=int, default=4)
            s.add_argument("--output_dir", required=True)
        else:
            s.add_argument("--checkpoint", required=True)
            s.add_argument("--eval_split", choices=("validation", "test"), default="test")
            s.add_argument("--batch_size", type=int, default=16, help="EEG windows per forward pass")
            s.add_argument("--cross_seed", type=int, default=2027)
            s.add_argument("--n_permutations", type=int, default=5000)
            s.add_argument("--perm_seed", type=int, default=17)
            s.add_argument("--output", required=True)
    args = p.parse_args()
    commands[args.command](args)


if __name__ == "__main__":
    main()
