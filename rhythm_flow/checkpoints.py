"""Checkpoint written by training. All results of the paper use the last epoch (ckpt_final.pth)."""

from pathlib import Path

import torch

FINAL = "ckpt_final.pth"


def add_checkpoint_arguments(parser):
    parser.add_argument("--checkpoint", default=None, help="checkpoint file (overrides --run_dir)")
    parser.add_argument("--run_dir", default=None, help=f"training output directory (reads {FINAL})")


def resolve_checkpoint(args):
    if args.checkpoint:
        return args.checkpoint
    if not args.run_dir:
        raise SystemExit("give --checkpoint or --run_dir")
    path = Path(args.run_dir) / FINAL
    if not path.is_file():
        raise SystemExit(f"{path} not found")
    return str(path)


def save_checkpoint(path, model, args, epoch, **extra):
    """Weights, the model configuration and the training arguments."""
    torch.save({"epoch": epoch, "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": model.config, "args": vars(args), **extra}, path)
