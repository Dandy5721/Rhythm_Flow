"""Checkpoint files written by training and the rule that selects one of them.

conditioning_gap  ckpt_best_conditioning.pth  highest validation score gap
val_loss          ckpt_best.pth               lowest validation loss
last              ckpt_final.pth              last epoch
"""

from pathlib import Path

RULES = {"conditioning_gap": "ckpt_best_conditioning.pth", "val_loss": "ckpt_best.pth", "last": "ckpt_final.pth"}


def add_checkpoint_arguments(parser, default_rule):
    parser.add_argument("--checkpoint", default=None, help="checkpoint file (overrides --run_dir)")
    parser.add_argument("--run_dir", default=None, help="training output directory")
    parser.add_argument("--checkpoint_rule", default=default_rule, choices=sorted(RULES))


def resolve_checkpoint(args):
    if args.checkpoint:
        return args.checkpoint
    if not args.run_dir:
        raise SystemExit("give --checkpoint or --run_dir")
    path = Path(args.run_dir) / RULES[args.checkpoint_rule]
    if not path.is_file():
        raise SystemExit(f"{path} not found")
    return str(path)
