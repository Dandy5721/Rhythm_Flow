"""Benchmark evaluation on HBN.

    python -m rhythm_flow.eval.evaluate_hbn --run_dir runs/hbn_seed0 --cache_dir <hbn cache> \
        --checkpoint_rule last --output results/hbn_seed0.json

temporal_gen: training subjects, later window; subject_gen: development subjects, first window;
joint_gen: development subjects, later window. The RNG is seeded per condition. Keep --batch_size 2
to reproduce the reported numbers, since the random phases are drawn per batch.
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
from rhythm_flow.metrics.benchmark import aggregate, evaluate_volume  # noqa: E402
from rhythm_flow.models.ops import temporal_center  # noqa: E402
from rhythm_flow.models.rhythm_flow import generate, load_model  # noqa: E402
from rhythm_flow.vae import decode_latents, load_vae  # noqa: E402

SPLIT = Path(__file__).resolve().parents[2] / "splits" / "hbn_cohort.json"
SEED_OFFSET = {"temporal_gen": 0, "subject_gen": 1_000_003, "joint_gen": 2_000_003}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_checkpoint_arguments(p, default_rule="last")
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--split_file", default=str(SPLIT))
    p.add_argument("--conditions", nargs="+", default=list(SEED_OFFSET), choices=list(SEED_OFFSET))
    p.add_argument("--n_steps", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--max_subjects", type=int, default=0, help="0 = all")
    p.add_argument("--output", required=True)
    args = p.parse_args()

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda")
    checkpoint = resolve_checkpoint(args)
    model, ckpt = load_model(checkpoint, device, cohort="hbn")
    vae = load_vae(device)

    out = {"checkpoint": checkpoint, "checkpoint_epoch": ckpt.get("epoch"), "per_subject": {}}
    for condition in args.conditions:
        seed = args.seed + SEED_OFFSET[condition]
        random.seed(seed)
        np.random.seed(seed % (2 ** 32 - 1))
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        dataset = HBNDataset(args.cache_dir, condition, args.split_file)
        if args.max_subjects > 0:
            dataset = Subset(dataset, range(min(args.max_subjects, len(dataset))))
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                            pin_memory=True)
        rows = []
        with torch.no_grad():
            for batch in loader:
                target = batch["fmri_enc"].to(device)
                noise = torch.randn_like(temporal_center(target))  # not rescaled; P0 is applied by the sampler
                anatomy = model.predict_anatomy(batch["smri_enc"].to(device))
                features = model.encode_eeg(batch["eeg"].to(device))
                prediction = generate(model, noise, features, anatomy, args.n_steps)
                pred_vox, gt_vox = decode_latents(vae, prediction), decode_latents(vae, target)
                for b, sid in enumerate(batch["subject_id"]):
                    rows.append({"subject_id": sid, **evaluate_volume(pred_vox[b].numpy(), gt_vox[b].numpy())})
        out[condition] = aggregate([{k: v for k, v in r.items() if k != "subject_id"} for r in rows])
        out["per_subject"][condition] = rows
        print(condition, {k: round(v["mean"], 4) for k, v in out[condition].items()}, flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
