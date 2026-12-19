"""HBN references without EEG or sMRI: the mean training latent (template), and for the second window the
subject's own first window (own_window) or its temporal mean (own_static).
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402

from rhythm_flow.data.hbn_dataset import HBNDataset  # noqa: E402
from rhythm_flow.eval.evaluate_hbn import METRICS, extra_metrics, summarize_extra  # noqa: E402
from rhythm_flow.metrics.benchmark import aggregate, evaluate_volume  # noqa: E402
from rhythm_flow.vae import decode_latents, load_vae  # noqa: E402

FIRST_WINDOW = {"temporal_gen": "training", "joint_gen": "subject_gen", "validation_temporal": "validation"}
OUTPUT = {"template": "mean_template.json", "own_window": "own_window.json", "own_static": "own_static.json"}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--split_file", default=None, help="default: splits/hbn_cohort.json")
    p.add_argument("--predictors", nargs="+", choices=list(OUTPUT), default=list(OUTPUT))
    p.add_argument("--conditions", nargs="+", default=["subject_gen", "joint_gen", "temporal_gen"],
                   choices=["subject_gen", "joint_gen", "temporal_gen", "validation", "validation_temporal"])
    p.add_argument("--max_subjects", type=int, default=0, help="first N subjects per condition (0 = all)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device)
    vae = load_vae(device)
    results = {name: {"model": name, "per_subject": {}, "extra": {}} for name in args.predictors}
    template = None
    if "template" in args.predictors:
        train = HBNDataset(args.cache_dir, "training", args.split_file)
        latent = torch.stack([train[i]["fmri_enc"] for i in range(len(train))]).mean(0, keepdim=True)
        template = decode_latents(vae, latent.to(device))[0].numpy()

    for condition in args.conditions:
        dataset = HBNDataset(args.cache_dir, condition, args.split_file)
        first = (HBNDataset(args.cache_dir, FIRST_WINDOW[condition], args.split_file) if condition in FIRST_WINDOW
                 else None)
        n = min(args.max_subjects, len(dataset)) if args.max_subjects > 0 else len(dataset)
        names = [k for k in args.predictors if k == "template" or first is not None]
        rows = {k: [] for k in names}
        for i in range(n):
            item = dataset[i]
            gt = decode_latents(vae, item["fmri_enc"][None].to(device))[0].numpy()
            predictions = {"template": template}
            if any(k != "template" for k in names):
                if first.files[i][0] != item["subject_id"]:
                    raise RuntimeError("first-window dataset out of order")
                own = decode_latents(vae, first[i]["fmri_enc"][None].to(device))[0].numpy()
                predictions["own_window"] = own
                predictions["own_static"] = own.mean(-1, keepdims=True).repeat(gt.shape[-1], -1)
            for k in names:
                pv = predictions[k]
                rows[k].append({"subject_id": item["subject_id"], **evaluate_volume(pv, gt), **extra_metrics(pv, gt)})
        for k, r in rows.items():
            results[k][condition] = aggregate([{m: x[m] for m in METRICS} for x in r])
            results[k]["per_subject"][condition] = r
            results[k]["extra"][condition] = summarize_extra(r)
            print(k, condition, {m: round(v["mean"], 4) for m, v in results[k][condition].items()}, flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, result in results.items():
        (out_dir / OUTPUT[k]).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
