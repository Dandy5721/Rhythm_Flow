"""Fig. 4 data: decoded target, RhythmFlow and kuramoto single-flow volumes of one development subject.

Seeded once with 2027 (other draws than the evaluation). Writes <out_prefix>.npz and <out_prefix>.json.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rhythm_flow.data.hbn_dataset import HBNDataset  # noqa: E402
from rhythm_flow.metrics.benchmark import evaluate_volume, roi_series  # noqa: E402
from rhythm_flow.models.anatomy import KernelAnatomy  # noqa: E402
from rhythm_flow.models.ops import temporal_center  # noqa: E402
from rhythm_flow.models.rhythm_flow import generate, load_model  # noqa: E402
from rhythm_flow.models.single_flow import load_single_flow, sample  # noqa: E402
from rhythm_flow.vae import decode_latents, load_vae  # noqa: E402

SPLIT = Path(__file__).resolve().parents[2] / "splits" / "hbn_cohort.json"


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sid", required=True)
    p.add_argument("--rf_checkpoint", required=True)
    p.add_argument("--anatomy", required=True, help="HBN anatomy kernel (rhythm_flow.train.fit_anatomy hbn)")
    p.add_argument("--baseline_checkpoint", required=True, help="kuramoto single-flow checkpoint")
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--split_file", default=str(SPLIT))
    p.add_argument("--rf_steps", type=int, default=20)
    p.add_argument("--baseline_steps", type=int, default=50)
    p.add_argument("--out_prefix", required=True)
    a = p.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(2027)
    dataset = HBNDataset(a.cache_dir, "subject_gen", a.split_file)
    item = dataset[next(i for i, (sid, _) in enumerate(dataset.files) if sid == a.sid)]
    eeg, target, smri = (item[k][None].to(device) for k in ("eeg", "fmri_enc", "smri_enc"))
    vae = load_vae(device)

    model, ckpt = load_model(a.rf_checkpoint, device, cohort="hbn")
    noise = torch.randn_like(temporal_center(target))
    anatomy = KernelAnatomy(a.anatomy, device)(smri, [a.sid])
    rf = generate(model, noise, model.encode_eeg(eeg), anatomy, a.rf_steps)
    del model
    baseline, baseline_ckpt = load_single_flow(a.baseline_checkpoint, device)
    kuramoto = sample(baseline, torch.randn_like(target), eeg, smri, n_steps=a.baseline_steps)

    latents = {"gt": target, "rhythm_flow": rf, "kuramoto": kuramoto}
    vols = {k: decode_latents(vae, z)[0].numpy() for k, z in latents.items()}
    metrics = {k: evaluate_volume(vols[k], vols["gt"]) for k in ("rhythm_flow", "kuramoto")}
    for k, m in metrics.items():
        print(k, {name: round(v, 4) for name, v in m.items()})
    Path(a.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f"{a.out_prefix}.npz", **vols, **{f"ts_{k}": roi_series(v) for k, v in vols.items()})
    meta = {"subject": a.sid, "metrics": metrics, "rf_checkpoint": a.rf_checkpoint, "rf_epoch": ckpt.get("epoch"),
            "baseline_checkpoint": a.baseline_checkpoint, "baseline_epoch": baseline_ckpt.get("epoch")}
    Path(f"{a.out_prefix}.json").write_text(json.dumps(meta, indent=2))
    print("saved", a.out_prefix)


if __name__ == "__main__":
    main()
