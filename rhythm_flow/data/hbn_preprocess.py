"""Build the HBN latent cache, one <subject_id>.pt per subject.

    python -m rhythm_flow.data.hbn_preprocess --eeg_root <HBN EEG> --bids_root <HBN BIDS> \
        --out_dir <cache> --sources splits/hbn_sources.json

EEG: resting-state EEGLAB file, 200 Hz, 0.3-75 Hz band-pass, 60 Hz notch, channels 0-127
(Cz reference dropped), 30 s (tiled if shorter), global min-max to [-1, 1] times 100.
MRI: canonical orientation, global min-max to [-1, 1], trilinear resize to 80x80x48, VAE-encoded.
fMRI windows: TRs 0-15 (fmri_enc_0) and 16-31 (fmri_enc_16, or the last 16 TRs of a shorter run).
"""

import argparse
import glob
import json
import math
import os
import warnings

import numpy as np
import torch

from rhythm_flow.data.mri import encode_window, load_volume, resize
from rhythm_flow.vae import encode_volume, load_vae

# OpenNeuro HBN EEG releases; Release 7 (ds005511) is not used.
HBN_EEG_RELEASES = ("ds005505", "ds005506", "ds005507", "ds005508", "ds005509", "ds005510",
                    "ds005512", "ds005514", "ds005515", "ds005516")


def discover_subjects(eeg_root, bids_root, releases=HBN_EEG_RELEASES):
    """Subjects with resting EEG, a T1w and a resting BOLD (first match of each)."""
    eeg = {}
    for release in releases:
        for path in glob.glob(os.path.join(eeg_root, release, "sub-*", "eeg", "*RestingState_eeg.set")):
            eeg.setdefault(path.split(os.sep)[-3].replace("sub-", ""), path)
    subjects = []
    for sub_dir in sorted(glob.glob(os.path.join(bids_root, "sub-*"))):
        sid = os.path.basename(sub_dir).replace("sub-", "")
        smri = glob.glob(os.path.join(sub_dir, "ses-*", "anat", "*T1w.nii.gz"))
        fmri = glob.glob(os.path.join(sub_dir, "ses-*", "func", "*rest*bold.nii.gz"))
        if sid in eeg and smri and fmri:
            subjects.append({"subject_id": sid, "eeg": eeg[sid], "smri": smri[0], "fmri": fmri[0]})
    return subjects


def subjects_from_sources(sources, eeg_root, bids_root):
    """Subjects from a pinned list of relative file names (splits/hbn_sources.json)."""
    with open(sources, encoding="utf-8") as f:
        table = json.load(f)["subjects"]
    return [{"subject_id": sid, "eeg": os.path.join(eeg_root, table[sid]["eeg"]),
             "smri": os.path.join(bids_root, table[sid]["smri"]), "fmri": os.path.join(bids_root, table[sid]["fmri"])}
            for sid in sorted(table)]


def preprocess_eeg(path, sfreq=200, n_samples=6000):
    import mne
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_eeglab(path, preload=True, verbose=False)
        raw.resample(sfreq, verbose=False)
        raw.filter(l_freq=0.3, h_freq=75.0, verbose=False)
        raw.notch_filter(60.0, verbose=False)
    data = torch.from_numpy(np.ascontiguousarray(raw.get_data())).float()[:128]
    if data.shape[1] < n_samples:
        data = data.repeat(1, math.ceil(n_samples / data.shape[1]))
    data = data[:, :n_samples]
    lo, hi = data.min(), data.max()
    if hi - lo > 1e-8:
        data = (data - lo) / (hi - lo) * 2 - 1
    return data * 100.0


def process_subject(info, vae, device, out_dir):
    out = os.path.join(out_dir, f"{info['subject_id']}.pt")
    eeg = preprocess_eeg(info["eeg"])
    fmri = load_volume(info["fmri"])
    second = min(16, max(0, fmri.shape[-1] - 16))
    payload = {
        "eeg": eeg.half(),
        "smri_enc": encode_volume(vae, resize(load_volume(info["smri"])), device),
        "fmri_enc_0": encode_window(vae, fmri, 0, device),
        "fmri_enc_16": encode_window(vae, fmri, second, device),
    }
    torch.save(payload, out + ".tmp")
    os.replace(out + ".tmp", out)


def main():
    p = argparse.ArgumentParser(description="Encode HBN subjects into the latent cache")
    p.add_argument("--eeg_root", required=True, help="directory with the OpenNeuro HBN EEG releases")
    p.add_argument("--bids_root", required=True, help="HBN MRI in BIDS layout")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--sources", default=None, help="pinned file list; default: discover files")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_index", type=int, default=0)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    vae = load_vae(device)
    subjects = (subjects_from_sources(args.sources, args.eeg_root, args.bids_root) if args.sources
                else discover_subjects(args.eeg_root, args.bids_root))
    print(f"{len(subjects)} subjects")
    for i, info in enumerate(subjects):
        if i % args.num_shards != args.shard_index:
            continue
        if os.path.exists(os.path.join(args.out_dir, f"{info['subject_id']}.pt")):
            continue
        try:
            process_subject(info, vae, device, args.out_dir)
            print(f"[{i + 1}/{len(subjects)}] {info['subject_id']}")
        except Exception as exc:  # corrupt or incomplete source files
            print(f"[{i + 1}/{len(subjects)}] {info['subject_id']} skipped: {exc}")


if __name__ == "__main__":
    main()
