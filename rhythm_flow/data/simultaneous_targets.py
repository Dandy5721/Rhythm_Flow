"""fMRI latent targets of ds002336 / ds002338: 16-TR windows with a stride of 8 TR.

    python -m rhythm_flow.data.simultaneous_targets --raw_root <openneuro> --out_dir <data_root>

Every raw BOLD run with a raw EEG recording is min-max normalised over the whole run, cut into
windows, resized to 80x80x48 and VAE-encoded frame by frame. A window is kept while the raw EEG
(counted at 6000 samples per window) still covers its start. Output:
<out_dir>/<dataset>/<dataset>_<sub>_task-<task>_run-<run>_win<NNN>.pt with key fmri_enc.
"""

import argparse
import glob
import os
import warnings

import torch

from rhythm_flow.data.mri import T_WIN, encode_window, load_volume
from rhythm_flow.vae import load_vae

TR = {"ds002336": 2.0, "ds002338": 1.0}
STRIDE = 8
EEG_SAMPLES_PER_WINDOW = 6000


def discover_runs(raw_root, dataset):
    runs = []
    for bold in sorted(glob.glob(os.path.join(raw_root, dataset, "sub-*", "func", "*_bold.nii.gz"))):
        tags = dict(p.split("-", 1) for p in os.path.basename(bold)[:-len(".nii.gz")].split("_") if "-" in p)
        run = tags.get("run", "1")
        stem = f"sub-{tags['sub']}_task-{tags['task']}" + (f"_run-{run}" if run != "1" else "") + "_eeg"
        eeg_dir = os.path.join(os.path.dirname(os.path.dirname(bold)), "eeg")
        eeg = next((os.path.join(eeg_dir, stem + ext) for ext in (".set", ".vhdr")
                    if os.path.exists(os.path.join(eeg_dir, stem + ext))), None)
        if eeg is not None:
            runs.append({"bold": bold, "eeg": eeg, "subject": f"sub-{tags['sub']}", "task": tags["task"], "run": run})
    return runs


def eeg_length(path, tr):
    """Length of the raw EEG after resampling to EEG_SAMPLES_PER_WINDOW samples per window."""
    import mne
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        read = mne.io.read_raw_eeglab if path.endswith(".set") else mne.io.read_raw_brainvision
        raw = read(path, preload=False, verbose=False)
    target_sfreq = EEG_SAMPLES_PER_WINDOW / (T_WIN * tr)
    return int(round(raw.n_times * target_sfreq / raw.info["sfreq"]))


def process_run(run, dataset, vae, device, out_dir):
    tr = TR[dataset]
    fmri = load_volume(run["bold"])
    n_eeg = eeg_length(run["eeg"], tr)
    n = 0
    for index, start in enumerate(range(0, fmri.shape[-1] - T_WIN + 1, STRIDE)):
        if round(index * STRIDE * EEG_SAMPLES_PER_WINDOW / T_WIN) >= n_eeg:
            break
        path = os.path.join(out_dir, f"{dataset}_{run['subject']}_task-{run['task']}_run-{run['run']}_win{index:03d}.pt")
        if not os.path.exists(path):
            torch.save({"fmri_enc": encode_window(vae, fmri, start, device)}, path)
        n += 1
    return n


def main():
    p = argparse.ArgumentParser(description="Encode the fMRI targets of the simultaneous cohorts")
    p.add_argument("--raw_root", required=True, help="directory with the ds002336/ and ds002338/ BIDS trees")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--datasets", nargs="+", default=list(TR), choices=list(TR))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    vae = load_vae(device)
    for dataset in args.datasets:
        out_dir = os.path.join(args.out_dir, dataset)
        os.makedirs(out_dir, exist_ok=True)
        runs = discover_runs(args.raw_root, dataset)
        for i, run in enumerate(runs, 1):
            n = process_run(run, dataset, vae, device, out_dir)
            print(f"{dataset} [{i}/{len(runs)}] {run['subject']} task-{run['task']} run-{run['run']}: {n} windows")


if __name__ == "__main__":
    main()
