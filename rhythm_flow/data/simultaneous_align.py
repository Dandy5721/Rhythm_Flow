"""R128-aligned EEG windows and registered sMRI latents for the fMRI targets of simultaneous_targets.py.

    python -m rhythm_flow.data.simultaneous_align --dataset ds002336 --raw_root <openneuro> --data_root <data_root>

EEG: the artifact-corrected BrainVision derivative (200 Hz, ECG dropped, 63 channels). The first R128
volume trigger marks BOLD frame 1; the EEG window starts at the trigger of the target's first frame
minus the HRF lag (3 TR) and lasts 16 TR. Windows with missing or irregular triggers are skipped.
Each window is z-scored per channel and clipped to +-8 SD.
sMRI (--with_smri, needs FSL): T1w rigidly registered (FLIRT, 6 dof) to the mean BOLD of a
reference run, then normalised, resized and VAE-encoded like the HBN volumes.
"""

import argparse
import collections
import re
import subprocess
from pathlib import Path

import numpy as np
import torch

from rhythm_flow.data.mri import load_volume, resize

TASKS = {"ds002336": ("eegNF", "eegfmriNF", "fmriNF"), "ds002338": ("MIpre", "MIpost", "1dNF")}
TR = {"ds002336": 2.0, "ds002338": 1.0}
PREFIX = {"ds002336": "", "ds002338": "d_"}  # file name prefix of the EEG derivatives
REFERENCE_TASK = {"ds002336": "eegfmriNF", "ds002338": "MIpre"}  # BOLD run used as registration target
EEG_HZ, N_CHANNELS, T_WIN, STRIDE, FIRST_R128_FRAME, MAX_JITTER = 200, 64, 16, 8, 1, 5


def read_header(vhdr):
    fields = {}
    for line in vhdr.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = line.strip()
        if "=" in line and not line.startswith((";", "[")):
            key, value = line.split("=", 1)
            fields[key.strip()] = value.strip()
    return fields


def r128_positions(vmrk):
    """Zero-based sample positions of the R128 volume markers."""
    positions = []
    for line in vmrk.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("Mk") and "=" in line:
            fields = line.split("=", 1)[1].split(",")
            if len(fields) >= 5 and re.sub(r"\s+", "", fields[1]).upper() == "R128":
                positions.append(int(fields[2]) - 1)
    positions.sort()
    if not positions or len(set(positions)) != len(positions):
        raise ValueError(f"missing or duplicate R128 markers in {vmrk}")
    return positions


def eeg_start(window, positions, n_bold, n_eeg, tr, lag):
    """First EEG sample of a target window, or None if the window cannot be aligned."""
    samples = int(round(T_WIN * tr * EEG_HZ))
    bold_start = window * STRIDE
    bold_end = bold_start + T_WIN - 1
    neural_start = bold_start - lag
    first, last = bold_start - FIRST_R128_FRAME, bold_end - FIRST_R128_FRAME  # trigger indices
    neural_first = neural_start - FIRST_R128_FRAME
    if bold_end >= n_bold or neural_first < 0 or first < 0 or last >= len(positions):
        return None
    if neural_first + T_WIN - 1 >= len(positions):
        return None
    # a missing trigger anywhere before the window would shift the mapping
    if np.any(np.abs(np.diff(positions[:last + 1]) - int(round(tr * EEG_HZ))) > MAX_JITTER):
        return None
    start = positions[neural_first]
    return start if start + samples <= n_eeg else None


def load_eeg(vhdr):
    """Derivative EEG in microvolts with the ECG channel removed, (63, n)."""
    import mne
    raw = mne.io.read_raw_brainvision(str(vhdr), preload=True, verbose=False)
    if abs(raw.info["sfreq"] - EEG_HZ) > 1e-6 or len(raw.ch_names) != N_CHANNELS:
        raise ValueError(f"unexpected sampling rate or channel count in {vhdr}")
    ecg = [i for i, name in enumerate(raw.ch_names) if re.sub(r"[^A-Z0-9]", "", name.upper()).startswith("ECG")]
    if len(ecg) != 1:
        raise ValueError(f"expected one ECG channel in {vhdr}")
    keep = [i for i in range(len(raw.ch_names)) if i not in ecg]
    return raw.get_data(picks=keep).astype(np.float32, copy=False) * 1e6


def zscore(window):
    mean = window.mean(axis=1, keepdims=True)
    std = window.std(axis=1, keepdims=True)
    return np.ascontiguousarray(np.clip((window - mean) / np.where(std > 1e-8, std, 1.0), -8.0, 8.0), dtype=np.float32)


def target_windows(args):
    """(subject, task, run) -> [(window, file name)] of the fMRI targets."""
    pattern = re.compile(rf"^{args.dataset}_(sub-[^_]+)_task-([^_]+)_run-([^_]+)_win(\d+)\.pt$")
    groups = collections.defaultdict(list)
    for path in sorted((args.data_root / args.dataset).glob("*.pt")):
        m = pattern.match(path.name)
        if m and m.group(2) in TASKS[args.dataset] and (not args.subjects or m.group(1) in args.subjects):
            groups[m.groups()[:3]].append((int(m.group(4)), path.name))
    return groups


def align_eeg(args, groups):
    import nibabel as nib
    tr, prefix = TR[args.dataset], PREFIX[args.dataset]
    out_dir = args.data_root / f"{args.dataset}_aligned" / "windows"
    out_dir.mkdir(parents=True, exist_ok=True)
    for (subject, task, run), targets in sorted(groups.items()):
        run_entity = "" if run == "1" else f"_run-{run}"
        vhdr = args.raw_root / args.dataset / "derivatives" / subject / "eeg_pp" / f"{prefix}{subject}_task-{task}{run_entity}_eeg_pp.vhdr"
        bold = args.raw_root / args.dataset / subject / "func" / f"{subject}_task-{task}{run_entity}_bold.nii.gz"
        if not vhdr.is_file() or not bold.is_file():
            print(f"{subject} task-{task} run-{run}: no EEG derivative or BOLD, skipped")
            continue
        header = read_header(vhdr)
        if int(header.get("NumberOfChannels", 0)) != N_CHANNELS or abs(1e6 / float(header["SamplingInterval"]) - EEG_HZ) > 1e-6:
            print(f"{subject} task-{task} run-{run}: unexpected EEG header, skipped")
            continue
        positions = r128_positions(vhdr.parent / header["MarkerFile"])
        n_bold, n_eeg = nib.load(str(bold)).shape[-1], int(header.get("DataPoints", 0)) or float("inf")
        todo = []
        for window, name in sorted(targets):
            start = eeg_start(window, positions, n_bold, n_eeg, tr, args.hrf_lag_tr)
            if start is not None and (args.overwrite or not (out_dir / name).exists()):
                todo.append((window, name, start))
        if not todo:
            continue
        eeg = load_eeg(vhdr)
        samples = int(round(T_WIN * tr * EEG_HZ))
        for window, name, start in todo:
            x = eeg[:, start:start + samples]
            if x.shape[1] != samples or not np.isfinite(x).all():
                continue
            torch.save({"eeg": torch.from_numpy(zscore(x)).to(torch.float16), "eeg_start_sample": start,
                        "bold_start_frame": window * STRIDE, "r128_anchor_sample": positions[0],
                        "hrf_lag_tr": args.hrf_lag_tr}, out_dir / name)
        print(f"{subject} task-{task} run-{run}: {len(todo)} windows")


def register_smri(args, subjects):
    from rhythm_flow.vae import encode_volume, load_vae
    device = torch.device(args.device)
    vae = load_vae(device)
    root = args.data_root / f"{args.dataset}_aligned"
    task = REFERENCE_TASK[args.dataset]
    for subject in subjects:
        out = root / "smri" / f"{subject}.pt"
        if out.exists() and not args.overwrite:
            continue
        t1 = args.raw_root / args.dataset / subject / "anat" / f"{subject}_T1w.nii.gz"
        bold = args.raw_root / args.dataset / subject / "func" / f"{subject}_task-{task}_bold.nii.gz"
        reg = root / "registration" / subject
        reg.mkdir(parents=True, exist_ok=True)
        mean, t1_2mm = reg / f"{subject}_task-{task}_bold_mean.nii.gz", reg / f"{subject}_T1w_2mm.nii.gz"
        registered, matrix = reg / f"{subject}_T1w_in_bold.nii.gz", reg / "t1_to_bold.mat"
        commands = [
            ["fslmaths", bold, "-Tmean", mean],
            # the transform is estimated on a 2 mm copy of the T1w; the output is on the BOLD grid
            ["flirt", "-in", t1, "-ref", t1, "-applyisoxfm", "2", "-out", t1_2mm],
            ["flirt", "-in", t1_2mm, "-ref", mean, "-out", registered, "-omat", matrix, "-dof", "6", "-cost", "normmi",
             "-usesqform", "-nosearch", "-bins", "64", "-interp", "trilinear"],
        ]
        try:
            for command in commands:
                subprocess.run([str(c) for c in command], check=True)
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            print(f"{subject}: registration failed ({exc})")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        latent = encode_volume(vae, resize(load_volume(registered).squeeze(-1)), device)
        torch.save({"smri_enc": latent, "registered_to_bold": True}, out)
        print(f"{subject}: sMRI latent written")


def main():
    p = argparse.ArgumentParser(description="Align EEG to the fMRI targets and register the sMRI")
    p.add_argument("--dataset", choices=sorted(TASKS), required=True)
    p.add_argument("--raw_root", type=Path, required=True, help="directory with the OpenNeuro BIDS trees")
    p.add_argument("--data_root", type=Path, required=True, help="output directory of simultaneous_targets.py")
    p.add_argument("--hrf_lag_tr", type=int, default=3)
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--with_smri", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    groups = target_windows(args)
    align_eeg(args, groups)
    if args.with_smri:
        register_smri(args, sorted({subject for subject, _, _ in groups}))


if __name__ == "__main__":
    main()
