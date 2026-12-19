"""Confound regressors of the aligned target windows of ds002336 / ds002338.

Every window gets a (16, 16) array, one row per target BOLD frame, with the columns of COLUMNS:
  0-5    rigid-body motion from MCFLIRT (FSL), translations in mm, rotations in rad
  6      framewise displacement (Power et al., 2012)
  7-8    heart rate from the ECG channel convolved with the cardiac response function (Chang et al., 2009), sampled at
         the volume trigger of the frame, and its temporal derivative
  9-10   global signal over the brain mask and its temporal derivative
  11-15  five tCompCor components (Behzadi et al., 2007)
The borrowed file holds the same regressors taken from a window of another subject of the cohort, a control with the
same number and kind of regressors that carries no information about the window.
"""

import argparse
import collections
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.stats import skew

from rhythm_flow.data.mri import T_WIN
from rhythm_flow.data.simultaneous_align import FIRST_R128_FRAME, PREFIX, TASKS, r128_positions, read_header
from rhythm_flow.data.simultaneous_targets import STRIDE

COLUMNS = ("tx", "ty", "tz", "rx", "ry", "rz", "fd", "cardiac", "cardiac_derivative", "global", "global_derivative",
           "tcompcor1", "tcompcor2", "tcompcor3", "tcompcor4", "tcompcor5")
CONFOUND_SETS = {"fd": [6], "motion6": [0, 1, 2, 3, 4, 5], "cardiac": [7, 8], "global": [9, 10],
                 "tcompcor": [11, 12, 13, 14, 15]}
# column groups of the borrowed file and the salt of their donor choice
BORROWED = (("motion-shuffle|", slice(0, 7)), ("cardiac-shuffle|", slice(7, 9)), ("physio-shuffle|", slice(9, 16)))
HR_HZ = 10.0  # heart-rate grid


def aligned_dirname(dataset, hrf_lag_tr):
    return f"{dataset}_aligned" if hrf_lag_tr == 3 else f"{dataset}_aligned_hrf_lag{hrf_lag_tr}"


def list_windows(window_dir, dataset):
    """(subject, task, run) -> [(window, file name)]."""
    pattern = re.compile(rf"^{dataset}_(sub-[^_]+)_task-([^_]+)_run-([^_]+)_win(\d+)\.pt$")
    groups = collections.defaultdict(list)
    for path in sorted(window_dir.glob("*.pt")):
        m = pattern.match(path.name)
        if m:
            groups[m.groups()[:3]].append((int(m.group(4)), path.name))
    return groups


def motion_parameters(bold, motion_dir):
    """MCFLIRT parameters of a BOLD run (rx ry rz in rad, tx ty tz in mm per frame), or None if MCFLIRT failed."""
    stem = motion_dir / (bold.name[:-len(".nii.gz")] + "_mcf")
    par = stem.with_name(stem.name + ".par")
    if not par.exists():
        subprocess.run(["mcflirt", "-in", str(bold), "-out", str(stem), "-plots"], capture_output=True, text=True)
        for ext in (".nii.gz", ".nii"):  # only the parameters are kept
            stem.with_name(stem.name + ext).unlink(missing_ok=True)
    return np.loadtxt(par) if par.exists() else None


def framewise_displacement(par):
    """Power et al. (2012): absolute frame-to-frame translations plus rotations as arc length on a 50 mm sphere."""
    d = np.diff(par, axis=0, prepend=par[:1])
    return np.abs(d[:, 3:6]).sum(1) + 50.0 * np.abs(d[:, 0:3]).sum(1)


def load_ecg(vhdr):
    """ECG channel of the EEG derivative in microvolts and its sampling rate."""
    import mne
    raw = mne.io.read_raw_brainvision(str(vhdr), preload=True, verbose="error")
    ecg = [name for name in raw.ch_names if re.sub(r"[^A-Z0-9]", "", name.upper()).startswith("ECG")]
    if len(ecg) != 1:
        raise ValueError(f"expected one ECG channel in {vhdr}")
    return raw.get_data(picks=ecg)[0] * 1e6, raw.info["sfreq"]


def detect_r_peaks(ecg, fs):
    """R peaks: 5-20 Hz band-pass, squared-difference energy over 120 ms, adaptive threshold, extra beats removed."""
    sos = butter(4, [5.0, 20.0], btype="band", fs=fs, output="sos")
    x = sosfiltfilt(sos, ecg.astype(np.float64))
    if skew(x) < 0:
        x = -x
    e = uniform_filter1d(np.diff(x, prepend=x[0]) ** 2, size=max(1, int(0.12 * fs)))
    # threshold: 30% of the 90th percentile of the energy in 8 s windows, one every second
    w = int(8 * fs)
    ref = np.array([np.percentile(e[max(0, i - w // 2): i + w // 2], 90) for i in range(0, len(e), int(fs))])
    thr = 0.3 * np.interp(np.arange(len(e)), np.arange(len(ref)) * int(fs), ref)
    cand, _ = find_peaks(e, distance=int(0.3 * fs))
    cand = cand[e[cand] > thr[cand]]
    h = int(0.06 * fs)
    peaks = np.array([max(0, c - h) + int(np.argmax(x[max(0, c - h): c + h + 1])) for c in cand], dtype=np.int64)
    peaks = np.unique(peaks)
    amp = x[peaks] if len(peaks) else np.zeros(0)
    # an interval far below the local (11 beats) or run median is an extra detection: drop the weaker beat
    while len(peaks) > 3:
        ibi = np.diff(peaks) / fs
        loc = median_filter(ibi, size=11, mode="nearest")
        bad = np.where((ibi < 0.65 * loc) | (ibi < 0.6 * np.median(ibi)))[0]
        if not len(bad):
            break
        i = bad[0]
        drop = i if amp[i] < amp[i + 1] else i + 1
        peaks = np.delete(peaks, drop)
        amp = np.delete(amp, drop)
    return peaks


def heart_rate(ecg, fs):
    """Heart rate (bpm) on a 10 Hz grid from the valid inter-beat intervals, and the run's quality."""
    peaks = detect_r_peaks(ecg, fs)
    dur = len(ecg) / fs
    grid = np.arange(0.0, dur, 1.0 / HR_HZ)
    t = peaks / fs
    ibi = np.diff(t)
    if len(ibi) < 5:
        return np.full_like(grid, np.nan), {"n_beats": int(len(t)), "valid_fraction": 0.0, "median_hr": float("nan")}
    loc = median_filter(ibi, size=11, mode="nearest")
    gm = np.median(ibi)
    ok = (ibi > 0.33) & (ibi < 2.0) & (ibi < 1.6 * loc) & (ibi > 0.6 * gm) & (ibi < 1.6 * gm)
    mid = (t[:-1] + t[1:]) / 2
    hr = np.interp(grid, mid[ok], 60.0 / ibi[ok]) if ok.sum() >= 2 else np.full_like(grid, np.nan)
    info = {"n_beats": int(len(t)), "valid_fraction": float(ibi[ok].sum() / dur),
            "median_hr": float(np.median(60.0 / ibi[ok])) if ok.any() else float("nan")}
    return hr, info


def cardiac_response(fs=HR_HZ, length_s=32.0):
    """Cardiac response function of Chang, Cunningham and Glover (2009)."""
    t = np.arange(0.0, length_s, 1.0 / fs)
    return 0.6 * t ** 2.7 * np.exp(-t / 1.6) - 16.0 / np.sqrt(2 * np.pi * 9) * np.exp(-0.5 * (t - 12.0) ** 2 / 9)


def cardiac_regressors(vhdr):
    """Demeaned heart rate convolved with the cardiac response, its derivative (10 Hz grid), sampling rate, quality."""
    ecg, fs = load_ecg(vhdr)
    hr, info = heart_rate(ecg, fs)
    x = hr - np.nanmean(hr)
    reg = np.convolve(x, cardiac_response())[: len(x)] / HR_HZ
    return reg, np.gradient(reg) * HR_HZ, fs, info


def noise_regressors(bold):
    """Global signal, its derivative and five tCompCor components per frame, (n_frames, 7)."""
    import nibabel as nib
    img = np.asarray(nib.load(str(bold)).dataobj, dtype=np.float32)
    n = img.shape[-1]
    v = img.reshape(-1, n)
    mean = v.mean(1)
    x = v[mean > 0.3 * np.percentile(mean, 99)].astype(np.float64)  # brain mask
    gs = x.mean(0)
    t = np.arange(n, dtype=np.float64)
    a = np.stack([np.ones(n), t - t.mean()], 1)
    x = x - (x @ np.linalg.pinv(a).T) @ a.T  # linear detrend per voxel
    sd = x.std(1)
    top = x[sd >= np.percentile(sd, 98)]
    top = (top - top.mean(1, keepdims=True)) / (top.std(1, keepdims=True) + 1e-8)
    u, s, _ = np.linalg.svd(top.T, full_matrices=False)
    return np.concatenate([np.stack([gs, np.gradient(gs)], 1), u[:, :5] * s[:5]], 1)


def run_confounds(bold, vhdr, motion_dir):
    """(n_frames, 16) confounds of every frame of a run (cardiac NaN where the frame has no trigger), quality."""
    par = motion_parameters(bold, motion_dir)
    if par is None:
        return None, None
    motion = np.concatenate([par[:, [3, 4, 5, 0, 1, 2]], framewise_displacement(par)[:, None]], 1)
    noise = noise_regressors(bold)
    if len(motion) != len(noise):
        return None, None
    reg, der, fs, info = cardiac_regressors(vhdr)
    positions = np.asarray(r128_positions(vhdr.parent / read_header(vhdr)["MarkerFile"]))
    cardiac = np.full((len(motion), 2), np.nan)
    trigger = np.arange(len(motion)) - FIRST_R128_FRAME
    has = (trigger >= 0) & (trigger < len(positions))
    idx = np.clip(np.round(positions[trigger[has]] / fs * HR_HZ).astype(int), 0, len(reg) - 1)
    cardiac[has] = np.stack([reg[idx], der[idx]], 1)
    return np.concatenate([motion, cardiac, noise], 1), info


def borrow(confounds):
    """Each column group of every window from a window of another subject, chosen by a hash of the window name."""
    keys = sorted(confounds)
    subject = {k: k.split("_")[1] for k in keys}
    pools = {s: [k for k in keys if subject[k] != s] for s in set(subject.values())}
    out = {}
    for k in keys:
        pool = pools[subject[k]]
        donors = [pool[int(hashlib.sha256((salt + k).encode()).hexdigest(), 16) % len(pool)] for salt, _ in BORROWED]
        out[k] = np.concatenate([confounds[d][:, cols] for d, (_, cols) in zip(donors, BORROWED)], 1)
    return out


def main():
    p = argparse.ArgumentParser(description="Motion, cardiac and physiological-noise confounds of the aligned windows")
    p.add_argument("--dataset", choices=sorted(TASKS), required=True)
    p.add_argument("--raw_root", type=Path, required=True, help="directory with the OpenNeuro BIDS trees")
    p.add_argument("--data_root", type=Path, required=True, help="directory with the aligned window caches")
    p.add_argument("--hrf_lag_tr", type=int, default=3, help="selects the aligned cache")
    p.add_argument("--motion_dir", type=Path, default=None,
                   help="MCFLIRT parameters (default <data_root>/motion/<dataset>)")
    p.add_argument("--output", type=Path, default=None, help="default <aligned cache>/confounds.pt")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    cache = args.data_root / aligned_dirname(args.dataset, args.hrf_lag_tr)
    motion_dir = args.motion_dir or args.data_root / "motion" / args.dataset
    output = args.output or cache / "confounds.pt"
    motion_dir.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    groups = list_windows(cache / "windows", args.dataset)
    if not groups:
        raise SystemExit(f"no windows in {cache / 'windows'}")
    root, prefix = args.raw_root / args.dataset, PREFIX[args.dataset]

    def process(key):
        subject, task, run = key
        run_entity = "" if run == "1" else f"_run-{run}"
        bold = root / subject / "func" / f"{subject}_task-{task}{run_entity}_bold.nii.gz"
        vhdr = root / "derivatives" / subject / "eeg_pp" / f"{prefix}{subject}_task-{task}{run_entity}_eeg_pp.vhdr"
        if not bold.is_file() or not vhdr.is_file():
            return key, None, None
        return (key, *run_confounds(bold, vhdr, motion_dir))

    confounds, quality = {}, {}
    with ThreadPoolExecutor(args.workers) as ex:
        for (subject, task, run), table, info in ex.map(process, sorted(groups)):
            if table is None:
                print(f"{subject} task-{task} run-{run}: no BOLD, EEG derivative or motion parameters, skipped")
                continue
            quality[f"{subject}_task-{task}_run-{run}"] = info
            for window, name in groups[subject, task, run]:
                start = window * STRIDE
                if start + T_WIN <= len(table):
                    confounds[name] = table[start:start + T_WIN].astype(np.float32)
    confounds = dict(sorted(confounds.items()))
    torch.save(confounds, output)
    torch.save(borrow(confounds), output.with_name(output.stem + "_borrowed.pt"))
    with open(output.with_name(output.stem + "_cardiac_quality.json"), "w") as f:
        json.dump(quality, f, indent=1)
    fd = np.median([c[:, 6].mean() for c in confounds.values()])
    valid = np.median([q["valid_fraction"] for q in quality.values()])
    print(f"{len(confounds)} windows, {len(quality)} runs, median FD {fd:.3f} mm, ECG valid fraction {valid:.2f}")


if __name__ == "__main__":
    main()
