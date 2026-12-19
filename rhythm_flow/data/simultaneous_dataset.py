"""Aligned EEG-fMRI windows of ds002336 / ds002338 with within-run (+16 TR) and cross-subject control EEG."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from rhythm_flow.data.simultaneous_align import EEG_HZ, aligned_dirname


@dataclass(frozen=True)
class Window:
    subject: str
    task: str
    run: str
    window: int
    eeg_path: Path
    fmri_path: Path

    @property
    def run_key(self):
        return f"{self.subject}/task-{self.task}/run-{self.run}"


def read(path, key):
    return torch.load(path, map_location="cpu", weights_only=False)[key]


def window_lag(payload):
    """HRF lag (TR) of an aligned window."""
    if "hrf_lag_tr" in payload:
        return int(payload["hrf_lag_tr"])
    alignment = payload["trigger"]["alignment"]
    return int(alignment.get("hrf_lag_tr", alignment.get("hrf_lag_trs")))


class SimultaneousDataset(Dataset):
    SPLITS = {"train": "train_subjects", "validation": "validation_subjects", "test": "test_subjects"}
    DONORS = {"validation": "train", "test": "validation"}

    def __init__(self, data_root, split_file, split, eeg_samples=None, cross_seed=2027, shift_windows=2,
                 aligned_dir=None):
        with open(split_file, encoding="utf-8") as f:
            manifest = json.load(f)
        self.dataset = manifest["dataset"]
        root = Path(data_root)
        self.fmri_dir = root / self.dataset
        self.hrf_lag_tr = int(manifest["alignment"]["hrf_lag_tr"])
        self.aligned_dir = Path(aligned_dir) if aligned_dir else root / aligned_dirname(self.dataset, self.hrf_lag_tr)
        self.window_samples = int(manifest["alignment"]["eeg_window_samples"])
        self.eeg_samples = eeg_samples
        self.cross_seed = cross_seed
        self.shift_windows = shift_windows
        subjects, tasks = set(manifest[self.SPLITS[split]]), set(manifest["tasks"])
        # a one-subject split (leave-one-subject-out) takes its cross-subject EEG from the next split
        donors = set()
        if len(subjects) == 1 and split in self.DONORS:
            donors = set(manifest[self.SPLITS[self.DONORS[split]]]) - subjects
        pattern = re.compile(rf"^{re.escape(self.dataset)}_(sub-[^_]+)_task-([^_]+)_run-([^_]+)_win(\d+)\.pt$")

        windows = []
        for path in sorted((self.aligned_dir / "windows").glob(f"{self.dataset}_*.pt")):
            m = pattern.match(path.name)
            if m is None or m.group(1) not in subjects | donors or m.group(2) not in tasks:
                continue
            w = int(m.group(4))
            if split != "train" and w % 2 == 0:  # windows have stride 8 TR, keep every other one
                continue
            windows.append(Window(m.group(1), m.group(2), m.group(3), w, path, self.fmri_dir / path.name))
        self.all_windows = {(w.subject, w.task, w.run, w.window): w for w in windows}
        self.records = [w for w in windows if w.subject in subjects
                        and self.shifted(w) is not None and self.cross(w) is not None]
        if not self.records:
            raise RuntimeError(f"no aligned windows for split {split!r} in {self.aligned_dir}")

    def shifted(self, w):
        return self.all_windows.get((w.subject, w.task, w.run, w.window + self.shift_windows))

    def cross(self, w):
        candidates = sorted((c for c in self.all_windows.values()
                             if c.subject != w.subject and (c.task, c.run, c.window) == (w.task, w.run, w.window)),
                            key=lambda c: (c.subject, c.eeg_path.name))
        if not candidates:
            return None
        digest = hashlib.sha256(f"{self.cross_seed}:{w.eeg_path.name}".encode()).digest()
        return candidates[int.from_bytes(digest[:8], "big") % len(candidates)]

    def load_eeg(self, w):
        payload = torch.load(w.eeg_path, map_location="cpu", weights_only=False)
        if window_lag(payload) != self.hrf_lag_tr:
            raise ValueError(f"{w.eeg_path} was aligned with a different HRF lag")
        eeg = payload["eeg"]
        if eeg.shape != (63, self.window_samples):
            raise ValueError(f"unexpected EEG shape {tuple(eeg.shape)} in {w.eeg_path}")
        return eeg[:, :self.eeg_samples].float() if self.eeg_samples else eeg.float()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        w = self.records[index]
        shifted, cross = self.shifted(w), self.cross(w)
        return {
            "eeg": self.load_eeg(w),
            "shifted_eeg": self.load_eeg(shifted),
            "cross_eeg": self.load_eeg(cross),
            "fmri_enc": read(w.fmri_path, "fmri_enc").float(),
            "smri_enc": read(self.aligned_dir / "smri" / f"{w.subject}.pt", "smri_enc").float(),
            "subject": w.subject, "task": w.task, "run": w.run, "window": w.window, "source_key": w.eeg_path.stem,
        }


def remove_band(eeg, low, high):
    """Remove one band from a (channels, samples) window and z-score each channel again.

    High-pass at `high` when low <= 0, low-pass at `low` when high >= 99, band-stop otherwise.
    """
    from scipy.signal import butter, sosfiltfilt
    if low <= 0:
        sos = butter(4, high, btype="highpass", fs=EEG_HZ, output="sos")
    elif high >= 99:
        sos = butter(4, low, btype="lowpass", fs=EEG_HZ, output="sos")
    else:
        sos = butter(4, [low, high], btype="bandstop", fs=EEG_HZ, output="sos")
    x = sosfiltfilt(sos, eeg.numpy().astype(np.float64), axis=-1)
    x = (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-6)
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
