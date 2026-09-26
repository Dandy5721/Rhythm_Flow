"""HBN latent cache (see hbn_preprocess.py) and the benchmark conditions.

Each <subject_id>.pt holds eeg (128, 6000), smri_enc (32, 10, 10, 6) and the fMRI latents
fmri_enc_0 / fmri_enc_16 (32, 16, 10, 10, 6).
"""

import glob
import hashlib
import json
import os

import torch
from torch.utils.data import Dataset

# condition -> (split, fMRI window)
CONDITIONS = {
    "training": ("train", "fmri_enc_0"),
    "temporal_gen": ("train", "fmri_enc_16"),
    "validation": ("val", "fmri_enc_0"),
    "subject_gen": ("test", "fmri_enc_0"),
    "joint_gen": ("test", "fmri_enc_16"),
}


def assign_split(subject_ids, split_file):
    """subject -> train / val / test.

    Accepts splits/hbn_cohort.json ({"subjects": {id: "train" | "val" | "dev"}}) or the benchmark
    split file (val_subjects / test_subjects lists; every other subject is training).
    """
    with open(split_file, encoding="utf-8") as f:
        split = json.load(f)
    if isinstance(split.get("subjects"), dict):
        labels = {sid: {"dev": "test"}.get(label, label) for sid, label in split["subjects"].items()}
        if set(labels) != set(subject_ids):
            raise ValueError(f"the cache and {split_file} list different subjects")
        return labels
    test, val = set(split.get("test_subjects", [])), set(split.get("val_subjects", []))
    return {sid: "test" if sid in test else "val" if sid in val else "train" for sid in subject_ids}


class HBNDataset(Dataset):
    """Items {eeg, fmri_enc, smri_enc, subject_id}; with cross_seed also cross_eeg of another subject."""

    def __init__(self, cache_dir, condition, split_file, cross_seed=None):
        split, self.fmri_key = CONDITIONS[condition]
        paths = sorted(glob.glob(os.path.join(cache_dir, "*.pt")))
        ids = [os.path.splitext(os.path.basename(p))[0] for p in paths]
        labels = assign_split(ids, split_file)
        self.files = [(sid, p) for sid, p in zip(ids, paths) if labels[sid] == split]
        self.cross = None
        if cross_seed is not None:
            n = len(self.files)
            self.cross = [(i + 1 + int.from_bytes(hashlib.sha256(f"hbn-cross|{cross_seed}|{sid}".encode()).digest()[:8],
                                                  "little") % (n - 1)) % n for i, (sid, _) in enumerate(self.files)]
        print(f"HBN {condition}: {len(self.files)} subjects")

    def __len__(self):
        return len(self.files)

    def _load(self, index):
        sid, path = self.files[index]
        d = torch.load(path, map_location="cpu", weights_only=False)
        return {"eeg": d["eeg"].float(), "fmri_enc": d[self.fmri_key].float(), "smri_enc": d["smri_enc"].float(),
                "subject_id": sid}

    def __getitem__(self, index):
        item = self._load(index)
        if self.cross is not None:
            item["cross_eeg"] = self._load(self.cross[index])["eeg"]
        return item
