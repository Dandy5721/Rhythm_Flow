"""Fit the closed-form anatomy branch A (Sec. II-A): kernel ridge from the sMRI latent to the temporal mean of the
fMRI latent, on the training subjects of a split.

simultaneous  gamma and lambda by leave-one-subject-out; one split file per dataset (two for multi).
hbn           gamma and lambda by five-fold cross-validation; --random_effects_output adds the shrunk effect of
              every training subject (temporal generalization).

    python -m rhythm_flow.train.fit_anatomy simultaneous --data_root <root> --split splits/ds002336.json --output a.pt
    python -m rhythm_flow.train.fit_anatomy hbn --cache_dir <hbn_cache> --output hbn.pt --random_effects_output hbn_t.pt
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from rhythm_flow.data.hbn_dataset import HBNDataset
from rhythm_flow.models.anatomy import rbf_kernel, squared_distances

GAMMAS = (0.1, 0.3, 1.0, 3.0, 10.0)
LAMBDAS = {"simultaneous": (1e-2, 1e-1, 1.0, 10.0, 100.0), "hbn": (1e-3, 1e-2, 1e-1, 1.0)}
SPLIT = Path(__file__).resolve().parents[2] / "splits" / "hbn_cohort.json"


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def kernel_ridge(z_train, y_train, z_test, gamma, lam):
    median = squared_distances(z_train, z_train).median().clamp_min(1e-6)
    K = rbf_kernel(z_train, z_train, gamma, median)
    eye = torch.eye(len(z_train), dtype=z_train.dtype)
    return rbf_kernel(z_test, z_train, gamma, median) @ torch.linalg.solve(K + lam * eye, y_train)


def standardize(x):
    mu, sd = x.mean(0), x.std(0) + 1e-6
    return (x - mu) / sd, mu, sd


def select_loso(Z, Yc):
    """Leave-one-subject-out R^2 of every (gamma, lambda); the template is re-estimated without the held-out subject."""
    best = (0.0, 1.0, float("inf"))
    for gamma in GAMMAS:
        for lam in LAMBDAS["simultaneous"]:
            errors = []
            for i in range(len(Z)):
                keep = torch.ones(len(Z), dtype=torch.bool)
                keep[i] = False
                mean = Yc[keep].mean(0, keepdim=True)
                prediction = kernel_ridge(Z[keep], Yc[keep] - mean, Z[i:i + 1], gamma, lam) + mean
                errors.append(float(((prediction - Yc[i:i + 1]) ** 2).mean()) / float(((mean - Yc[i:i + 1]) ** 2).mean()))
            r2 = 1 - np.mean(errors)
            if r2 > best[0]:
                best = (r2, gamma, lam)
    return best


def select_kfold(Z, Y, n_folds=5):
    folds = torch.randperm(len(Z), generator=torch.Generator().manual_seed(0)).chunk(n_folds)
    best = None
    for gamma in GAMMAS:
        for lam in LAMBDAS["hbn"]:
            errors = []
            for fold in folds:
                keep = torch.ones(len(Z), dtype=torch.bool)
                keep[fold] = False
                prediction = kernel_ridge(Z[keep], Y[keep], Z[fold], gamma, lam)
                errors.append(float(((prediction - Y[fold]) ** 2).mean()) / float((Y[fold] ** 2).mean()))
            if best is None or 1 - np.mean(errors) > best[0]:
                best = (1 - np.mean(errors), gamma, lam)
    return best


def save(payload, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)


def fit_simultaneous(args):
    root, X, Y = Path(args.data_root), [], []
    for split_file in args.split:
        with open(split_file, encoding="utf-8") as f:
            manifest = json.load(f)
        dataset = manifest["dataset"]
        for subject in manifest["train_subjects"]:
            windows = sorted((root / dataset).glob(f"{dataset}_{subject}_*.pt"))
            Y.append(torch.stack([_load(w)["fmri_enc"].float().mean(1) for w in windows]).mean(0))
            X.append(_load(root / f"{dataset}_aligned" / "smri" / f"{subject}.pt")["smri_enc"].float())
    X, Y = torch.stack(X).flatten(1).double(), torch.stack(Y)
    template = Y.mean(0, keepdim=True)
    Yc = (Y - template).flatten(1).double()
    Z, mu, sd = standardize(X)
    r2, gamma, lam = select_loso(Z, Yc)
    kind = "template" if lam == float("inf") else "kernel ridge"
    print(f"{args.output}: {len(Z)} training subjects, cross-validated R2 {r2:+.3f}, gamma {gamma}, lambda {lam} ({kind})")
    save({"gamma": gamma, "lam": lam, "mu": mu.float(), "sd": sd.float(), "Zt": Z.float(), "Yt": Yc.float(),
          "tmpl": template, "features": "old", "cv_r2": r2}, args.output)


def _hbn_subjects(args, condition):
    ids, smri, aligned, first, later = [], [], [], [], []
    for sid, path in HBNDataset(args.cache_dir, condition, args.split_file).files:
        d = _load(path)
        ids.append(sid)
        smri.append(d["smri_enc"].float())
        if args.features != "old":
            aligned.append(_load(Path(args.aligned_smri_dir) / f"{sid}.pt")["smri_bold_enc"].float())
        first.append(d["fmri_enc_0"].float().mean(1))
        later.append(d["fmri_enc_16"].float().mean(1))
    return ids, torch.stack(smri), aligned and torch.stack(aligned), torch.stack(first), torch.stack(later)


def _hbn_features(features, smri, aligned):
    if features == "old":
        return smri.flatten(1).double()
    if features == "aligned":
        return aligned.flatten(1).double()
    return torch.cat([smri.flatten(1), aligned.flatten(1)], 1).double()


def fit_hbn(args):
    if args.features != "old" and not args.aligned_smri_dir:
        raise SystemExit(f"--features {args.features} needs --aligned_smri_dir")
    ids, smri, aligned, first, _ = _hbn_subjects(args, "training")
    template = first.mean(0, keepdim=True)
    Y = (first - template).flatten(1).double()
    Z, mu, sd = standardize(_hbn_features(args.features, smri, aligned))
    r2, gamma, lam = select_kfold(Z, Y)
    print(f"{args.output}: {len(Z)} training subjects, cross-validated R2 {r2:+.3f}, gamma {gamma}, lambda {lam}")
    kernel = {"gamma": gamma, "lam": lam, "mu": mu.float(), "sd": sd.float(), "Zt": Z.float(), "Yt": Y.float(),
              "tmpl": template, "features": args.features}
    save(kernel, args.output)
    if args.random_effects_output:
        save(add_random_effects(kernel, args, ids, smri, aligned, first), args.random_effects_output)


def add_random_effects(kernel, args, train_ids, train_smri, train_aligned, train_first):
    """u = kappa (A*_first - f) with kappa = s_u^2 / (s_u^2 + s_e^2) from the two windows of the validation subjects."""
    template, Zt, mu, sd = kernel["tmpl"], kernel["Zt"].double(), kernel["mu"].double(), kernel["sd"].double()
    median = squared_distances(Zt, Zt).median()
    K = rbf_kernel(Zt, Zt, kernel["gamma"], median)
    alpha = torch.linalg.solve(K + kernel["lam"] * torch.eye(len(Zt), dtype=torch.double), kernel["Yt"].double())

    def predict(smri, aligned):
        z = (_hbn_features(args.features, smri, aligned) - mu) / sd
        return (rbf_kernel(z, Zt, kernel["gamma"], median) @ alpha).float().view(len(smri), *template.shape[1:]) + template

    _, val_smri, val_aligned, val_first, val_later = _hbn_subjects(args, "validation")
    fit_val = predict(val_smri, val_aligned)
    noise = float(((val_later - val_first) ** 2).mean()) / 2
    subject = max(float(((val_first - fit_val) ** 2).mean()) - noise, 0.0)
    kappa = subject / (subject + noise)
    effects = kappa * (train_first - predict(train_smri, train_aligned))
    print(f"random effects of {len(train_ids)} training subjects, kappa {kappa:.3f}")
    return {**kernel, "re": {s: effects[i].clone() for i, s in enumerate(train_ids)}, "kappa": kappa}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cohort", required=True)
    s = sub.add_parser("simultaneous")
    s.add_argument("--data_root", required=True, help="contains <dataset>/ and <dataset>_aligned/")
    s.add_argument("--split", nargs="+", required=True, help="split file(s); the training subjects are fitted")
    s.add_argument("--output", required=True)
    h = sub.add_parser("hbn")
    h.add_argument("--cache_dir", required=True)
    h.add_argument("--split_file", default=str(SPLIT))
    h.add_argument("--features", choices=("old", "aligned", "both"), default="old",
                   help="sMRI latent of the cache (old), T1 in the functional grid (aligned), or both")
    h.add_argument("--aligned_smri_dir", default=None, help="<subject>.pt files with smri_bold_enc")
    h.add_argument("--output", required=True)
    h.add_argument("--random_effects_output", default=None)
    args = p.parse_args()
    fit_simultaneous(args) if args.cohort == "simultaneous" else fit_hbn(args)


if __name__ == "__main__":
    main()
