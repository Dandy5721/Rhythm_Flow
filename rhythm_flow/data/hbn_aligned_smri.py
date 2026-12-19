"""HBN T1 resampled into the BOLD grid (header affines only), then encoded like the sMRI of hbn_preprocess.

Writes <out_dir>/<subject_id>.pt with smri_bold_enc (32, 10, 10, 6) and coverage (BOLD grid fraction inside the T1).
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import torch

from rhythm_flow.data.hbn_preprocess import discover_subjects, subjects_from_sources
from rhythm_flow.data.mri import resize
from rhythm_flow.vae import encode_volume, load_vae


def canonical_grid(img):
    """Affine and shape of nib.as_closest_canonical(img) without loading the data."""
    from nibabel.orientations import inv_ornt_aff, io_orientation
    ornt = io_orientation(img.affine)
    shape = np.array(img.shape[:3])
    return img.affine @ inv_ornt_aff(ornt, tuple(shape)), tuple(int(x) for x in shape[ornt[:, 0].astype(int).argsort()])


def resample_t1(info):
    import nibabel as nib
    from scipy.ndimage import map_coordinates
    try:
        bold_affine, bold_shape = canonical_grid(nib.load(info["fmri"]))
        t1 = nib.as_closest_canonical(nib.load(info["smri"]))
        data = t1.get_fdata(dtype=np.float32)
        ijk = np.stack(np.meshgrid(*[np.arange(n) for n in bold_shape], indexing="ij"), 0).reshape(3, -1)
        xyz = bold_affine[:3, :3] @ ijk + bold_affine[:3, 3:4]
        inverse = np.linalg.inv(t1.affine)
        t1_ijk = inverse[:3, :3] @ xyz + inverse[:3, 3:4]
        vol = map_coordinates(data, t1_ijk, order=1, mode="constant", cval=float(data.min())).reshape(bold_shape)
        coverage = float(((t1_ijk >= 0) & (t1_ijk <= np.array(data.shape)[:, None] - 1)).all(0).mean())
        return info["subject_id"], vol.astype(np.float32), coverage
    except Exception as exc:  # corrupt or incomplete source files
        return info["subject_id"], None, str(exc)


def minmax(vol):
    lo, hi = vol.min(), vol.max()
    return vol if hi - lo < 1e-8 else (vol - lo) / (hi - lo) * 2 - 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eeg_root", required=True, help="directory with the OpenNeuro HBN EEG releases")
    p.add_argument("--bids_root", required=True, help="HBN MRI in BIDS layout")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--sources", default=None, help="pinned file list; default: discover files")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    subjects = (subjects_from_sources(args.sources, args.eeg_root, args.bids_root) if args.sources
                else discover_subjects(args.eeg_root, args.bids_root))
    pending = [s for s in subjects if not os.path.exists(os.path.join(args.out_dir, f"{s['subject_id']}.pt"))]
    print(f"{len(pending)} of {len(subjects)} subjects to process")
    device = torch.device(args.device)
    vae = load_vae(device)
    with Pool(args.workers) as pool:
        for sid, vol, coverage in pool.imap_unordered(resample_t1, pending, chunksize=2):
            if vol is None:
                print(f"{sid} skipped: {coverage}")
                continue
            enc = encode_volume(vae, resize(minmax(torch.from_numpy(vol))), device)
            out = os.path.join(args.out_dir, f"{sid}.pt")
            torch.save({"smri_bold_enc": enc, "coverage": coverage}, out + ".tmp")
            os.replace(out + ".tmp", out)


if __name__ == "__main__":
    main()
