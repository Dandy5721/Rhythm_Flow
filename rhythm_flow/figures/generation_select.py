"""Example subject of Fig. 4 (highest RSA-ROI among the below-median-MSE subjects); prints "SUBJECT_ID SEED_INDEX"."""

import argparse
import sys

import numpy as np

from rhythm_flow.figures.generation import check_same_subjects, load_subject_gen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rf_json", nargs="+", required=True, help="RhythmFlow result files, one per seed")
    a = p.parse_args()
    rfs = [load_subject_gen(f) for f in a.rf_json]
    sids = check_same_subjects(dict(zip(a.rf_json, rfs)))
    rsa = np.array([[m[k]["rsa_roi"] for m in rfs] for k in sids])
    mse = np.array([[m[k]["mse"] for m in rfs] for k in sids])
    rsa_m, mse_m = rsa.mean(1), mse.mean(1)
    median = float(np.median(mse_m))
    eligible = np.flatnonzero(mse_m < median)
    i = int(eligible[np.argmax(rsa_m[eligible])])
    j = int(np.argmax(rsa[i]))
    print(f"{len(sids)} subjects, median seed-mean MSE {median:.6f}, {len(eligible)} below it; {sids[i]}: "
          f"seed-mean RSA-ROI {rsa_m[i]:.4f}, seed-mean MSE {mse_m[i]:.6f}", file=sys.stderr)
    print(f"{sids[i]} {j}")


if __name__ == "__main__":
    main()
