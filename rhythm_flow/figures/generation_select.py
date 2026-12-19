"""Example subject of Fig. 4a, b by a fixed rule.

Among the development subjects whose seed-mean RhythmFlow MSE (subject generalization) is below the median, take the
one with the highest seed-mean RhythmFlow RSA-ROI, shown at the seed with the highest RSA-ROI for that subject.
Prints "SUBJECT_ID INDEX", INDEX being the position of that seed's file in --rf_json.

    python -m rhythm_flow.figures.generation_select --rf_json rf_s0.json rf_s1.json rf_s2.json
"""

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
