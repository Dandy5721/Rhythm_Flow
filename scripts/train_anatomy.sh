#!/usr/bin/env bash
# Closed-form anatomy branch A of every evaluated split (CPU, minutes each).
#   scripts/train_anatomy.sh [simultaneous] [hbn]      (default: both)
# Kernels are written to $KERNELS: <dataset>.pt, multi.pt, <dataset>_cv<k>.pt, <dataset>_loso<k>.pt, hbn_old.pt,
# hbn_old_temporal.pt (with the random effects of the training subjects) and, with HBN_ALIGNED_SMRI, hbn_aligned{,_temporal}.pt.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=${PYTHON:-python}
KERNELS=${KERNELS:-kernels}
PARTS=("${@:-simultaneous hbn}")
declare -A N_LOSO=([ds002336]=10 [ds002338]=17)
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$KERNELS"

fit() {  # fit <output> <fit_anatomy arguments>
    local out=$1
    shift
    [[ -f $out ]] && return 0
    $PY -m rhythm_flow.train.fit_anatomy "$@" --output "$out"
}

for part in ${PARTS[@]}; do
    case $part in
    simultaneous)
        DATA=${SIMULT_DATA:?set SIMULT_DATA to the simultaneous data root}
        for ds in ds002336 ds002338; do
            fit "$KERNELS/$ds.pt" simultaneous --data_root "$DATA" --split "splits/$ds.json"
            for fold in 0 1 2 3 4; do
                fit "$KERNELS/${ds}_cv$fold.pt" simultaneous --data_root "$DATA" --split "splits/${ds}_cv_fold$fold.json"
            done
            for ((fold = 0; fold < N_LOSO[$ds]; fold++)); do
                fit "$KERNELS/${ds}_loso$fold.pt" simultaneous --data_root "$DATA" --split "splits/${ds}_loso_fold$fold.json"
            done
        done
        fit "$KERNELS/multi.pt" simultaneous --data_root "$DATA" --split splits/ds002336.json splits/ds002338.json ;;
    hbn)
        HBN_CACHE=${HBN_CACHE:?set HBN_CACHE to the HBN latent cache}
        fit "$KERNELS/hbn_old.pt" hbn --cache_dir "$HBN_CACHE" --random_effects_output "$KERNELS/hbn_old_temporal.pt"
        if [[ -n ${HBN_ALIGNED_SMRI:-} ]]; then
            fit "$KERNELS/hbn_aligned.pt" hbn --cache_dir "$HBN_CACHE" --features aligned --aligned_smri_dir "$HBN_ALIGNED_SMRI" \
                --random_effects_output "$KERNELS/hbn_aligned_temporal.pt"
        fi ;;
    *) echo "unknown part $part (simultaneous, hbn)" >&2; exit 1 ;;
    esac
done
