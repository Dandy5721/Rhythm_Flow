#!/usr/bin/env bash
# Held-out subjects (Fig. 2): five-fold subject cross-validation (RhythmFlow with three seeds, sMRI only with one)
# and leave-one-subject-out (one model per held-out subject, seed 2027).
#   scripts/train_heldout.sh [cv] [loso]      (default: both)
# Runs are written to $RUNS/cv/<dataset>_fold<k>_<name>/seed<s> and $RUNS/loso/<dataset>_fold<k>_<name>/seed2027;
# finished runs are skipped.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=${PYTHON:-python}
DATA=${SIMULT_DATA:?set SIMULT_DATA to the simultaneous data root (contains ds002336/, ds002336_aligned/, ...)}
RUNS=${RUNS:-runs}
PARTS=("${@:-cv loso}")
declare -A N_LOSO=([ds002336]=10 [ds002338]=17)
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"

train() {  # train <run dir> <seed> <trainer arguments>
    local dir=$1/seed$2 seed=$2
    shift 2
    [[ -f $dir/ckpt_final.pth ]] && return 0
    echo "RhythmFlow: training $dir"
    rm -f "$dir/metrics.jsonl"
    $PY -m rhythm_flow.train.train_simultaneous --data_root "$DATA" --seed "$seed" --save_dir "$dir" "$@"
}

for part in ${PARTS[@]}; do
    for ds in ds002336 ds002338; do
        case $part in
        cv)
            for fold in 0 1 2 3 4; do
                split=splits/${ds}_cv_fold$fold.json
                for seed in 2027 1 2; do
                    train "$RUNS/cv/${ds}_fold${fold}_rhythm_flow" "$seed" --cohort "$ds" --split "$split"
                done
                train "$RUNS/cv/${ds}_fold${fold}_smri_only" 2027 --cohort "$ds" --split "$split" --variant smri_only
            done ;;
        loso)
            for ((fold = 0; fold < N_LOSO[$ds]; fold++)); do
                split=splits/${ds}_loso_fold$fold.json
                train "$RUNS/loso/${ds}_fold${fold}_rhythm_flow" 2027 --cohort "$ds" --split "$split"
                train "$RUNS/loso/${ds}_fold${fold}_smri_only" 2027 --cohort "$ds" --split "$split" --variant smri_only
            done ;;
        *) echo "unknown part $part (cv, loso)" >&2; exit 1 ;;
        esac
    done
done
