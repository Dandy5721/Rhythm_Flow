#!/usr/bin/env bash
# RhythmFlow models of Table I and Fig. 3a, b on ds002336 and ds002338, three seeds each, one GPU per run.
#   scripts/train_simultaneous.sh [table] [ablations] [lag]      (default: all)
# Runs go to $RUNS/<cohort>_<name>/seed<s> (lag sweep: $RUNS/lag/<dataset>_lag<L>/seed<s>); finished runs are skipped.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=${PYTHON:-python}
DATA=${SIMULT_DATA:?set SIMULT_DATA to the simultaneous data root (contains ds002336/, ds002336_aligned/, ...)}
RUNS=${RUNS:-runs}
SEEDS=(2027 1 2)
DATASETS=(ds002336 ds002338)
PARTS=("${@:-table ablations lag}")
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
    case $part in
    table)  # Table I: RhythmFlow, multi, sMRI only, no L_EEG, single conditional flow
        for seed in "${SEEDS[@]}"; do
            for ds in "${DATASETS[@]}"; do
                train "$RUNS/${ds}_rhythm_flow" "$seed" --cohort "$ds"
                for variant in smri_only no_leeg conditional_flow; do
                    train "$RUNS/${ds}_$variant" "$seed" --cohort "$ds" --variant "$variant"
                done
            done
            train "$RUNS/multi_rhythm_flow" "$seed" --cohort multi
        done ;;
    ablations)  # Fig. 3a: encoder and mechanism ablations, number of spatial modes K, learnable HRF kernel
        for seed in "${SEEDS[@]}"; do
            for ds in "${DATASETS[@]}"; do
                for variant in kuramoto cnn transformer no_rhythm_gate no_zero_ref no_stopgrad no_encoder_coupling \
                               learnable_hrf; do
                    train "$RUNS/${ds}_$variant" "$seed" --cohort "$ds" --variant "$variant"
                done
                for k in 4 24; do
                    train "$RUNS/${ds}_k$k" "$seed" --cohort "$ds" --spatial_rank "$k"
                done
            done
        done ;;
    lag)  # Fig. 3b: EEG-fMRI lag in TR (lag 3 is the main model); needs the aligned data of every lag
        for seed in "${SEEDS[@]}"; do
            for lag in 0 1 2 4 5; do
                train "$RUNS/lag/ds002336_lag$lag" "$seed" --cohort ds002336 --split "splits/ds002336_lag$lag.json"
            done
            for lag in 0 2 4 6 8 10; do
                train "$RUNS/lag/ds002338_lag$lag" "$seed" --cohort ds002338 --split "splits/ds002338_lag$lag.json"
            done
        done ;;
    *) echo "unknown part $part (table, ablations, lag)" >&2; exit 1 ;;
    esac
done
