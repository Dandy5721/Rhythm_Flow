#!/usr/bin/env bash
# RhythmFlow on HBN (Table II), seeds 0 1 2, with the "no encoder coupling" row. ALL_VARIANTS=1 also trains the
# other encoder variants and K = 4, 32 discussed in Sec. III.
# Runs are written to $RUNS/hbn_rhythm_flow/seed<s> and $RUNS/hbn_<variant>/seed<s>; finished runs are skipped.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=${PYTHON:-python}
HBN_CACHE=${HBN_CACHE:?set HBN_CACHE to the HBN latent cache}
RUNS=${RUNS:-runs}
SEEDS=(0 1 2)
VARIANTS=(no_encoder_coupling)
[[ ${ALL_VARIANTS:-0} == 1 ]] && VARIANTS+=(kuramoto cnn transformer no_rhythm_gate no_zero_ref no_stopgrad no_leeg)
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"

train() {  # train <run dir> <seed> <trainer arguments>
    local dir=$1/seed$2 seed=$2
    shift 2
    [[ -f $dir/ckpt_final.pth ]] && return 0
    echo "RhythmFlow: training $dir"
    rm -f "$dir/metrics.jsonl"
    $PY -m rhythm_flow.train.train_hbn --cache_dir "$HBN_CACHE" --seed "$seed" --save_dir "$dir" "$@"
}

for seed in "${SEEDS[@]}"; do
    train "$RUNS/hbn_rhythm_flow" "$seed"
    for variant in "${VARIANTS[@]}"; do
        train "$RUNS/hbn_$variant" "$seed" --variant "$variant"
    done
    if [[ ${ALL_VARIANTS:-0} == 1 ]]; then
        for k in 4 32; do
            train "$RUNS/hbn_k$k" "$seed" --spatial_rank "$k"
        done
    fi
done
