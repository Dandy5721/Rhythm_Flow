#!/usr/bin/env bash
# Comparison models of Table II.
#   scripts/train_hbn_baselines.sh [single_flow] [roi_predictor] [neurobolt]      (default: all)
#   single_flow    six single-flow generators, seeds 2027 1 2, one GPU each -> $RUNS/single_flow_<variant>/seed<s>
#   roi_predictor  on two GPUs ($ROI_GPUS) -> $RUNS/roi_predictor
#   neurobolt      seeds 12345 0 1 (needs NEUROBOLT_ROOT) -> $RUNS/neurobolt_hbn/seed<s>
# Finished runs are skipped.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=${PYTHON:-python}
HBN_CACHE=${HBN_CACHE:?set HBN_CACHE to the HBN latent cache}
RUNS=${RUNS:-runs}
ROI_GPUS=${ROI_GPUS:-0,1}
PARTS=("${@:-single_flow roi_predictor neurobolt}")
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"

for part in ${PARTS[@]}; do
    case $part in
    single_flow)
        for variant in smri_only eeg_only kuramoto no_rhythm no_kuramoto rspc; do
            for seed in 2027 1 2; do
                dir=$RUNS/single_flow_$variant/seed$seed
                [[ -f $dir/ckpt_final.pth ]] && continue
                rm -f "$dir/metrics.jsonl"
                $PY -m rhythm_flow.train.train_single_flow --variant "$variant" --cache_dir "$HBN_CACHE" --seed "$seed" \
                    --save_dir "$dir"
            done
        done ;;
    roi_predictor)
        ROI=${HBN_ROI_CACHE:?set HBN_ROI_CACHE (scripts/prepare_hbn.sh regions)}
        [[ -f $RUNS/roi_predictor/ckpt_final.pth ]] || $PY -m rhythm_flow.train.train_roi_predictor --cache_dir "$ROI" \
            --output_dir "$RUNS/roi_predictor" --gpus "$ROI_GPUS" ;;
    neurobolt)
        ROI=${HBN_ROI_CACHE:?set HBN_ROI_CACHE (scripts/prepare_hbn.sh regions)}
        for seed in 12345 0 1; do
            [[ -f $RUNS/neurobolt_hbn/seed$seed/ckpt_final.pth ]] && continue
            $PY -m rhythm_flow.baselines.neurobolt_hbn train --cache_dir "$ROI" --seed "$seed" \
                --output_dir "$RUNS/neurobolt_hbn/seed$seed"
        done ;;
    *) echo "unknown part $part (single_flow, roi_predictor, neurobolt)" >&2; exit 1 ;;
    esac
done
