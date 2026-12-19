#!/usr/bin/env bash
# HBN inputs beyond the latent cache of the README.
#   scripts/prepare_hbn.sh [aligned] [statics] [regions]      (default: all)
#   aligned   T1 resampled into the functional grid ($HBN_ALIGNED_SMRI) and the aligned kernel with random effects
#   statics   voxel-space static images of the training subjects ($HBN_STATICS)
#   regions   region-level cache of the ROI predictor and NeuroBOLT ($HBN_ROI_CACHE)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=${PYTHON:-python}
HBN_CACHE=${HBN_CACHE:?set HBN_CACHE to the HBN latent cache}
KERNELS=${KERNELS:-kernels}
HBN_STATICS=${HBN_STATICS:-statics/hbn_training.pt}
PARTS=("${@:-aligned statics regions}")
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"

for part in ${PARTS[@]}; do
    case $part in
    aligned)
        ALIGNED=${HBN_ALIGNED_SMRI:?set HBN_ALIGNED_SMRI to the output directory of the aligned T1}
        $PY -m rhythm_flow.data.hbn_aligned_smri --eeg_root "${HBN_EEG:?set HBN_EEG}" --bids_root "${HBN_BIDS:?set HBN_BIDS}" \
            --sources splits/hbn_sources.json --out_dir "$ALIGNED"
        if [[ ! -f $KERNELS/hbn_aligned_temporal.pt ]]; then
            $PY -m rhythm_flow.train.fit_anatomy hbn --cache_dir "$HBN_CACHE" --features aligned \
                --aligned_smri_dir "$ALIGNED" --output "$KERNELS/hbn_aligned.pt" \
                --random_effects_output "$KERNELS/hbn_aligned_temporal.pt"
        fi ;;
    statics)
        [[ -f $HBN_STATICS ]] || $PY -m rhythm_flow.data.hbn_static --cache_dir "$HBN_CACHE" --output "$HBN_STATICS" ;;
    regions)
        ROI=${HBN_ROI_CACHE:?set HBN_ROI_CACHE to the output directory of the region-level cache}
        [[ -f $ROI/manifest.json ]] && continue
        $PY -m rhythm_flow.data.hbn_roi_cache --stage extract --cache_dir "$HBN_CACHE" --out_dir "$ROI"
        $PY -m rhythm_flow.data.hbn_roi_cache --stage finalize --cache_dir "$HBN_CACHE" --out_dir "$ROI" ;;
    *) echo "unknown part $part (aligned, statics, regions)" >&2; exit 1 ;;
    esac
done
