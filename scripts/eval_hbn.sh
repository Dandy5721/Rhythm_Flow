#!/usr/bin/env bash
# Table II and the HBN results of Sec. III-E.
#   scripts/eval_hbn.sh [rhythm_flow] [single_flow] [references] [table]      (default: all)
#   rhythm_flow   RhythmFlow, voxel static, no encoder coupling (three seeds each) and the EEG-input test
#   single_flow   single-flow generators, with the evaluation protocol of every run listed in SF_PROTOCOL
#   references    mean template, own window, ROI predictor, NeuroBOLT (needs NEUROBOLT_ROOT)
#   table         $RESULTS/hbn/table2.{json,md} from the manifest written here
# Reads the runs of scripts/train_hbn.sh and scripts/train_hbn_baselines.sh and the inputs of scripts/prepare_hbn.sh.
# Existing outputs are skipped.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=${PYTHON:-python}
HBN_CACHE=${HBN_CACHE:?set HBN_CACHE to the HBN latent cache}
RUNS=${RUNS:-runs}
KERNELS=${KERNELS:-kernels}
HBN_STATICS=${HBN_STATICS:-statics/hbn_training.pt}
OUT=${RESULTS:-results}/hbn
PARTS=("${@:-rhythm_flow single_flow references table}")
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"

# Single-flow evaluation protocol of the reported runs: seq = one sequential run, K = K shards. Shard k seeds its own
# stream (seed + 7919 k), so the protocol fixes each subject's Gaussian start.
declare -A SF_PROTOCOL=(
    [smri_only/2027]=seq [smri_only/1]=seq [smri_only/2]=seq
    [eeg_only/2027]=seq [eeg_only/1]=8 [eeg_only/2]=16
    [kuramoto/2027]=seq [kuramoto/1]=16 [kuramoto/2]=16
    [no_rhythm/2027]=seq [no_rhythm/1]=seq [no_rhythm/2]=16
    [no_kuramoto/2027]=seq [no_kuramoto/1]=seq [no_kuramoto/2]=seq
    [rspc/2027]=seq [rspc/1]=8 [rspc/2]=seq
)
SF_VARIANTS=(smri_only eeg_only kuramoto no_rhythm no_kuramoto rspc)

run() {  # run <output> <module> <arguments>
    local out=$1 module=$2
    shift 2
    [[ -f $out ]] && return 0
    echo "RhythmFlow: $out"
    mkdir -p "$(dirname "$out")"
    $PY -m "$module" "$@" --output "$out"
}

hbn() {  # hbn <output> <run dir> <evaluate_hbn arguments>
    local out=$1 dir=$2
    shift 2
    run "$out" rhythm_flow.eval.evaluate_hbn --run_dir "$dir" --cache_dir "$HBN_CACHE" "$@"
}

for part in ${PARTS[@]}; do
    case $part in
    rhythm_flow)
        ALIGNED=${HBN_ALIGNED_SMRI:?set HBN_ALIGNED_SMRI (scripts/prepare_hbn.sh aligned)}
        for seed in 0 1 2; do
            dir=$RUNS/hbn_rhythm_flow/seed$seed
            hbn "$OUT/rhythm_flow_seed$seed.json" "$dir" --kernel "$KERNELS/hbn_old.pt" --extra_metrics
            hbn "$OUT/rhythm_flow_temporal_seed$seed.json" "$dir" --kernel "$KERNELS/hbn_old_temporal.pt" \
                --conditions temporal_gen
            hbn "$OUT/voxel_static_seed$seed.json" "$dir" --kernel "$KERNELS/hbn_aligned.pt" \
                --aligned_smri_dir "$ALIGNED" --voxel_static "$HBN_STATICS"
            hbn "$OUT/voxel_static_temporal_seed$seed.json" "$dir" --kernel "$KERNELS/hbn_aligned_temporal.pt" \
                --aligned_smri_dir "$ALIGNED" --voxel_static "$HBN_STATICS" --voxel_seen --conditions temporal_gen
            hbn "$OUT/eeg_input_seed$seed.json" "$dir" --kernel "$KERNELS/hbn_old.pt" --conditions validation \
                --eeg_inputs correct cross zero
            dir=$RUNS/hbn_no_encoder_coupling/seed$seed
            hbn "$OUT/no_encoder_coupling_seed$seed.json" "$dir" --kernel "$KERNELS/hbn_old.pt"
            hbn "$OUT/no_encoder_coupling_temporal_seed$seed.json" "$dir" --kernel "$KERNELS/hbn_old_temporal.pt" \
                --conditions temporal_gen
        done ;;
    single_flow)
        for variant in "${SF_VARIANTS[@]}"; do
            for seed in 2027 1 2; do
                out=$OUT/single_flow_${variant}_seed$seed.json
                [[ -f $out ]] && continue
                dir=$RUNS/single_flow_$variant/seed$seed
                shards=${SF_PROTOCOL[$variant/$seed]}
                if [[ $shards == seq ]]; then
                    run "$out" rhythm_flow.eval.evaluate_single_flow --run_dir "$dir" --cache_dir "$HBN_CACHE"
                    continue
                fi
                parts=()
                for ((k = 0; k < shards; k++)); do
                    part_out=$OUT/single_flow_shards/${variant}_seed${seed}_${k}of$shards.json
                    run "$part_out" rhythm_flow.eval.evaluate_single_flow --run_dir "$dir" --cache_dir "$HBN_CACHE" \
                        --n_shards "$shards" --shard "$k"
                    parts+=("$part_out")
                done
                $PY -m rhythm_flow.eval.evaluate_single_flow --merge "${parts[@]}" --output "$out"
            done
        done ;;
    references)
        [[ -f $OUT/own_static.json ]] || $PY -m rhythm_flow.baselines.hbn_template --cache_dir "$HBN_CACHE" --output_dir "$OUT"
        ROI=${HBN_ROI_CACHE:?set HBN_ROI_CACHE (scripts/prepare_hbn.sh regions)}
        run "$OUT/roi_predictor.json" rhythm_flow.eval.evaluate_roi_predictor --run_dir "$RUNS/roi_predictor" \
            --cache_dir "$ROI"
        for seed in 12345 0 1; do
            [[ -f $OUT/neurobolt_seed$seed.json ]] && continue
            $PY -m rhythm_flow.baselines.neurobolt_hbn evaluate --cache_dir "$ROI" \
                --run_dir "$RUNS/neurobolt_hbn/seed$seed" --output "$OUT/neurobolt_seed$seed.json"
        done ;;
    table)
        sf_row() {  # sf_row <variant> <row name>
            printf '  {"name": "%s", "group": "Single-flow generators", "voxel": true, "seeds": [' "$2"
            printf '["single_flow_%s_seed2027.json"], ["single_flow_%s_seed1.json"], ["single_flow_%s_seed2.json"]]},\n' \
                "$1" "$1" "$1"
        }
        seeds() {  # seeds <prefix> [<second prefix>]: the per-seed file lists of RhythmFlow seeds 0 1 2
            local s sep=""
            for s in 0 1 2; do
                printf '%s["%s_seed%s.json"%s]' "$sep" "$1" "$s" "${2:+, \"$2_seed$s.json\"}"
                sep=", "
            done
        }
        {
            echo '{"rows": ['
            for v in smri_only eeg_only kuramoto no_rhythm no_kuramoto; do sf_row "$v" "$v"; done
            sf_row rspc RSPC
            echo '  {"name": "Mean template", "group": "Reference predictors", "voxel": true, "seeds": [["mean_template.json"]]},'
            echo '  {"name": "ROI predictor", "group": "Reference predictors", "seeds": [["roi_predictor.json"]]},'
            echo "  {\"name\": \"NeuroBOLT\", \"group\": \"Reference predictors\", \"seeds\": [[\"neurobolt_seed12345.json\"], [\"neurobolt_seed0.json\"], [\"neurobolt_seed1.json\"]]},"
            echo "  {\"name\": \"RhythmFlow (ours)\", \"group\": \"RhythmFlow\", \"voxel\": true, \"seeds\": [$(seeds rhythm_flow rhythm_flow_temporal)]},"
            echo "  {\"name\": \"+ aligned sMRI, voxel static\", \"group\": \"RhythmFlow\", \"voxel\": true, \"seeds\": [$(seeds voxel_static voxel_static_temporal)]},"
            echo "  {\"name\": \"no encoder coupling\", \"group\": \"RhythmFlow\", \"voxel\": true, \"seeds\": [$(seeds no_encoder_coupling no_encoder_coupling_temporal)]}"
            echo '],'
            echo ' "statistics": {"model": "RhythmFlow (ours)", "reference": "Mean template",'
            echo '                "voxel_static": "+ aligned sMRI, voxel static", "own_window": "own_window.json",'
            echo "                \"eeg_input\": [$(seeds eeg_input | tr -d '[]')]}}"
        } > "$OUT/table2_manifest.json"
        $PY -m rhythm_flow.eval.tables --manifest "$OUT/table2_manifest.json" --output "$OUT/table2" ;;
    *) echo "unknown part $part (rhythm_flow, single_flow, references, table)" >&2; exit 1 ;;
    esac
done
