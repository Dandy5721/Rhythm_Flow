#!/usr/bin/env bash
# Held-out subjects (Fig. 2, linear EEG branch, regional variance explained).
#   scripts/eval_simultaneous_heldout.sh [cv] [loso] [temporal] [baselines] [neurobolt]   (default: all)
#   cv         latent EEG-swap test of the five-fold CV models (three seeds), within-run, task- and window-matched nulls
#   loso       latent EEG-swap test and RSA-ROI of the leave-one-subject-out models (RhythmFlow and sMRI only)
#   temporal   regional BOLD correlation of the CV models, and the regional variance explained (effect/regional_*)
#   baselines  EEG-free template, band-power ridge (regional), ridge as a linear EEG branch (latent)
#   neurobolt  NeuroBOLT trained on every fold with region- and scan-normalized targets (needs NEUROBOLT_ROOT)
# Reads the runs of scripts/train_heldout.sh and the kernels of scripts/train_anatomy.sh; writes
# $RESULTS/simultaneous/{cv,loso,baselines,effect}/. All models read the same decoded target series, cached in $TARGETS.
# Existing outputs are skipped. Summary: python -m rhythm_flow.eval.summary --results $RESULTS/simultaneous
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=${PYTHON:-python}
DATA=${SIMULT_DATA:?set SIMULT_DATA to the simultaneous data root (contains ds002336/, ds002336_aligned/, ...)}
RUNS=${RUNS:-runs}
KERNELS=${KERNELS:-kernels}
OUT=${RESULTS:-results}/simultaneous
TARGETS=${TARGETS:-$OUT/targets}
SEEDS=(2027 1 2)
DATASETS=(ds002336 ds002338)
PARTS=("${@:-cv loso temporal baselines neurobolt}")
declare -A N_LOSO=([ds002336]=10 [ds002338]=17)
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"

run() {  # run <output> <module> <arguments>
    local out=$1 module=$2
    shift 2
    [[ -f $out ]] && return 0
    echo "RhythmFlow: $out"
    mkdir -p "$(dirname "$out")"
    $PY -m "$module" "$@" --output "$out"
}

perm() {  # perm <output> <run dir> <split> [permutation arguments]
    local out=$1 dir=$2 split=$3
    shift 3
    run "$out" rhythm_flow.eval.permutation --run_dir "$dir" --data_root "$DATA" --split "$split" --eval_split test "$@"
}

for part in ${PARTS[@]}; do
    for ds in "${DATASETS[@]}"; do
        case $part in
        cv)
            for fold in 0 1 2 3 4; do
                for seed in "${SEEDS[@]}"; do
                    dir=$RUNS/cv/${ds}_fold${fold}_rhythm_flow/seed$seed
                    perm "$OUT/cv/perm/${ds}_fold${fold}_s$seed.json" "$dir" "splits/${ds}_cv_fold$fold.json"
                    perm "$OUT/cv/perm_window/${ds}_fold${fold}_s$seed.json" "$dir" "splits/${ds}_cv_fold$fold.json" \
                        --cross_match window
                done
            done ;;
        loso)
            for ((fold = 0; fold < N_LOSO[$ds]; fold++)); do
                split=splits/${ds}_loso_fold$fold.json
                perm "$OUT/loso/perm/${ds}_fold$fold.json" "$RUNS/loso/${ds}_fold${fold}_rhythm_flow/seed2027" "$split"
                for model in rhythm_flow smri_only; do
                    run "$OUT/loso/rsa/${ds}_fold${fold}_$model.json" rhythm_flow.eval.evaluate_simultaneous \
                        --run_dir "$RUNS/loso/${ds}_fold${fold}_$model/seed2027" --data_root "$DATA" --split "$split" \
                        --eval_split test --kernel "$KERNELS/${ds}_loso$fold.pt"
                done
            done ;;
        temporal)
            for fold in 0 1 2 3 4; do
                split=splits/${ds}_cv_fold$fold.json
                for model in rhythm_flow smri_only; do
                    seeds=("${SEEDS[@]}")
                    [[ $model == smri_only ]] && seeds=(2027)
                    for seed in "${seeds[@]}"; do
                        name=s$seed
                        [[ $model == smri_only ]] && name=smri_only
                        run "$OUT/cv/temporal/${ds}_fold${fold}_$name.json" rhythm_flow.eval.temporal \
                            --run_dir "$RUNS/cv/${ds}_fold${fold}_$model/seed$seed" --data_root "$DATA" \
                            --split "$split" --eval_split test --kernel "$KERNELS/${ds}_cv$fold.pt" \
                            --target_series_dir "$TARGETS"
                    done
                done
            done
            series=() reference=()
            for fold in 0 1 2 3 4; do
                series+=("$OUT/cv/temporal/${ds}_fold${fold}_s2027.series.npz")
                reference+=("$OUT/cv/temporal/${ds}_fold${fold}_smri_only.series.npz")
            done
            run "$OUT/effect/regional_$ds.json" rhythm_flow.eval.effect regional --series "${series[@]}" \
                --reference_series "${reference[@]}" ;;
        baselines)
            splits=()
            for fold in 0 1 2 3 4; do
                split=splits/${ds}_cv_fold$fold.json
                splits+=("$split")
                run "$OUT/baselines/ridge_${ds}_cv$fold.json" rhythm_flow.baselines.ridge regional --data_root "$DATA" \
                    --split "$split" --eval_split test --target_series_dir "$TARGETS"
                run "$OUT/baselines/ridge_latent_${ds}_cv$fold.npz" rhythm_flow.baselines.ridge latent \
                    --data_root "$DATA" --split "$split"
                perm "$OUT/cv/perm/${ds}_fold${fold}_linear_branch.json" \
                    "$RUNS/cv/${ds}_fold${fold}_rhythm_flow/seed2027" "$split" \
                    --linear_branch "$OUT/baselines/ridge_latent_${ds}_cv$fold.npz"
            done
            run "$OUT/baselines/template_$ds.json" rhythm_flow.baselines.template --data_root "$DATA" \
                --splits "${splits[@]}" --target_series_dir "$TARGETS" ;;
        neurobolt)
            : "${NEUROBOLT_ROOT:?set NEUROBOLT_ROOT to a clone of the official NeuroBOLT code}"
            for fold in 0 1 2 3 4; do
                split=splits/${ds}_cv_fold$fold.json
                for norm in region scan; do
                    dir=$RUNS/neurobolt/${ds}_cv${fold}_$norm
                    if [[ ! -f $dir/ckpt_final.pth ]]; then
                        echo "RhythmFlow: training NeuroBOLT $dir"
                        $PY -m rhythm_flow.baselines.neurobolt_simultaneous train --data_root "$DATA" --split "$split" \
                            --target_series_dir "$TARGETS" --target_norm "$norm" --output_dir "$dir"
                    fi
                    run "$OUT/baselines/neurobolt_${ds}_cv${fold}_$norm.json" rhythm_flow.baselines.neurobolt_simultaneous \
                        evaluate --data_root "$DATA" --split "$split" --eval_split test --target_series_dir "$TARGETS" \
                        --checkpoint "$dir/ckpt_final.pth"
                done
            done ;;
        *) echo "unknown part $part (cv, loso, temporal, baselines, neurobolt)" >&2; exit 1 ;;
        esac
    done
done
