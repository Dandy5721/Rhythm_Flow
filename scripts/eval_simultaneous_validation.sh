#!/usr/bin/env bash
# Evaluations on the validation subjects of ds002336 and ds002338 (Table I, Fig. 3, effect size), three seeds each.
#   scripts/eval_simultaneous_validation.sh [table] [ablations] [lag] [confounds] [bands] [effect]   (default: all)
# Reads the runs of scripts/train_simultaneous.sh and the kernels of scripts/train_anatomy.sh; writes
# $RESULTS/simultaneous/{rsa,perm,perm_window,confounds,bands,effect}/. Existing outputs are skipped.
# confounds needs the regressors of scripts/prepare_simultaneous.sh, lag the aligned data of every lag.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=${PYTHON:-python}
DATA=${SIMULT_DATA:?set SIMULT_DATA to the simultaneous data root (contains ds002336/, ds002336_aligned/, ...)}
RUNS=${RUNS:-runs}
KERNELS=${KERNELS:-kernels}
OUT=${RESULTS:-results}/simultaneous
SEEDS=(2027 1 2)
DATASETS=(ds002336 ds002338)
PARTS=("${@:-table ablations lag confounds bands effect}")
declare -A LAGS=([ds002336]="0 1 2 4 5" [ds002338]="0 2 4 6 8 10")
declare -A BANDS=([below_1hz]="0 1" [1_4hz]="1 4" [below_4hz]="0 4" [above_4hz]="4 100" [above_1hz]="1 100")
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
    run "$out" rhythm_flow.eval.permutation --run_dir "$dir" --data_root "$DATA" --split "$split" "$@"
}

for part in ${PARTS[@]}; do
    for seed in "${SEEDS[@]}"; do
        for ds in "${DATASETS[@]}"; do
            split=splits/$ds.json
            main=$RUNS/${ds}_rhythm_flow/seed$seed
            case $part in
            table)  # Table I: RSA-ROI and the within-run, task-matched and window-matched nulls
                for model in rhythm_flow smri_only no_leeg conditional_flow multi; do
                    dir=$RUNS/${ds}_$model/seed$seed
                    kernel=$KERNELS/$ds.pt
                    if [[ $model == multi ]]; then
                        dir=$RUNS/multi_rhythm_flow/seed$seed
                        kernel=$KERNELS/multi.pt
                    fi
                    run "$OUT/rsa/${ds}_${model}_s$seed.json" rhythm_flow.eval.evaluate_simultaneous --run_dir "$dir" \
                        --data_root "$DATA" --split "$split" --kernel "$kernel"
                    [[ $model == smri_only ]] && continue
                    perm "$OUT/perm/${ds}_${model}_s$seed.json" "$dir" "$split"
                    perm "$OUT/perm_window/${ds}_${model}_s$seed.json" "$dir" "$split" --cross_match window
                done ;;
            ablations)  # Fig. 3a
                for name in kuramoto cnn transformer no_rhythm_gate no_zero_ref no_stopgrad no_encoder_coupling \
                            learnable_hrf k4 k24; do
                    perm "$OUT/perm/${ds}_${name}_s$seed.json" "$RUNS/${ds}_$name/seed$seed" "$split"
                done ;;
            lag)  # Fig. 3b, one model per lag (lag 3 is the main model)
                for lag in ${LAGS[$ds]}; do
                    perm "$OUT/perm/${ds}_lag${lag}_s$seed.json" "$RUNS/lag/${ds}_lag$lag/seed$seed" \
                        "splits/${ds}_lag$lag.json"
                done ;;
            confounds)  # Fig. 3c: the subject's own regressors, and those of another subject (not for FD)
                for set in fd motion6 cardiac global tcompcor; do
                    perm "$OUT/confounds/${ds}_${set}_own_s$seed.json" "$main" "$split" \
                        --target_confounds "$DATA/${ds}_aligned/confounds.pt" --confound_set "$set"
                    [[ $set == fd ]] && continue
                    perm "$OUT/confounds/${ds}_${set}_borrowed_s$seed.json" "$main" "$split" \
                        --target_confounds "$DATA/${ds}_aligned/confounds_borrowed.pt" --confound_set "$set"
                done ;;
            bands)  # Fig. 3d: one EEG band removed from every candidate EEG
                for band in "${!BANDS[@]}"; do
                    perm "$OUT/bands/${ds}_${band}_s$seed.json" "$main" "$split" --remove_band ${BANDS[$band]}
                done ;;
            effect)  # latent effect size of the EEG term; peak lag of the learnable HRF kernels
                run "$OUT/effect/${ds}_s$seed.json" rhythm_flow.eval.effect latent --run_dir "$main" \
                    --data_root "$DATA" --split "$split"
                run "$OUT/effect/hrf_$ds.json" rhythm_flow.eval.effect hrf \
                    --checkpoints "$RUNS/${ds}_learnable_hrf"/seed{2027,1,2}/ckpt_final.pth ;;
            *) echo "unknown part $part (table, ablations, lag, confounds, bands, effect)" >&2; exit 1 ;;
            esac
        done
    done
done
