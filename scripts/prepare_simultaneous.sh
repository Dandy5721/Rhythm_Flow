#!/usr/bin/env bash
# Data for the lag sweep and the confound regression of Fig. 3 (after the main caches of the README are built).
#   scripts/prepare_simultaneous.sh [lag] [confounds]      (default: both)
#   lag        aligned EEG windows at every lag of the sweep, in $SIMULT_DATA/<dataset>_aligned_hrf_lag<L>
#   confounds  motion (MCFLIRT, needs FSL), framewise displacement, cardiac (ECG), global signal and tCompCor
#              regressors of the main-lag windows, in $SIMULT_DATA/<dataset>_aligned/confounds{,_borrowed}.pt
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=${PYTHON:-python}
DATA=${SIMULT_DATA:?set SIMULT_DATA to the simultaneous data root (contains ds002336/, ds002336_aligned/, ...)}
RAW=${SIMULT_RAW:?set SIMULT_RAW to the directory with the OpenNeuro BIDS trees of ds002336 and ds002338}
PARTS=("${@:-lag confounds}")
declare -A LAGS=([ds002336]="0 1 2 4 5" [ds002338]="0 2 4 6 8 10")
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"

for part in ${PARTS[@]}; do
    for ds in ds002336 ds002338; do
        case $part in
        lag)
            for lag in ${LAGS[$ds]}; do
                echo "RhythmFlow: aligning $ds at a lag of $lag TR"
                $PY -m rhythm_flow.data.simultaneous_align --dataset "$ds" --raw_root "$RAW" --data_root "$DATA" \
                    --hrf_lag_tr "$lag"
            done ;;
        confounds)
            [[ -f $DATA/${ds}_aligned/confounds.pt ]] && continue
            echo "RhythmFlow: confounds of $ds"
            $PY -m rhythm_flow.data.simultaneous_confounds --dataset "$ds" --raw_root "$RAW" --data_root "$DATA" ;;
        *) echo "unknown part $part (lag, confounds)" >&2; exit 1 ;;
        esac
    done
done
