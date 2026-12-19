#!/usr/bin/env bash
# Fig. 2-4 of the paper. Fig. 2 and 3 read the summary of the simultaneous results; Fig. 4 reads the HBN results
# (scripts/hbn_*.sh) and decodes one example subject on the GPU (minutes).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=${PYTHON:-python}
HBN_CACHE=${HBN_CACHE:?set HBN_CACHE to the HBN latent cache}
RUNS=${RUNS:-runs}
RESULTS=${RESULTS:-results}
FIGS=${FIGS:-figures}
SUMMARY=${SUMMARY:-$RESULTS/simultaneous/summary.json}
HBN=$RESULTS/hbn
ANATOMY=${ANATOMY:-kernels/hbn_old.pt}
RF_SEEDS=(0 1 2)
BASELINE_SEEDS=(2027 1 2)
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$FIGS/data"

$PY -m rhythm_flow.figures.heldout --summary "$SUMMARY" --out "$FIGS/Fig_heldout"
$PY -m rhythm_flow.figures.mechanism --summary "$SUMMARY" --out "$FIGS/Fig_mechanism"

RF_JSON=()
for s in "${RF_SEEDS[@]}"; do RF_JSON+=("$HBN/rhythm_flow_seed$s.json"); done
BASELINE_JSON=()
for s in "${BASELINE_SEEDS[@]}"; do BASELINE_JSON+=("$HBN/single_flow_kuramoto_seed$s.json"); done

read -r SID INDEX < <($PY -m rhythm_flow.figures.generation_select --rf_json "${RF_JSON[@]}")
echo "example subject $SID, seed ${RF_SEEDS[$INDEX]}"
$PY -m rhythm_flow.figures.generation_data --sid "$SID" \
    --rf_checkpoint "$RUNS/hbn_rhythm_flow/seed${RF_SEEDS[$INDEX]}/ckpt_final.pth" --anatomy "$ANATOMY" \
    --baseline_checkpoint "$RUNS/single_flow_kuramoto/seed${BASELINE_SEEDS[0]}/ckpt_final.pth" \
    --cache_dir "$HBN_CACHE" --out_prefix "$FIGS/data/generation_$SID"
$PY -m rhythm_flow.figures.generation --data "$FIGS/data/generation_$SID" --sid "$SID" \
    --rf_json "${RF_JSON[@]}" --baseline_json "${BASELINE_JSON[@]}" --template_json "$HBN/mean_template.json" \
    --out "$FIGS/Fig_generation"
