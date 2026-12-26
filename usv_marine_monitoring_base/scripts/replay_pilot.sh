#!/usr/bin/env bash
# Reproduce only the paired dev diagnostics. Keep the output outside source.
set -euo pipefail
: "${1:?supply unpacked checkpoint directory}" "${2:?supply fresh output directory}"
assets=$(realpath "$1")
out=$(realpath -m "$2")
workers=${3:-2}
mkdir "$out"
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
actor="$assets/usv_foundation_v12/results/v12/main_training_attempt003/fusion_seed_41/checkpoints/validation_000700000.pt"
python scripts/diagnose_thesis.py --assets "$assets" --out "$out/paired" --workers "$workers"
collect_grid() {
    python scripts/collect_ch4_rollout_data.py --checkpoint "$actor" --split dev --states 240 \
        --sampling-design balanced-v1 --pi-count 2 --random-pi-count 0 --horizon 4 --workers "$workers" "$@"
}
collect_grid --out "$out/endpoints" --lambda-grid 0 1 --random-lambda-vectors 0
collect_grid --out "$out/interior" --lambda-grid .25 .75 --random-lambda-vectors 2
python scripts/verify_thesis_pilot.py --paired "$out/paired" --ch4 "$out/endpoints" \
    --interior "$out/interior" --out "$out/pilot.json"
