#!/usr/bin/env bash
# Train SpatialNet-DOA. Run from anywhere:
#   bash train.sh
#   CUDA_VISIBLE_DEVICES=0,1 bash train.sh
#   INIT_FROM=runs/spatialnet_doa/checkpoint-1000 bash train.sh --bf16
# WandB is off unless you pass --report-to wandb.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

MANIFESTS_DIR="${MANIFESTS_DIR:-${ROOT}/data-bin/doa_synthetic/manifests}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/runs/spatialnet_doa}"
mkdir -p "${OUTPUT_DIR}"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  NPROC="$(awk -F',' '{print NF}' <<<"${CUDA_VISIBLE_DEVICES}")"
else
  NPROC="${NPROC:-1}"
fi

ARGS=(
  --manifests-dir "${MANIFESTS_DIR}"
  --output-dir "${OUTPUT_DIR}"
)
if [[ -n "${INIT_FROM:-}" ]]; then
  ARGS+=(--init-from "${INIT_FROM}")
fi

echo "manifests: ${MANIFESTS_DIR}"
echo "output:    ${OUTPUT_DIR}"
echo "nproc:     ${NPROC}"

if [[ "${NPROC}" -gt 1 ]]; then
  torchrun --standalone --nproc_per_node="${NPROC}" train.py "${ARGS[@]}" "$@"
else
  python train.py "${ARGS[@]}" "$@"
fi
