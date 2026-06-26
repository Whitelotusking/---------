#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1

SEEDS=(0 1 2)
STATUS_DIR="out/06_plots_and_controls/live_plots"
mkdir -p "$STATUS_DIR"

RUN_STEM="kangaroo_softmax_blender_logic_lr_0.00025_llr_0.00025_blr_0.00025_gamma_0.99_bentcoef_0.01_numenvs_256_steps_128__"

wait_for_gpu0() {
  while true; do
    mapfile -t PIDS < <(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
    if [[ "${#PIDS[@]}" -eq 0 ]]; then
      echo "$(date '+%F %T') gpu0 is free" | tee -a "$STATUS_DIR/queue_status.txt"
      return 0
    fi
    echo "$(date '+%F %T') waiting for gpu0; active pids: ${PIDS[*]}" | tee -a "$STATUS_DIR/queue_status.txt"
    sleep 60
  done
}

run_seed() {
  local seed="$1"
  echo "$(date '+%F %T') seed ${seed} will start a fresh run" | tee -a "$STATUS_DIR/queue_status.txt"
  bash scripts/launch_kangaroo_seed.sh "$seed"
}

echo "$(date '+%F %T') queue launcher started" | tee "$STATUS_DIR/queue_status.txt"
for seed in "${SEEDS[@]}"; do
  wait_for_gpu0
  echo "$(date '+%F %T') launching seed ${seed}" | tee -a "$STATUS_DIR/queue_status.txt"
  run_seed "$seed"
  python scripts/plot_kangaroo_figure9_live.py || true
  echo "$(date '+%F %T') seed ${seed} finished" | tee -a "$STATUS_DIR/queue_status.txt"
done
echo "$(date '+%F %T') all seeds finished" | tee -a "$STATUS_DIR/queue_status.txt"
