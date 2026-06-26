#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "usage: $0 <seed> [num_envs] [mp_workers]" >&2
  exit 1
fi

SEED="$1"
NUM_ENVS="${2:-64}"
MP_WORKERS="${3:-16}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1

mkdir -p out/06_plots_and_controls/live_plots_mp
LOG_PATH="out/06_plots_and_controls/live_plots_mp/seed_${SEED}_envs_${NUM_ENVS}_workers_${MP_WORKERS}.log"

echo "===== START seed ${SEED} $(date '+%F %T') =====" >> "$LOG_PATH"

python -u train_blenderl_mp.py \
  --env-name kangaroo \
  --seed "$SEED" \
  --torch-deterministic \
  --cuda \
  --no-track \
  --total-timesteps 20000000 \
  --num-envs "$NUM_ENVS" \
  --num-steps 128 \
  --anneal-lr \
  --gamma 0.99 \
  --gae-lambda 0.95 \
  --num-minibatches 4 \
  --update-epochs 10 \
  --norm-adv \
  --clip-coef 0.1 \
  --clip-vloss \
  --ent-coef 0.01 \
  --vf-coef 0.5 \
  --max-grad-norm 0.5 \
  --algorithm blender \
  --blender-mode logic \
  --blend-function softmax \
  --actor-mode hybrid \
  --rules default \
  --save-steps 5000000 \
  --no-pretrained \
  --no-recover \
  --learning-rate 0.00025 \
  --logic-learning-rate 0.00025 \
  --blender-learning-rate 0.00025 \
  --blend-ent-coef 0.01 \
  --mp-num-workers "$MP_WORKERS" \
  --reasoner nsfr >> "$LOG_PATH" 2>&1

RC=$?
echo "===== END seed ${SEED} rc=${RC} $(date '+%F %T') =====" >> "$LOG_PATH"
exit "$RC"
