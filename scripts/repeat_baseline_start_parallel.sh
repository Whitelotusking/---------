#!/usr/bin/env bash
set -euo pipefail

NUM_ENVS="${1:-64}"
TARGET_EPISODES="${2:-15000}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

source .venv/bin/activate

RESULT_DIR="repeat_baseline"
LOG_DIR="$RESULT_DIR/logs/numenvs_${NUM_ENVS}"
PID_DIR="$RESULT_DIR/pids/numenvs_${NUM_ENVS}"
PLOT_DIR="$RESULT_DIR/plots/numenvs_${NUM_ENVS}"
mkdir -p "$LOG_DIR" "$PID_DIR" "$PLOT_DIR" "$RESULT_DIR/out"

echo "$(date '+%F %T') starting repeat_baseline num_envs=${NUM_ENVS}, target_episodes=${TARGET_EPISODES}" | tee "$LOG_DIR/launcher_status.txt"

for seed in 0 1 2; do
  log_path="$LOG_DIR/seed_${seed}.log"
  pid_path="$PID_DIR/seed_${seed}.pid"
  : > "$log_path"
  echo "$(date '+%F %T') launching seed ${seed}" | tee -a "$LOG_DIR/launcher_status.txt"
  nohup env \
    CUDA_VISIBLE_DEVICES=0 \
    BLENDRL_OUT_PATH="$RESULT_DIR/out" \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    OMP_NUM_THREADS=1 \
    .venv/bin/python -u train_blenderl.py \
      --env-name kangaroo \
      --seed "$seed" \
      --torch-deterministic \
      --cuda \
      --no-track \
      --total-timesteps 200000000 \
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
      --reasoner nsfr > "$log_path" 2>&1 &
  echo "$!" > "$pid_path"
  sleep 5
done

nohup .venv/bin/python -u scripts/repeat_baseline_monitor.py \
  --num-envs "$NUM_ENVS" \
  --target-episodes "$TARGET_EPISODES" \
  --logs-dir "$LOG_DIR" \
  --pids-dir "$PID_DIR" \
  --plots-dir "$PLOT_DIR" \
  > "$LOG_DIR/monitor.log" 2>&1 &
echo "$!" > "$PID_DIR/monitor.pid"

echo "$(date '+%F %T') monitor pid $(cat "$PID_DIR/monitor.pid")" | tee -a "$LOG_DIR/launcher_status.txt"
