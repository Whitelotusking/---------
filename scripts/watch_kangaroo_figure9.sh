#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

source .venv/bin/activate

mkdir -p out/06_plots_and_controls/live_plots

while true; do
  python scripts/plot_kangaroo_figure9_live.py
  date '+%F %T' > out/06_plots_and_controls/live_plots/last_plot_update.txt
  sleep 120
done
