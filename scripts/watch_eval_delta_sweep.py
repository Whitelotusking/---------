#!/usr/bin/env python3
"""Print a compact live table for delta-sweep evaluation jobs."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Optional


ORDER = [
    "baseline",
    "wm_mid_triggered_d0",
    "wm_mid_triggered_d3",
    "wm_mid_triggered_d5",
    "wm_mid_triggered_d7",
    "wm_mid_triggered_d10",
    "wm_mid_always_d0",
    "wm_mid_always_d3",
    "wm_mid_always_d5",
    "wm_mid_always_d7",
    "wm_mid_always_d10",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize delta-sweep progress files.")
    parser.add_argument("--output-dir", default="out/03_evaluations_main/eval_delta_sweep")
    parser.add_argument("--prefix", default="delta_sweep_100")
    return parser.parse_args()


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError:
        return None


def load_latest_return(run_dir: Optional[str]) -> str:
    if not run_dir:
        return "-"
    csv_path = Path(run_dir) / "all_groups_episodes.csv"
    if not csv_path.exists():
        return "-"
    try:
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except Exception:
        return "-"
    if not rows:
        return "-"
    return f"{float(rows[-1]['return']):.0f}"


def fmt_int(value: Any) -> str:
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return "-"


def fmt_float(value: Any) -> str:
    try:
        return f"{float(value):.0f}"
    except (TypeError, ValueError):
        return "-"


def label_from_alias(alias: str, prefix: str) -> str:
    trimmed = alias
    if trimmed.startswith(prefix + "_"):
        trimmed = trimmed[len(prefix) + 1 :]
    return trimmed


def strip_latest_progress_name(filename: str) -> str:
    prefix = "latest_"
    suffix = "_progress.json"
    if filename.startswith(prefix):
        filename = filename[len(prefix) :]
    if filename.endswith(suffix):
        filename = filename[: -len(suffix)]
    return filename


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    rows = []
    for progress_path in sorted(output_dir.glob(f"latest_{args.prefix}_*_progress.json")):
        alias = strip_latest_progress_name(progress_path.name)
        label = label_from_alias(alias, args.prefix)
        payload = load_json(progress_path) or {}
        run_txt = output_dir / f"latest_{alias}_run.txt"
        run_dir = run_txt.read_text(encoding="utf-8").strip() if run_txt.exists() else None
        status = payload.get("status", "running")
        completed = payload.get("completed_episodes_global", 0)
        total = payload.get("total_target_episodes", payload.get("episodes_per_group", "-"))
        rows.append(
            {
                "label": label,
                "status": status,
                "episode": f"{fmt_int(completed)}/{fmt_int(total)}",
                "cur_ep": fmt_int(payload.get("current_episode_index_in_group")),
                "step": fmt_int(payload.get("current_episode_steps")),
                "reward": fmt_float(payload.get("current_episode_reward")),
                "triggers": fmt_int(payload.get("current_episode_triggers")),
                "logic": fmt_int(payload.get("current_episode_logic_overrides")),
                "neural": fmt_int(payload.get("current_episode_neural_overrides")),
                "last_return": load_latest_return(run_dir),
                "elapsed_min": f"{float(payload.get('elapsed_seconds', 0.0)) / 60.0:.1f}",
            }
        )

    order_index = {label: idx for idx, label in enumerate(ORDER)}
    rows.sort(key=lambda row: order_index.get(row["label"], 999))

    print("Delta sweep live progress")
    print(f"output_dir={output_dir}")
    print(
        f"{'group':<24} {'status':<9} {'done':>7} {'ep':>4} {'step':>7} "
        f"{'reward':>8} {'trig':>7} {'logic':>7} {'neural':>7} {'last_ret':>9} {'min':>6}"
    )
    print("-" * 107)
    if not rows:
        print("No progress files found yet.")
        return 0
    for row in rows:
        print(
            f"{row['label']:<24} {row['status']:<9} {row['episode']:>7} "
            f"{row['cur_ep']:>4} {row['step']:>7} {row['reward']:>8} "
            f"{row['triggers']:>7} {row['logic']:>7} {row['neural']:>7} "
            f"{row['last_return']:>9} {row['elapsed_min']:>6}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
