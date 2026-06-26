#!/usr/bin/env python3
"""Launch the six raw-score comparison eval jobs without touching old evals."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple


BASELINE_SPEC = (
    "baseline|"
    "out/01_blendrl_training/runs/"
    "kangaroo_softmax_blender_logic_lr_0.00025_llr_0.00025_"
    "blr_0.00025_gamma_0.99_bentcoef_0.01_numenvs_256_steps_128__0|"
    "15000000"
)

WM_MID_RUN_PATH = (
    "out/02_world_model_training/world_model_runs/"
    "kangaroo_softmax_blender_logic_lr_0.00025_llr_0.00025_"
    "blr_0.00025_gamma_0.99_bentcoef_0.01_numenvs_256_steps_128__0_"
    "wm_fixed_ckpt_15000000_collect_1500000_envs_16_seed_0"
)

WM_MID_CHECKPOINT = 1001472


def format_delta(delta: float) -> str:
    if float(delta).is_integer():
        return str(int(delta))
    return str(delta).replace(".", "p")


def wm_spec(delta: float) -> str:
    label = f"wm_mid_triggered_d{format_delta(delta)}"
    return f"{label}|{WM_MID_RUN_PATH}|{WM_MID_CHECKPOINT}|triggered|{delta:g}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Launch 3 argmax-policy evals and 3 sampled-blend evals with raw "
            "Atari return recording enabled by evaluate_world_model_compare.py."
        )
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps-per-episode", type=int, default=108000)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        default="out/03_evaluations_main/eval_triggered_raw_score_compare",
    )
    parser.add_argument("--run-prefix", default="raw_score_100")
    parser.add_argument("--smoothing-window", type=int, default=10)
    parser.add_argument("--progress-log-every-steps", type=int, default=1000)
    parser.add_argument(
        "--decision-log-mode",
        choices=["none", "changed", "planned", "all"],
        default="planned",
    )
    parser.add_argument("--python", default="./.venv/bin/python")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--stagger-seconds", type=float, default=1.0)
    return parser.parse_args()


def build_specs() -> List[Tuple[str, str, str, str]]:
    return [
        ("argmax_baseline", "evaluate_world_model_compare.py", "true", BASELINE_SPEC),
        ("argmax_triggered_d7", "evaluate_world_model_compare.py", "true", wm_spec(7)),
        ("argmax_triggered_d10", "evaluate_world_model_compare.py", "true", wm_spec(10)),
        (
            "sample_baseline",
            "evaluate_world_model_compare_sample_override.py",
            "false",
            BASELINE_SPEC,
        ),
        (
            "sample_triggered_d7",
            "evaluate_world_model_compare_sample_override.py",
            "false",
            wm_spec(7),
        ),
        (
            "sample_triggered_d10",
            "evaluate_world_model_compare_sample_override.py",
            "false",
            wm_spec(10),
        ),
    ]


def build_command(
    args: argparse.Namespace,
    script_name: str,
    deterministic: str,
    alias: str,
    group_spec: str,
) -> List[str]:
    return [
        args.python,
        "-u",
        script_name,
        "--episodes",
        str(args.episodes),
        "--device",
        "cuda:0",
        "--seed",
        str(args.seed),
        "--deterministic",
        deterministic,
        "--max-steps-per-episode",
        str(args.max_steps_per_episode),
        "--smoothing-window",
        str(args.smoothing_window),
        "--progress-log-every-steps",
        str(args.progress_log_every_steps),
        "--output-dir",
        args.output_dir,
        "--run-alias",
        alias,
        "--group1",
        group_spec,
        "--group2",
        "",
        "--group3",
        "",
        "--force-world-model-argmax",
        "true",
        "--decision-log-mode",
        args.decision_log_mode,
    ]


def launch_jobs(args: argparse.Namespace) -> Dict[str, subprocess.Popen]:
    output_dir = Path(args.output_dir)
    logs_dir = output_dir / "launch_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["PYTHONPATH"] = "."

    specs = build_specs()
    print(f"Launching {len(specs)} raw-score eval jobs on physical GPU {args.gpu}.")
    processes: Dict[str, subprocess.Popen] = {}
    for label, script_name, deterministic, group_spec in specs:
        alias = f"{args.run_prefix}_{label}"
        command = build_command(
            args,
            script_name=script_name,
            deterministic=deterministic,
            alias=alias,
            group_spec=group_spec,
        )
        log_path = logs_dir / f"{alias}.log"
        pid_path = logs_dir / f"{alias}.pid"
        printable = " ".join(repr(part) if part == "" else part for part in command)
        if args.dry_run:
            print(f"[dry-run] {alias}: CUDA_VISIBLE_DEVICES={args.gpu} {printable}")
            continue
        log_handle = open(log_path, "ab", buffering=0)
        proc = subprocess.Popen(
            command,
            cwd=Path.cwd(),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        pid_path.write_text(f"{proc.pid}\n", encoding="utf-8")
        processes[alias] = proc
        print(f"Started {alias}: pid={proc.pid}, log={log_path}")
        if args.stagger_seconds > 0:
            time.sleep(args.stagger_seconds)
    return processes


def wait_for_jobs(processes: Dict[str, subprocess.Popen], poll_seconds: float) -> int:
    pending = dict(processes)
    failures: Dict[str, int] = {}
    while pending:
        for alias, proc in list(pending.items()):
            code = proc.poll()
            if code is None:
                continue
            print(f"Finished {alias}: returncode={code}")
            if code != 0:
                failures[alias] = code
            pending.pop(alias)
        if pending:
            print(f"Still running: {', '.join(sorted(pending))}")
            time.sleep(poll_seconds)
    if failures:
        print(f"Failures: {failures}")
        return 1
    return 0


def main() -> int:
    args = parse_args()
    processes = launch_jobs(args)
    if args.dry_run:
        return 0
    if args.wait:
        return wait_for_jobs(processes, args.poll_seconds)
    print("Launch complete.")
    print(
        "Watch with: ./.venv/bin/python scripts/watch_eval_delta_sweep.py "
        f"--output-dir {args.output_dir} --prefix {args.run_prefix}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
