#!/usr/bin/env python3
"""Launch baseline plus triggered/always world-model delta sweeps in parallel."""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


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


def parse_deltas(text: str) -> List[float]:
    deltas: List[float] = []
    for item in text.split(","):
        item = item.strip()
        if item:
            deltas.append(float(item))
    if not deltas:
        raise argparse.ArgumentTypeError("At least one delta is required.")
    return deltas


def format_delta(delta: float) -> str:
    if float(delta).is_integer():
        return str(int(delta))
    return str(delta).replace(".", "p")


def build_group_specs(deltas: Sequence[float], include_baseline: bool) -> List[Tuple[str, str]]:
    specs: List[Tuple[str, str]] = []
    if include_baseline:
        specs.append(("baseline", BASELINE_SPEC))
    for planning_mode in ("triggered", "always_plan"):
        mode_label = "always" if planning_mode == "always_plan" else "triggered"
        for delta in deltas:
            delta_label = format_delta(delta)
            label = f"wm_mid_{mode_label}_d{delta_label}"
            spec = (
                f"{label}|{WM_MID_RUN_PATH}|{WM_MID_CHECKPOINT}|"
                f"{planning_mode}|{delta:g}"
            )
            specs.append((label, spec))
    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Launch 1 baseline plus triggered/always_plan world-model delta "
            "evaluation jobs in parallel."
        )
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps-per-episode", type=int, default=108000)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deltas", type=parse_deltas, default=parse_deltas("0,3,5,7,10"))
    parser.add_argument("--output-dir", default="out/03_evaluations_main/eval_delta_sweep")
    parser.add_argument("--run-prefix", default="delta_sweep")
    parser.add_argument("--smoothing-window", type=int, default=10)
    parser.add_argument("--progress-log-every-steps", type=int, default=1000)
    parser.add_argument("--decision-log-mode", choices=["none", "changed", "planned", "all"], default="planned")
    parser.add_argument("--deterministic", choices=["true", "false"], default="true")
    parser.add_argument("--force-world-model-argmax", choices=["true", "false"], default="true")
    parser.add_argument("--python", default="./.venv/bin/python")
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--stagger-seconds", type=float, default=1.0)
    parser.add_argument(
        "--stop-existing",
        action="store_true",
        help="Stop existing evaluate_world_model_compare.py processes before launching.",
    )
    return parser.parse_args()


def stop_existing_eval_processes() -> None:
    current_pid = os.getpid()
    stopped: List[int] = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == current_pid:
            continue
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\x00")
        except OSError:
            continue
        args = [part.decode("utf-8", "replace") for part in cmdline if part]
        if "evaluate_world_model_compare.py" not in args:
            continue
        os.kill(pid, signal.SIGTERM)
        stopped.append(pid)
    if not stopped:
        print("No existing evaluate_world_model_compare.py processes found.")
        return
    print(f"Sent SIGTERM to existing eval processes: {stopped}")
    time.sleep(2.0)
    for pid in stopped:
        if Path(f"/proc/{pid}").exists():
            print(f"Process {pid} still alive; sending SIGKILL.")
            os.kill(pid, signal.SIGKILL)


def build_command(args: argparse.Namespace, alias: str, group_spec: str) -> List[str]:
    return [
        args.python,
        "-u",
        "evaluate_world_model_compare.py",
        "--episodes",
        str(args.episodes),
        "--device",
        "cuda:0",
        "--seed",
        str(args.seed),
        "--deterministic",
        args.deterministic,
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
        args.force_world_model_argmax,
        "--decision-log-mode",
        args.decision_log_mode,
    ]


def launch_jobs(args: argparse.Namespace) -> Dict[str, subprocess.Popen]:
    output_dir = Path(args.output_dir)
    logs_dir = output_dir / "launch_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    specs = build_group_specs(args.deltas, include_baseline=not args.no_baseline)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["PYTHONPATH"] = "."

    print(f"Launching {len(specs)} jobs on physical GPU {args.gpu}.")
    processes: Dict[str, subprocess.Popen] = {}
    for label, group_spec in specs:
        alias = f"{args.run_prefix}_{label}"
        command = build_command(args, alias=alias, group_spec=group_spec)
        log_path = logs_dir / f"{alias}.log"
        pid_path = logs_dir / f"{alias}.pid"
        printable = " ".join(repr(part) if not part else part for part in command)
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
    if not processes:
        return 0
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
    if args.stop_existing:
        stop_existing_eval_processes()
    processes = launch_jobs(args)
    if args.dry_run:
        return 0
    if args.wait:
        return wait_for_jobs(processes, poll_seconds=args.poll_seconds)
    print("Launch complete. Use the files in output_dir/launch_logs and latest_*_progress.json to monitor.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
