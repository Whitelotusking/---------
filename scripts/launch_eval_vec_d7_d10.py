#!/usr/bin/env python3
"""Launch six vectorized Kangaroo eval jobs: argmax/dist x baseline/d7/d10."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple


BASELINE_RUN = (
    "out/01_blendrl_training/runs/"
    "kangaroo_softmax_blender_logic_lr_0.00025_llr_0.00025_"
    "blr_0.00025_gamma_0.99_bentcoef_0.01_numenvs_256_steps_128__0"
)

WM_MID_RUN = (
    "out/02_world_model_training/world_model_runs/"
    "kangaroo_softmax_blender_logic_lr_0.00025_llr_0.00025_"
    "blr_0.00025_gamma_0.99_bentcoef_0.01_numenvs_256_steps_128__0_"
    "wm_fixed_ckpt_15000000_collect_1500000_envs_16_seed_0"
)

BASELINE_CKPT = 15000000
WM_MID_CKPT = 1001472


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--num-eval-envs", type=int, default=16)
    parser.add_argument("--mp-num-workers", type=int, default=8)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="out/03_evaluations_main/eval_vec_d7_d10")
    parser.add_argument("--run-prefix", default="vec100_env16_w8_planned")
    parser.add_argument("--decision-log-mode", choices=["none", "changed", "planned", "all"], default="planned")
    parser.add_argument("--progress-log-every-steps", type=int, default=1000)
    parser.add_argument("--max-steps-per-episode", type=int, default=108000)
    parser.add_argument("--python", default="./.venv/bin/python")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--stagger-seconds", type=float, default=2.0)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--stop-existing", action="store_true")
    return parser.parse_args()


def specs() -> List[Tuple[str, str]]:
    return [
        ("baseline", f"baseline|{BASELINE_RUN}|{BASELINE_CKPT}"),
        ("triggered_d7", f"wm_mid_triggered_d7|{WM_MID_RUN}|{WM_MID_CKPT}|triggered|7"),
        ("triggered_d10", f"wm_mid_triggered_d10|{WM_MID_RUN}|{WM_MID_CKPT}|triggered|10"),
    ]


def stop_existing() -> None:
    current_pid = os.getpid()
    stopped = []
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
        proc_args = [part.decode("utf-8", "replace") for part in cmdline if part]
        if "evaluate_world_model_compare_vec.py" not in proc_args:
            continue
        try:
            os.kill(pid, signal.SIGTERM)
            stopped.append(pid)
        except OSError:
            pass
    if stopped:
        print(f"Sent SIGTERM to existing vectorized eval processes: {stopped}")
        time.sleep(2.0)
    else:
        print("No existing vectorized eval processes found.")


def build_command(args: argparse.Namespace, action_mode: str, label: str, group: str) -> List[str]:
    alias = f"{args.run_prefix}_{action_mode}_{label}"
    deterministic = "true" if action_mode == "argmax" else "false"
    return [
        args.python,
        "-u",
        "evaluate_world_model_compare_vec.py",
        "--episodes",
        str(args.episodes),
        "--num-eval-envs",
        str(args.num_eval_envs),
        "--mp-num-workers",
        str(args.mp_num_workers),
        "--device",
        "cuda:0",
        "--seed",
        str(args.seed),
        "--run-alias",
        alias,
        "--action-mode",
        action_mode,
        "--deterministic",
        deterministic,
        "--max-steps-per-episode",
        str(args.max_steps_per_episode),
        "--progress-log-every-steps",
        str(args.progress_log_every_steps),
        "--decision-log-mode",
        args.decision_log_mode,
        "--output-dir",
        args.output_dir,
        "--group",
        group,
    ]


def launch(args: argparse.Namespace):
    output_dir = Path(args.output_dir)
    launch_logs = output_dir / "launch_logs"
    launch_logs.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["PYTHONPATH"] = "."
    jobs = []
    for action_mode in ("argmax", "dist"):
        for label, group in specs():
            alias = f"{args.run_prefix}_{action_mode}_{label}"
            cmd = build_command(args, action_mode, label, group)
            printable = " ".join(cmd)
            if args.dry_run:
                print(f"[dry-run] {alias}: CUDA_VISIBLE_DEVICES={args.gpu} {printable}")
                continue
            log_path = launch_logs / f"{alias}.log"
            pid_path = launch_logs / f"{alias}.pid"
            handle = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(
                cmd,
                stdout=handle,
                stderr=subprocess.STDOUT,
                cwd=Path.cwd(),
                env=env,
                text=True,
            )
            handle.close()
            pid_path.write_text(str(proc.pid), encoding="utf-8")
            print(f"launched {alias} pid={proc.pid} log={log_path}")
            jobs.append((alias, proc))
            time.sleep(args.stagger_seconds)
    return jobs


def wait(jobs, poll_seconds: float) -> int:
    remaining = dict(jobs)
    code = 0
    while remaining:
        for alias, proc in list(remaining.items()):
            ret = proc.poll()
            if ret is None:
                continue
            print(f"{alias} exited code={ret}")
            if ret != 0:
                code = ret
            remaining.pop(alias)
        if remaining:
            time.sleep(poll_seconds)
    return code


def main() -> int:
    args = parse_args()
    if args.stop_existing:
        stop_existing()
    jobs = launch(args)
    if args.dry_run:
        return 0
    if args.wait:
        return wait(jobs, args.poll_seconds)
    print("Vectorized eval launch complete. Monitor output_dir/launch_logs and latest_*_progress.json.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
