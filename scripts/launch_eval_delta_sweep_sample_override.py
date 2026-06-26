#!/usr/bin/env python3
"""Launch delta sweeps for stochastic BlendRL plus deterministic WM overrides."""

import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import launch_eval_delta_sweep as base  # noqa: E402


SAMPLE_EVAL_SCRIPT = "evaluate_world_model_compare_sample_override.py"
BASE_BUILD_COMMAND = base.build_command


def build_command(args, alias: str, group_spec: str):
    args.deterministic = "false"
    command = BASE_BUILD_COMMAND(args, alias=alias, group_spec=group_spec)
    for idx, part in enumerate(command):
        if part == "evaluate_world_model_compare.py":
            command[idx] = SAMPLE_EVAL_SCRIPT
            break
    return command


def stop_existing_sample_processes() -> None:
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
        if SAMPLE_EVAL_SCRIPT not in proc_args:
            continue
        os.kill(pid, signal.SIGTERM)
        stopped.append(pid)
    if not stopped:
        print(f"No existing {SAMPLE_EVAL_SCRIPT} processes found.")
        return
    print(f"Sent SIGTERM to existing sample override eval processes: {stopped}")
    time.sleep(2.0)
    for pid in stopped:
        if Path(f"/proc/{pid}").exists():
            print(f"Process {pid} still alive; sending SIGKILL.")
            os.kill(pid, signal.SIGKILL)


def main() -> int:
    base.build_command = build_command
    base.stop_existing_eval_processes = stop_existing_sample_processes
    args = base.parse_args()
    if args.output_dir == "out/03_evaluations_main/eval_delta_sweep":
        args.output_dir = "out/03_evaluations_main/eval_delta_sweep_sample_override"
    if args.run_prefix == "delta_sweep":
        args.run_prefix = "delta_sample_100"
    args.deterministic = "false"
    if args.stop_existing:
        base.stop_existing_eval_processes()
    processes = base.launch_jobs(args)
    if args.dry_run:
        return 0
    if args.wait:
        return base.wait_for_jobs(processes, poll_seconds=args.poll_seconds)
    print(
        "Sample override launch complete. Monitor output_dir/launch_logs and "
        "latest_*_progress.json."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
