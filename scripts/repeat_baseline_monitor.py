from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path


EPISODE_RE = re.compile(
    r"global_step=(\d+), episodic_game_return=([0-9.\-]+), episodic_return=([0-9.\-]+), episodic_length=(\d+)"
)


def parse_log(path: Path) -> dict[str, object]:
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    rows = []
    for match in EPISODE_RE.finditer(text):
        rows.append(
            {
                "global_step": int(match.group(1)),
                "processed_return": float(match.group(2)),
                "raw_return": float(match.group(3)),
                "length": int(match.group(4)),
            }
        )
    latest = rows[-1] if rows else None
    return {
        "episodes": len(rows),
        "latest": latest,
        "oom": "OutOfMemoryError" in text or "CUDA out of memory" in text,
        "ended": "Traceback (most recent call last)" in text or "Error" in text,
    }


def read_pid(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except Exception:
        return None


def alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def stop_pid(pid: int | None) -> None:
    if pid is None:
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return


def refresh_plots(num_envs: int) -> None:
    subprocess.run(
        [
            ".venv/bin/python",
            "scripts/repeat_baseline_plot.py",
            "--num-envs",
            str(num_envs),
        ],
        check=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--target-episodes", type=int, default=15000)
    parser.add_argument("--logs-dir", type=Path, required=True)
    parser.add_argument("--pids-dir", type=Path, required=True)
    parser.add_argument("--plots-dir", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()

    status_path = args.plots_dir / "status.json"
    args.plots_dir.mkdir(parents=True, exist_ok=True)

    while True:
        status: dict[str, object] = {
            "num_envs": args.num_envs,
            "target_episodes": args.target_episodes,
            "updated_at": time.strftime("%F %T"),
            "seeds": {},
        }
        any_oom = False
        all_done = True

        for seed in [0, 1, 2]:
            pid = read_pid(args.pids_dir / f"seed_{seed}.pid")
            log_status = parse_log(args.logs_dir / f"seed_{seed}.log")
            is_alive = alive(pid)
            if is_alive:
                log_status["ended"] = False
            reached_target = int(log_status["episodes"]) >= args.target_episodes
            if reached_target and is_alive:
                stop_pid(pid)
                is_alive = False
            if log_status["oom"]:
                any_oom = True
            if is_alive and not reached_target:
                all_done = False
            status["seeds"][str(seed)] = {
                **log_status,
                "pid": pid,
                "alive": is_alive,
                "reached_target": reached_target,
            }

        status["any_oom"] = any_oom
        status["all_done"] = all_done
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        refresh_plots(args.num_envs)

        if any_oom:
            for seed in [0, 1, 2]:
                stop_pid(read_pid(args.pids_dir / f"seed_{seed}.pid"))
            status["stopped_reason"] = "oom"
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
            return

        if all_done:
            status["stopped_reason"] = "all_done_or_target_reached"
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
            return

        time.sleep(args.interval)


if __name__ == "__main__":
    main()
