from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


EPISODE_RE = re.compile(
    r"global_step=(\d+), episodic_game_return=([0-9.\-]+), episodic_return=([0-9.\-]+), episodic_length=(\d+)"
)


def rolling_mean(values: np.ndarray, window: int = 100) -> np.ndarray:
    if len(values) == 0:
        return values
    if len(values) < window:
        return np.cumsum(values) / np.arange(1, len(values) + 1)
    kernel = np.ones(window, dtype=np.float64) / window
    padded = np.pad(values, (window - 1, 0), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def load_rows(path: Path) -> list[dict[str, float]]:
    if not path.exists():
        return []
    rows: list[dict[str, float]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = EPISODE_RE.search(line)
        if match:
            rows.append(
                {
                    "global_step": float(match.group(1)),
                    "processed_return": float(match.group(2)),
                    "raw_return": float(match.group(3)),
                    "length": float(match.group(4)),
                }
            )
    return rows


def plot_metric(
    records: dict[int, list[dict[str, float]]],
    metric: str,
    ylabel: str,
    title: str,
    output: Path,
) -> None:
    colors = {0: "#d62728", 1: "#1f77b4", 2: "#2ca02c"}
    fig, ax = plt.subplots(figsize=(10, 6))
    available = [(seed, rows) for seed, rows in records.items() if rows]
    for seed, rows in available:
        y = np.asarray([row[metric] for row in rows], dtype=np.float64)
        x = np.arange(1, len(y) + 1)
        ax.plot(x, y, color=colors.get(seed), alpha=0.12, linewidth=1)
        ax.plot(x, rolling_mean(y), color=colors.get(seed), linewidth=2.1, label=f"seed {seed} ({len(y)} eps)")
    if len(available) >= 2:
        min_len = min(len(rows) for _, rows in available)
        stack = np.vstack(
            [
                np.asarray([row[metric] for row in rows[:min_len]], dtype=np.float64)
                for _, rows in available
            ]
        )
        mean = stack.mean(axis=0)
        std = stack.std(axis=0)
        x = np.arange(1, min_len + 1)
        ax.plot(x, rolling_mean(mean), color="black", linewidth=2.5, label="mean")
        ax.fill_between(
            x,
            rolling_mean(mean - std),
            rolling_mean(mean + std),
            color="gray",
            alpha=0.18,
            label="mean +/- std",
        )
    ax.set_title(title)
    ax.set_xlabel("Episode")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.text(0.01, 0.01, "smoothing window=100", transform=ax.transAxes, fontsize=9, alpha=0.8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--base-dir", type=Path, default=Path("repeat_baseline"))
    args = parser.parse_args()

    logs_dir = args.base_dir / "logs" / f"numenvs_{args.num_envs}"
    plots_dir = args.base_dir / "plots" / f"numenvs_{args.num_envs}"
    records = {seed: load_rows(logs_dir / f"seed_{seed}.log") for seed in [0, 1, 2]}

    plot_metric(
        records,
        "raw_return",
        "Raw episodic return",
        f"Repeat Baseline Kangaroo Raw Return (num_envs={args.num_envs})",
        plots_dir / "raw_return_live.png",
    )
    plot_metric(
        records,
        "processed_return",
        "Processed episodic return (episodic_game_return)",
        f"Repeat Baseline Kangaroo Processed Return (num_envs={args.num_envs})",
        plots_dir / "processed_return_live.png",
    )

    summary = {}
    for seed, rows in records.items():
        raw = [row["raw_return"] for row in rows]
        processed = [row["processed_return"] for row in rows]
        summary[str(seed)] = {
            "episodes": len(rows),
            "latest_raw_return": raw[-1] if raw else None,
            "latest_processed_return": processed[-1] if processed else None,
            "last_100_mean_raw_return": float(np.mean(raw[-100:])) if raw else None,
            "last_100_mean_processed_return": float(np.mean(processed[-100:])) if processed else None,
            "max_raw_return": max(raw) if raw else None,
            "max_processed_return": max(processed) if processed else None,
        }
    (plots_dir / "plot_status.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
