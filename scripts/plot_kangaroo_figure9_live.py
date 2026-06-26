from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


RUN_TEMPLATE = (
    "kangaroo_softmax_blender_logic_"
    "lr_0.00025_llr_0.00025_blr_0.00025_gamma_0.99_"
    "bentcoef_0.01_numenvs_512_steps_128__{seed}"
)


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) == 0:
        return values
    if len(values) < window:
        return np.cumsum(values) / np.arange(1, len(values) + 1)
    kernel = np.ones(window, dtype=np.float64) / window
    padded = np.pad(values, (window - 1, 0), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def load_returns(run_dir: Path) -> list[float]:
    log_path = run_dir / "checkpoints" / "training_log.pkl"
    if not log_path.exists():
        return []
    with log_path.open("rb") as f:
        training_log = pickle.load(f)
    episodic_returns = training_log[0]
    return list(episodic_returns)


def load_returns_from_log(log_path: Path) -> list[float]:
    if not log_path.exists():
        return []
    pattern = re.compile(
        r"episodic_game_return=([0-9.\-]+), episodic_return=([0-9.\-]+), episodic_length=(\d+)"
    )
    returns: list[float] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.search(line)
        if match:
            returns.append(float(match.group(2)))
    return returns


def make_status(records: dict[int, list[float]]) -> dict[str, object]:
    status = {
        "available_seeds": sorted(seed for seed, values in records.items() if values),
        "episodes_per_seed": {str(seed): len(values) for seed, values in records.items()},
        "latest_return_per_seed": {
            str(seed): (values[-1] if values else None) for seed, values in records.items()
        },
    }
    available = [values for values in records.values() if values]
    if available:
        min_len = min(len(values) for values in available)
        prefix = np.vstack([np.asarray(values[:min_len], dtype=np.float64) for values in available])
        status["mean_curve_length"] = int(min_len)
        status["latest_mean_return"] = float(prefix[:, -1].mean())
    else:
        status["mean_curve_length"] = 0
        status["latest_mean_return"] = None
    return status


def plot(records: dict[int, list[float]], output_png: Path, smooth_window: int) -> None:
    available = [(seed, values) for seed, values in records.items() if values]
    fig, ax = plt.subplots(figsize=(10, 6))

    if not available:
        ax.text(0.5, 0.5, "No training_log.pkl data yet", ha="center", va="center", fontsize=16)
        ax.set_axis_off()
    else:
        colors = {0: "#d62728", 1: "#1f77b4", 2: "#2ca02c"}
        for seed, values in available:
            y = np.asarray(values, dtype=np.float64)
            x = np.arange(1, len(y) + 1)
            smooth = rolling_mean(y, smooth_window)
            ax.plot(x, y, color=colors.get(seed, None), alpha=0.16, linewidth=1)
            ax.plot(
                x,
                smooth,
                color=colors.get(seed, None),
                linewidth=2,
                label=f"seed {seed} ({len(y)} eps)",
            )

        if len(available) >= 2:
            min_len = min(len(values) for _, values in available)
            if min_len > 0:
                stacked = np.vstack(
                    [np.asarray(values[:min_len], dtype=np.float64) for _, values in available]
                )
                mean_curve = stacked.mean(axis=0)
                std_curve = stacked.std(axis=0)
                x = np.arange(1, min_len + 1)
                smooth_mean = rolling_mean(mean_curve, smooth_window)
                smooth_std = rolling_mean(std_curve, smooth_window)
                ax.plot(x, smooth_mean, color="black", linewidth=2.5, label="mean")
                ax.fill_between(
                    x,
                    smooth_mean - smooth_std,
                    smooth_mean + smooth_std,
                    color="gray",
                    alpha=0.18,
                    label="mean ± std",
                )

        ax.set_title("BlendRL Kangaroo Live Curve (Figure 9 style)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Episodic Return")
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.text(
            0.01,
            0.01,
            f"smoothing window={smooth_window}",
            transform=ax.transAxes,
            fontsize=9,
            alpha=0.8,
        )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=Path("out/01_blendrl_training/runs"))
    parser.add_argument("--logs-dir", type=Path, default=Path("out/06_plots_and_controls/live_plots"))
    parser.add_argument(
        "--output-png",
        type=Path,
        default=Path("out/06_plots_and_controls/live_plots/kangaroo_figure9_live.png"),
    )
    parser.add_argument(
        "--status-json",
        type=Path,
        default=Path("out/06_plots_and_controls/live_plots/kangaroo_figure9_status.json"),
    )
    parser.add_argument("--smooth-window", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    records: dict[int, list[float]] = {}
    for seed in args.seeds:
        run_dir = args.runs_dir / RUN_TEMPLATE.format(seed=seed)
        records[seed] = load_returns(run_dir)
        if not records[seed]:
            records[seed] = load_returns_from_log(args.logs_dir / f"seed_{seed}.log")

    plot(records, args.output_png, args.smooth_window)
    status = make_status(records)
    args.status_json.parent.mkdir(parents=True, exist_ok=True)
    args.status_json.write_text(json.dumps(status, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
