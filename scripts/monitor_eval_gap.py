import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List, Optional


def load_rows(csv_path: Path) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    if not csv_path.exists():
        return rows
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "episode": float(row["episode"]),
                    "return": float(row["return"]),
                    "length": float(row["length"]),
                    "logic_overrides": float(row["logic_overrides"]),
                    "neural_overrides": float(row["neural_overrides"]),
                    "trigger_count": float(row["trigger_count"]),
                }
            )
    return rows


def safe_mean(values: List[float]) -> Optional[float]:
    return mean(values) if values else None


def safe_std(values: List[float]) -> Optional[float]:
    if not values:
        return None
    if len(values) == 1:
        return 0.0
    return pstdev(values)


def corr(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 2 or len(ys) < 2 or len(xs) != len(ys):
        return None
    mx = mean(xs)
    my = mean(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0 or vy == 0:
        return None
    cov = sum((xs[i] - mx) * (ys[i] - my) for i in range(len(xs)))
    return cov / (vx ** 0.5 * vy ** 0.5)


def summarize_rows(rows: List[Dict[str, float]]) -> Dict[str, Optional[float]]:
    returns = [row["return"] for row in rows]
    lengths = [row["length"] for row in rows]
    trigger_counts = [row["trigger_count"] for row in rows]
    override_totals = [
        row["logic_overrides"] + row["neural_overrides"] for row in rows
    ]
    trigger_density = [
        trigger_counts[i] / max(lengths[i], 1.0) for i in range(len(rows))
    ]
    override_density = [
        override_totals[i] / max(lengths[i], 1.0) for i in range(len(rows))
    ]
    recent_returns = returns[-20:] if len(returns) >= 20 else returns
    short_returns = [row["return"] for row in rows if row["length"] <= 1500]
    long_returns = [row["return"] for row in rows if row["length"] >= 3000]

    return {
        "episodes_done": len(rows),
        "mean_return": safe_mean(returns),
        "std_return": safe_std(returns),
        "last20_mean_return": safe_mean(recent_returns),
        "max_return": max(returns) if returns else None,
        "min_return": min(returns) if returns else None,
        "mean_length": safe_mean(lengths),
        "mean_trigger_count": safe_mean(trigger_counts),
        "mean_override_total": safe_mean(override_totals),
        "mean_trigger_density": safe_mean(trigger_density),
        "mean_override_density": safe_mean(override_density),
        "return_mean_short_len_le_1500": safe_mean(short_returns),
        "return_mean_long_len_ge_3000": safe_mean(long_returns),
        "count_return_lt_100": sum(1 for row in rows if row["return"] < 100),
        "count_return_ge_800": sum(1 for row in rows if row["return"] >= 800),
        "corr_return_length": corr(returns, lengths),
        "corr_return_trigger_count": corr(returns, trigger_counts),
        "corr_return_override_total": corr(returns, override_totals),
        "corr_length_trigger_count": corr(lengths, trigger_counts),
    }


def prefix_compare(
    baseline_rows: List[Dict[str, float]],
    wm_rows: List[Dict[str, float]],
) -> Dict[str, Optional[float]]:
    n = min(len(baseline_rows), len(wm_rows))
    if n == 0:
        return {"episodes_compared": 0}

    base_slice = baseline_rows[:n]
    wm_slice = wm_rows[:n]

    base_returns = [row["return"] for row in base_slice]
    wm_returns = [row["return"] for row in wm_slice]
    base_lengths = [row["length"] for row in base_slice]
    wm_lengths = [row["length"] for row in wm_slice]
    wm_triggers = [row["trigger_count"] for row in wm_slice]
    wm_overrides = [
        row["logic_overrides"] + row["neural_overrides"] for row in wm_slice
    ]

    return {
        "episodes_compared": n,
        "baseline_mean_return": safe_mean(base_returns),
        "wm_mean_return": safe_mean(wm_returns),
        "return_gap": safe_mean(base_returns) - safe_mean(wm_returns),
        "baseline_mean_length": safe_mean(base_lengths),
        "wm_mean_length": safe_mean(wm_lengths),
        "length_gap": safe_mean(base_lengths) - safe_mean(wm_lengths),
        "wm_mean_trigger_count": safe_mean(wm_triggers),
        "wm_mean_override_total": safe_mean(wm_overrides),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Monitor evaluation gap between baseline and world-model runs."
    )
    parser.add_argument("--baseline-csv", required=True)
    parser.add_argument("--wm-mid-csv", required=True)
    parser.add_argument("--wm-final-csv", required=True)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    baseline_rows = load_rows(Path(args.baseline_csv))
    wm_mid_rows = load_rows(Path(args.wm_mid_csv))
    wm_final_rows = load_rows(Path(args.wm_final_csv))

    payload = {
        "baseline": summarize_rows(baseline_rows),
        "wm_mid": summarize_rows(wm_mid_rows),
        "wm_final": summarize_rows(wm_final_rows),
        "baseline_vs_wm_mid_prefix": prefix_compare(baseline_rows, wm_mid_rows),
        "baseline_vs_wm_final_prefix": prefix_compare(baseline_rows, wm_final_rows),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
