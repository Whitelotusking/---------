import argparse
import csv
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.distributions.categorical import Categorical

from blendrl.agents.world_model_arbiter import (
    ARB_SOURCE_NAMES,
    BLEND_SOURCE,
    LOGIC_SOURCE,
    NEURAL_SOURCE,
)
from nudge.env import NudgeBaseEnv
from nudge.utils import load_model

OUT_PATH = Path(os.environ.get("BLENDRL_EVAL_OUT_PATH", "out/03_evaluations_main"))

ATARI_ACTION_NAMES = [
    "NOOP",
    "FIRE",
    "UP",
    "RIGHT",
    "LEFT",
    "DOWN",
    "UPRIGHT",
    "UPLEFT",
    "DOWNRIGHT",
    "DOWNLEFT",
    "UPFIRE",
    "RIGHTFIRE",
    "LEFTFIRE",
    "DOWNFIRE",
    "UPRIGHTFIRE",
    "UPLEFTFIRE",
    "DOWNRIGHTFIRE",
    "DOWNLEFTFIRE",
]


@dataclass
class GroupSpec:
    label: str
    run_path: str
    checkpoint_step: Optional[int]
    world_model_planning_mode: Optional[str] = None
    world_model_delta: Optional[float] = None


@dataclass
class Args:
    env_name: str = "kangaroo"
    episodes: int = 200
    device: str = "cuda:0"
    seed: int = 0
    run_alias: str = "latest"
    deterministic: bool = False
    max_steps_per_episode: int = 108000
    smoothing_window: int = 10
    progress_log_every_steps: int = 200
    render_oc_overlay: bool = False
    output_dir: str = str(OUT_PATH / "eval_compare")
    world_model_planning_mode: str = "keep"
    world_model_delta: Optional[float] = None
    force_world_model_argmax: bool = True
    decision_log_mode: str = "planned"
    decision_log_max_rows_per_group: int = 0
    group1: str = (
        "baseline|"
        "out/01_blendrl_training/runs/"
        "kangaroo_softmax_blender_logic_lr_0.00025_llr_0.00025_"
        "blr_0.00025_gamma_0.99_bentcoef_0.01_numenvs_256_steps_128__0|"
        "15000000"
    )
    group2: str = (
        "wm_mid|"
        "out/02_world_model_training/world_model_runs/"
        "kangaroo_softmax_blender_logic_lr_0.00025_llr_0.00025_"
        "blr_0.00025_gamma_0.99_bentcoef_0.01_numenvs_256_steps_128__0_"
        "wm_fixed_ckpt_15000000_collect_1500000_envs_16_seed_0|"
        "1001472"
    )
    group3: str = (
        "wm_final|"
        "out/02_world_model_training/world_model_runs/"
        "kangaroo_softmax_blender_logic_lr_0.00025_llr_0.00025_"
        "blr_0.00025_gamma_0.99_bentcoef_0.01_numenvs_256_steps_128__0_"
        "wm_fixed_ckpt_15000000_collect_1500000_envs_16_seed_0|"
        "1500000"
    )


def is_disabled_group(raw_spec: str) -> bool:
    return raw_spec.strip().lower() in {"", "none", "disable", "disabled"}


def str2bool(value) -> bool:
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"1", "true", "t", "yes", "y"}:
        return True
    if value in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_args() -> Args:
    defaults = Args()
    parser = argparse.ArgumentParser(
        description="Compare three BlendRL evaluation groups and plot smoothed returns."
    )
    parser.add_argument("--env-name", default=defaults.env_name)
    parser.add_argument("--episodes", type=int, default=defaults.episodes)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--run-alias", default=defaults.run_alias)
    parser.add_argument(
        "--deterministic",
        type=str2bool,
        default=defaults.deterministic,
    )
    parser.add_argument(
        "--max-steps-per-episode",
        type=int,
        default=defaults.max_steps_per_episode,
    )
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=defaults.smoothing_window,
    )
    parser.add_argument(
        "--progress-log-every-steps",
        type=int,
        default=defaults.progress_log_every_steps,
    )
    parser.add_argument(
        "--render-oc-overlay",
        type=str2bool,
        default=defaults.render_oc_overlay,
    )
    parser.add_argument("--output-dir", default=defaults.output_dir)
    parser.add_argument(
        "--world-model-planning-mode",
        choices=["keep", "triggered", "always_plan"],
        default=defaults.world_model_planning_mode,
        help="Override loaded world-model planning mode for evaluation.",
    )
    parser.add_argument(
        "--world-model-delta",
        type=float,
        default=defaults.world_model_delta,
        help="Override loaded world-model delta. Use 5 for the new always-plan test.",
    )
    parser.add_argument(
        "--force-world-model-argmax",
        type=str2bool,
        default=defaults.force_world_model_argmax,
        help=(
            "When a world-model arbiter is active, execute final_action_probs.argmax "
            "instead of sampling."
        ),
    )
    parser.add_argument(
        "--decision-log-mode",
        choices=["none", "changed", "planned", "all"],
        default=defaults.decision_log_mode,
        help="Which per-step decisions to write to decisions.csv.",
    )
    parser.add_argument(
        "--decision-log-max-rows-per-group",
        type=int,
        default=defaults.decision_log_max_rows_per_group,
        help="0 means unlimited decision rows per group.",
    )
    parser.add_argument("--group1", default=defaults.group1)
    parser.add_argument("--group2", default=defaults.group2)
    parser.add_argument("--group3", default=defaults.group3)
    namespace = parser.parse_args()
    return Args(
        env_name=namespace.env_name,
        episodes=namespace.episodes,
        device=namespace.device,
        seed=namespace.seed,
        run_alias=namespace.run_alias,
        deterministic=namespace.deterministic,
        max_steps_per_episode=namespace.max_steps_per_episode,
        smoothing_window=namespace.smoothing_window,
        progress_log_every_steps=namespace.progress_log_every_steps,
        render_oc_overlay=namespace.render_oc_overlay,
        output_dir=namespace.output_dir,
        world_model_planning_mode=namespace.world_model_planning_mode,
        world_model_delta=namespace.world_model_delta,
        force_world_model_argmax=namespace.force_world_model_argmax,
        decision_log_mode=namespace.decision_log_mode,
        decision_log_max_rows_per_group=namespace.decision_log_max_rows_per_group,
        group1=namespace.group1,
        group2=namespace.group2,
        group3=namespace.group3,
    )


def parse_group_spec(raw_spec: str) -> GroupSpec:
    if is_disabled_group(raw_spec):
        raise ValueError("Disabled groups should be filtered before parsing.")
    parts = [part.strip() for part in raw_spec.split("|")]
    if len(parts) not in {3, 5}:
        raise ValueError(
            "Each group spec must have the form "
            "'label|run_path|checkpoint_step' or "
            "'label|run_path|checkpoint_step|planning_mode|delta'."
        )
    label, run_path, checkpoint_text = parts[:3]
    checkpoint_step = None
    if checkpoint_text.lower() not in {"", "latest", "none"}:
        checkpoint_step = int(checkpoint_text)
    planning_mode = None
    delta = None
    if len(parts) == 5:
        planning_mode_text = parts[3].lower()
        if planning_mode_text not in {"", "keep", "none"}:
            if planning_mode_text not in {"triggered", "always_plan"}:
                raise ValueError(
                    "group planning_mode must be keep, triggered, or always_plan."
                )
            planning_mode = planning_mode_text
        delta_text = parts[4].lower()
        if delta_text not in {"", "keep", "none"}:
            delta = float(delta_text)
    return GroupSpec(
        label=label,
        run_path=run_path,
        checkpoint_step=checkpoint_step,
        world_model_planning_mode=planning_mode,
        world_model_delta=delta,
    )


def sanitize_label(label: str) -> str:
    cleaned = [
        ch if ch.isalnum() or ch in {"-", "_"} else "_"
        for ch in label.strip().lower()
    ]
    return "".join(cleaned).strip("_") or "group"


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tensor_to_python(value: Any):
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    return value


def action_name(action_id: Optional[int]) -> Optional[str]:
    if action_id is None:
        return None
    action_id = int(action_id)
    if 0 <= action_id < len(ATARI_ACTION_NAMES):
        return ATARI_ACTION_NAMES[action_id]
    return f"ACTION_{action_id}"


def stat_at(stats: Dict[str, Any], key: str, index: int = 0, default=None):
    value = stats.get(key)
    if value is None:
        return default
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return default
        if value.ndim == 0:
            value = value
        else:
            value = value[index]
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return default
        value = value[index]
        if isinstance(value, torch.Tensor):
            return tensor_to_python(value)
        return value
    return value


def bool_stat_at(stats: Dict[str, Any], key: str, index: int = 0) -> bool:
    return bool(stat_at(stats, key, index=index, default=False))


def source_name(source_id: Optional[int]) -> Optional[str]:
    if source_id is None:
        return None
    return ARB_SOURCE_NAMES.get(int(source_id), f"source_{source_id}")


def moving_average(values: List[float], window: int) -> np.ndarray:
    if len(values) == 0:
        return np.array([], dtype=np.float32)
    window = max(int(window), 1)
    smoothed = np.zeros(len(values), dtype=np.float32)
    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        smoothed[idx] = float(np.mean(values[start : idx + 1]))
    return smoothed


def select_action(
    model,
    neural_state,
    logic_state,
    deterministic: bool,
    force_world_model_argmax: bool,
) -> torch.Tensor:
    if hasattr(model, "_compute_final_action_probs"):
        with torch.no_grad():
            action_probs, _, _ = model._compute_final_action_probs(neural_state, logic_state)
            use_argmax = deterministic or (
                force_world_model_argmax
                and bool(getattr(model, "world_model_arbiter_active", False))
            )
            if use_argmax:
                action = action_probs.argmax(dim=1)
            else:
                action = Categorical(action_probs).sample()
        return action.detach()

    with torch.no_grad():
        action, _ = model.act(neural_state, logic_state)
    if not isinstance(action, torch.Tensor):
        action = torch.tensor(action)
    if action.ndim == 0:
        action = action.unsqueeze(0)
    return action.detach()


def configure_live_logging():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)


def log_line(message: str):
    print(message, flush=True)


def print_args_summary(args: Args, group_specs: List[GroupSpec], output_dir: Path):
    log_line("=== Evaluation Start ===")
    log_line(f"output_dir={output_dir}")
    log_line(
        "args="
        + json.dumps(asdict(args), ensure_ascii=False, sort_keys=True)
    )
    for group_idx, spec in enumerate(group_specs, start=1):
        log_line(
            f"group{group_idx}="
            + json.dumps(
                {
                    "label": spec.label,
                    "run_path": spec.run_path,
                    "checkpoint_step": spec.checkpoint_step,
                    "world_model_planning_mode": spec.world_model_planning_mode,
                    "world_model_delta": spec.world_model_delta,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )


def configure_world_model_for_eval(
    model, args: Args, spec: GroupSpec
) -> Dict[str, Any]:
    config = getattr(model, "world_model_arbiter_config", None)
    if config is None:
        return {"has_world_model_config": False}

    before = {
        "enabled": getattr(config, "enabled", None),
        "planning_mode": getattr(config, "planning_mode", "triggered"),
        "delta": getattr(config, "delta", None),
        "horizon": getattr(config, "horizon", None),
        "gamma": getattr(config, "gamma", None),
    }
    planning_mode = spec.world_model_planning_mode
    if planning_mode is None and args.world_model_planning_mode != "keep":
        planning_mode = args.world_model_planning_mode
    if planning_mode is not None:
        config.planning_mode = planning_mode

    delta = spec.world_model_delta
    if delta is None:
        delta = args.world_model_delta
    if delta is not None:
        config.delta = float(delta)

    if getattr(model, "world_model_arbiter", None) is not None:
        model.set_world_model_arbiter_active(getattr(config, "enabled", False))

    after = {
        "enabled": getattr(config, "enabled", None),
        "active": getattr(model, "world_model_arbiter_active", None),
        "planning_mode": getattr(config, "planning_mode", "triggered"),
        "delta": getattr(config, "delta", None),
        "horizon": getattr(config, "horizon", None),
        "gamma": getattr(config, "gamma", None),
    }
    return {"has_world_model_config": True, "before": before, "after": after}


def write_json(path: Path, payload: Dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def append_csv_row(csv_path: Path, row: Dict[str, Any]):
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


class CsvRowWriter:
    def __init__(self, csv_path: Path):
        self.csv_path = csv_path
        self.handle = None
        self.writer = None

    def write_row(self, row: Dict[str, Any]):
        if self.writer is None:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            write_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
            self.handle = open(self.csv_path, "a", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.handle, fieldnames=list(row.keys()))
            if write_header:
                self.writer.writeheader()
        self.writer.writerow(row)

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = None
            self.writer = None


def write_progress_snapshot(
    progress_payload: Dict[str, Any],
    progress_path: Path,
    latest_progress_path: Path,
):
    write_json(progress_path, progress_payload)
    write_json(latest_progress_path, progress_payload)


def build_progress_payload(
    args: Args,
    output_dir: Path,
    group_specs: List[GroupSpec],
    current_group_index: int,
    current_group_label: str,
    completed_episodes_global: int,
    current_episode_index: int,
    current_episode_steps: int,
    current_episode_reward: float,
    current_episode_logic_overrides: int,
    current_episode_neural_overrides: int,
    current_episode_triggers: int,
    elapsed_seconds: float,
) -> Dict[str, Any]:
    total_target_episodes = args.episodes * len(group_specs)
    return {
        "output_dir": str(output_dir),
        "env_name": args.env_name,
        "device": args.device,
        "seed": args.seed,
        "deterministic": args.deterministic,
        "episodes_per_group": args.episodes,
        "group_count": len(group_specs),
        "total_target_episodes": total_target_episodes,
        "completed_episodes_global": completed_episodes_global,
        "current_group_index": current_group_index,
        "current_group_label": current_group_label,
        "current_episode_index_in_group": current_episode_index,
        "current_episode_steps": current_episode_steps,
        "current_episode_reward": current_episode_reward,
        "current_episode_logic_overrides": current_episode_logic_overrides,
        "current_episode_neural_overrides": current_episode_neural_overrides,
        "current_episode_triggers": current_episode_triggers,
        "elapsed_seconds": elapsed_seconds,
        "groups": [
            {
                "label": spec.label,
                "run_path": spec.run_path,
                "checkpoint_step": spec.checkpoint_step,
                "world_model_planning_mode": spec.world_model_planning_mode,
                "world_model_delta": spec.world_model_delta,
            }
            for spec in group_specs
        ],
    }


def evaluate_group(
    spec: GroupSpec,
    args: Args,
    output_dir: Path,
    group_index: int,
    group_count: int,
    group_specs: List[GroupSpec],
    combined_csv_path: Path,
    combined_decision_csv_path: Path,
    progress_path: Path,
    latest_progress_path: Path,
    completed_episodes_global_start: int,
    run_start_time: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    set_all_seeds(args.seed)
    device = torch.device(args.device)
    log_line(
        f"=== Group Start {group_index}/{group_count} | label={spec.label} "
        f"| checkpoint_step={spec.checkpoint_step} ==="
    )
    model = load_model(spec.run_path, steps=spec.checkpoint_step, device=device)
    model.eval()
    wm_eval_config = configure_world_model_for_eval(model, args, spec)
    log_line(
        f"[{spec.label}] world_model_eval_config="
        + json.dumps(wm_eval_config, ensure_ascii=False, sort_keys=True)
    )

    env = NudgeBaseEnv.from_name(
        args.env_name,
        mode="deictic",
        seed=args.seed,
        render_oc_overlay=args.render_oc_overlay,
    )

    episode_rows: List[Dict[str, Any]] = []
    all_returns: List[float] = []
    all_lengths: List[int] = []
    all_logic_overrides: List[int] = []
    all_neural_overrides: List[int] = []
    all_trigger_counts: List[int] = []
    group_output_dir = output_dir / sanitize_label(spec.label)
    group_output_dir.mkdir(parents=True, exist_ok=True)
    group_csv_path = group_output_dir / "episodes.csv"
    group_decision_csv_path = group_output_dir / "decisions.csv"
    group_decision_writer = CsvRowWriter(group_decision_csv_path)
    combined_decision_writer = CsvRowWriter(combined_decision_csv_path)
    group_decision_rows_written = 0

    logic_state, neural_state = env.reset()
    logic_state = logic_state.to(device)
    neural_state = torch.as_tensor(neural_state, device=device)

    episode_idx = 0
    episode_reward_sum = 0.0
    episode_steps = 0
    episode_logic_overrides = 0
    episode_neural_overrides = 0
    episode_trigger_count = 0
    write_progress_snapshot(
        build_progress_payload(
            args=args,
            output_dir=output_dir,
            group_specs=group_specs,
            current_group_index=group_index,
            current_group_label=spec.label,
            completed_episodes_global=completed_episodes_global_start,
            current_episode_index=1,
            current_episode_steps=0,
            current_episode_reward=0.0,
            current_episode_logic_overrides=0,
            current_episode_neural_overrides=0,
            current_episode_triggers=0,
            elapsed_seconds=time.time() - run_start_time,
        ),
        progress_path=progress_path,
        latest_progress_path=latest_progress_path,
    )

    while episode_idx < args.episodes:
        action = select_action(
            model=model,
            neural_state=neural_state,
            logic_state=logic_state,
            deterministic=args.deterministic,
            force_world_model_argmax=args.force_world_model_argmax,
        )
        arbiter_stats = {}
        if hasattr(model, "get_last_arbiter_stats"):
            arbiter_stats = model.get_last_arbiter_stats() or {}
        source_ids = arbiter_stats.get("source_ids")
        trigger_mask = arbiter_stats.get("trigger_mask")
        if source_ids is not None:
            episode_logic_overrides += int((source_ids == LOGIC_SOURCE).sum().item())
            episode_neural_overrides += int((source_ids == NEURAL_SOURCE).sum().item())
        if trigger_mask is not None:
            episode_trigger_count += int(trigger_mask.sum().item())

        source_id = stat_at(arbiter_stats, "source_ids")
        logic_score = stat_at(arbiter_stats, "logic_scores")
        neural_score = stat_at(arbiter_stats, "neural_scores")
        logic_action = stat_at(arbiter_stats, "logic_actions")
        neural_action = stat_at(arbiter_stats, "neural_actions")
        blended_action = stat_at(arbiter_stats, "blended_actions")
        selected_action = stat_at(arbiter_stats, "selected_actions")
        logic_confidence = stat_at(arbiter_stats, "logic_confidence")
        neural_confidence = stat_at(arbiter_stats, "neural_confidence")
        blended_confidence = stat_at(arbiter_stats, "blended_confidence")
        blending_weights = stat_at(arbiter_stats, "blending_weights", default=None)
        candidate_actions_differ = bool_stat_at(
            arbiter_stats, "candidate_actions_differ"
        )
        planned_this_step = bool_stat_at(arbiter_stats, "trigger_mask")
        if source_id is None:
            source_id = BLEND_SOURCE
        wm_delta = None
        wm_planning_mode = None
        if hasattr(model, "world_model_arbiter_config"):
            wm_delta = getattr(model.world_model_arbiter_config, "delta", None)
            wm_planning_mode = getattr(
                model.world_model_arbiter_config, "planning_mode", None
            )
        score_margin = None
        abs_score_margin = None
        if logic_score is not None and neural_score is not None and planned_this_step:
            score_margin = float(logic_score) - float(neural_score)
            abs_score_margin = abs(score_margin)
        wm_changed_blended_argmax = (
            selected_action is not None
            and blended_action is not None
            and int(selected_action) != int(blended_action)
        )

        should_log_decision = False
        if args.decision_log_mode == "all":
            should_log_decision = True
        elif args.decision_log_mode == "planned":
            should_log_decision = planned_this_step
        elif args.decision_log_mode == "changed":
            should_log_decision = bool(wm_changed_blended_argmax)
        decision_row = None
        under_group_log_limit = (
            args.decision_log_max_rows_per_group <= 0
            or group_decision_rows_written < args.decision_log_max_rows_per_group
        )
        if should_log_decision and under_group_log_limit:
            w_neural = None
            w_logic = None
            if isinstance(blending_weights, list) and len(blending_weights) >= 2:
                w_neural = blending_weights[0]
                w_logic = blending_weights[1]
            actual_action = int(action.item()) if action.numel() == 1 else None
            decision_row = {
                "group": spec.label,
                "episode": episode_idx + 1,
                "step": episode_steps + 1,
                "planning_mode": wm_planning_mode,
                "delta": wm_delta,
                "planned": planned_this_step,
                "candidate_actions_differ": candidate_actions_differ,
                "source_id": int(source_id),
                "source": source_name(source_id),
                "logic_score": logic_score if planned_this_step else None,
                "neural_score": neural_score if planned_this_step else None,
                "score_margin_logic_minus_neural": score_margin,
                "abs_score_margin": abs_score_margin,
                "logic_action": logic_action,
                "logic_action_name": action_name(logic_action),
                "neural_action": neural_action,
                "neural_action_name": action_name(neural_action),
                "blended_argmax_action": blended_action,
                "blended_argmax_action_name": action_name(blended_action),
                "selected_argmax_action": selected_action,
                "selected_argmax_action_name": action_name(selected_action),
                "actual_action": actual_action,
                "actual_action_name": action_name(actual_action),
                "actual_equals_selected_argmax": (
                    actual_action is not None
                    and selected_action is not None
                    and int(actual_action) == int(selected_action)
                ),
                "wm_changed_blended_argmax": wm_changed_blended_argmax,
                "w_neural": w_neural,
                "w_logic": w_logic,
                "logic_confidence": logic_confidence,
                "neural_confidence": neural_confidence,
                "blended_confidence": blended_confidence,
            }

        (next_logic_state, next_neural_state), reward, done, terminated, infos = env.step(
            action
        )
        if decision_row is not None:
            decision_row.update(
                {
                    "reward": float(reward),
                    "done": bool(done),
                    "terminated": bool(terminated),
                    "episode_return_after_step": episode_reward_sum + float(reward),
                }
            )
            group_decision_writer.write_row(decision_row)
            combined_decision_writer.write_row(decision_row)
            group_decision_rows_written += 1
        episode_reward_sum += float(reward)
        episode_steps += 1

        logic_state = next_logic_state.to(device)
        neural_state = torch.as_tensor(next_neural_state, device=device)

        if (
            args.progress_log_every_steps > 0
            and episode_steps % args.progress_log_every_steps == 0
        ):
            completed_episodes_global = completed_episodes_global_start + episode_idx
            log_line(
                f"[{spec.label}] progress "
                f"group={group_index}/{group_count} "
                f"episode={episode_idx + 1}/{args.episodes} "
                f"global_episode={completed_episodes_global}/{args.episodes * group_count} "
                f"steps={episode_steps} "
                f"reward_so_far={episode_reward_sum:.2f} "
                f"logic_overrides={episode_logic_overrides} "
                f"neural_overrides={episode_neural_overrides} "
                f"triggers={episode_trigger_count}"
            )
            write_progress_snapshot(
                build_progress_payload(
                    args=args,
                    output_dir=output_dir,
                    group_specs=group_specs,
                    current_group_index=group_index,
                    current_group_label=spec.label,
                    completed_episodes_global=completed_episodes_global,
                    current_episode_index=episode_idx + 1,
                    current_episode_steps=episode_steps,
                    current_episode_reward=episode_reward_sum,
                    current_episode_logic_overrides=episode_logic_overrides,
                    current_episode_neural_overrides=episode_neural_overrides,
                    current_episode_triggers=episode_trigger_count,
                    elapsed_seconds=time.time() - run_start_time,
                ),
                progress_path=progress_path,
                latest_progress_path=latest_progress_path,
            )

        episode_finished = bool(done) or bool(terminated)
        forced_timeout = episode_steps >= args.max_steps_per_episode

        if episode_finished or forced_timeout:
            final_return = episode_reward_sum
            final_length = episode_steps
            final_info = infos.get("final_info") if isinstance(infos, dict) else None
            if isinstance(final_info, dict) and "episode" in final_info:
                episode_info = final_info["episode"]
                final_return = float(tensor_to_python(episode_info["r"][0]))
                final_length = int(tensor_to_python(episode_info["l"][0]))

            row = {
                "group": spec.label,
                "run_path": spec.run_path,
                "checkpoint_step": spec.checkpoint_step,
                "episode": episode_idx + 1,
                "return": final_return,
                "length": final_length,
                "logic_overrides": episode_logic_overrides,
                "neural_overrides": episode_neural_overrides,
                "trigger_count": episode_trigger_count,
                "source_mode": "world_model"
                if (episode_logic_overrides + episode_neural_overrides) > 0
                else ARB_SOURCE_NAMES[BLEND_SOURCE],
                "forced_timeout": forced_timeout,
            }
            episode_rows.append(row)
            all_returns.append(final_return)
            all_lengths.append(final_length)
            all_logic_overrides.append(episode_logic_overrides)
            all_neural_overrides.append(episode_neural_overrides)
            all_trigger_counts.append(episode_trigger_count)
            append_csv_row(group_csv_path, row)
            append_csv_row(combined_csv_path, row)
            completed_episodes_global = completed_episodes_global_start + episode_idx + 1

            log_line(
                f"[{spec.label}] episode={episode_idx + 1}/{args.episodes} "
                f"group={group_index}/{group_count} "
                f"global_episode={completed_episodes_global}/{args.episodes * group_count} "
                f"return={final_return:.2f} length={final_length} "
                f"logic_overrides={episode_logic_overrides} "
                f"neural_overrides={episode_neural_overrides} "
                f"triggers={episode_trigger_count}"
            )
            write_progress_snapshot(
                build_progress_payload(
                    args=args,
                    output_dir=output_dir,
                    group_specs=group_specs,
                    current_group_index=group_index,
                    current_group_label=spec.label,
                    completed_episodes_global=completed_episodes_global,
                    current_episode_index=min(episode_idx + 2, args.episodes),
                    current_episode_steps=0,
                    current_episode_reward=0.0,
                    current_episode_logic_overrides=0,
                    current_episode_neural_overrides=0,
                    current_episode_triggers=0,
                    elapsed_seconds=time.time() - run_start_time,
                ),
                progress_path=progress_path,
                latest_progress_path=latest_progress_path,
            )

            episode_idx += 1
            episode_reward_sum = 0.0
            episode_steps = 0
            episode_logic_overrides = 0
            episode_neural_overrides = 0
            episode_trigger_count = 0
            if episode_idx < args.episodes:
                if hasattr(env, "seed"):
                    env.seed = args.seed + episode_idx
                logic_state, neural_state = env.reset()
                logic_state = logic_state.to(device)
                neural_state = torch.as_tensor(neural_state, device=device)

    group_decision_writer.close()
    combined_decision_writer.close()
    env.close()

    summary = {
        "label": spec.label,
        "run_path": spec.run_path,
        "checkpoint_step": spec.checkpoint_step,
        "episodes": args.episodes,
        "deterministic": args.deterministic,
        "return_mean": float(np.mean(all_returns)),
        "return_std": float(np.std(all_returns)),
        "return_min": float(np.min(all_returns)),
        "return_max": float(np.max(all_returns)),
        "length_mean": float(np.mean(all_lengths)),
        "length_std": float(np.std(all_lengths)),
        "logic_overrides_total": int(np.sum(all_logic_overrides)),
        "logic_overrides_mean": float(np.mean(all_logic_overrides)),
        "logic_overrides_std": float(np.std(all_logic_overrides)),
        "neural_overrides_total": int(np.sum(all_neural_overrides)),
        "neural_overrides_mean": float(np.mean(all_neural_overrides)),
        "neural_overrides_std": float(np.std(all_neural_overrides)),
        "trigger_count_total": int(np.sum(all_trigger_counts)),
        "trigger_count_mean": float(np.mean(all_trigger_counts)),
        "trigger_count_std": float(np.std(all_trigger_counts)),
        "decision_csv_path": str(group_decision_csv_path),
        "decision_rows_written": group_decision_rows_written,
        "group_csv_path": str(group_csv_path),
    }
    write_json(group_output_dir / "summary.json", summary)
    log_line(
        f"=== Group Done {group_index}/{group_count} | label={spec.label} "
        f"| mean_return={summary['return_mean']:.2f} "
        f"| std_return={summary['return_std']:.2f} ==="
    )

    return summary, episode_rows


def save_combined_episode_csv(
    episode_rows: List[Dict[str, Any]],
    output_dir: Path,
):
    csv_path = output_dir / "all_groups_episodes.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(episode_rows[0].keys()))
        writer.writeheader()
        writer.writerows(episode_rows)
    return csv_path


def save_summary_csv(
    summaries: List[Dict[str, Any]],
    output_dir: Path,
):
    csv_path = output_dir / "summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    return csv_path


def plot_return_comparison(
    grouped_rows: Dict[str, List[Dict[str, Any]]],
    summaries: List[Dict[str, Any]],
    smoothing_window: int,
    output_dir: Path,
):
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, len(grouped_rows)))

    for color, summary in zip(colors, summaries):
        label = summary["label"]
        rows = grouped_rows[label]
        returns = [float(row["return"]) for row in rows]
        episodes = np.arange(1, len(returns) + 1)
        smoothed_returns = moving_average(returns, smoothing_window)

        ax.plot(
            episodes,
            returns,
            color=color,
            linewidth=1.0,
            alpha=0.18,
        )
        ax.plot(
            episodes,
            smoothed_returns,
            color=color,
            linewidth=2.4,
            label=(
                f"{label} | mean={summary['return_mean']:.1f} "
                f"std={summary['return_std']:.1f}"
            ),
        )

    ax.set_title(
        f"{summaries[0]['episodes']}-Episode Return Comparison "
        f"(moving average window={smoothing_window})"
    )
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend()
    fig.tight_layout()

    plot_path = output_dir / "return_comparison_smoothed.png"
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    return plot_path


def main():
    configure_live_logging()
    args = parse_args()
    raw_group_specs = [args.group1, args.group2, args.group3]
    group_specs = [
        parse_group_spec(raw_spec)
        for raw_spec in raw_group_specs
        if not is_disabled_group(raw_spec)
    ]
    if len(group_specs) == 0:
        raise ValueError("At least one enabled group must be provided.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    alias = sanitize_label(args.run_alias)
    output_dir = (
        Path(args.output_dir)
        / f"{args.env_name}_wm_compare_{alias}_{timestamp}_pid{os.getpid()}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    run_start_time = time.time()
    progress_path = output_dir / "progress.json"
    latest_progress_path = Path(args.output_dir) / f"latest_{alias}_progress.json"
    combined_csv_path = output_dir / "all_groups_episodes.csv"
    combined_decision_csv_path = output_dir / "all_groups_decisions.csv"

    write_json(output_dir / "args.json", asdict(args))
    write_json(Path(args.output_dir) / f"latest_{alias}_args.json", asdict(args))
    with open(Path(args.output_dir) / f"latest_{alias}_run.txt", "w", encoding="utf-8") as handle:
        handle.write(str(output_dir) + "\n")
    print_args_summary(args=args, group_specs=group_specs, output_dir=output_dir)

    summaries: List[Dict[str, Any]] = []
    episode_rows: List[Dict[str, Any]] = []
    grouped_rows: Dict[str, List[Dict[str, Any]]] = {}
    completed_episodes_global = 0

    for group_index, spec in enumerate(group_specs, start=1):
        summary, rows = evaluate_group(
            spec=spec,
            args=args,
            output_dir=output_dir,
            group_index=group_index,
            group_count=len(group_specs),
            group_specs=group_specs,
            combined_csv_path=combined_csv_path,
            combined_decision_csv_path=combined_decision_csv_path,
            progress_path=progress_path,
            latest_progress_path=latest_progress_path,
            completed_episodes_global_start=completed_episodes_global,
            run_start_time=run_start_time,
        )
        summaries.append(summary)
        episode_rows.extend(rows)
        grouped_rows[spec.label] = rows
        completed_episodes_global += len(rows)

    summary_csv_path = save_summary_csv(summaries, output_dir)
    plot_path = plot_return_comparison(
        grouped_rows=grouped_rows,
        summaries=summaries,
        smoothing_window=args.smoothing_window,
        output_dir=output_dir,
    )

    manifest = {
        "env_name": args.env_name,
        "episodes_per_group": args.episodes,
        "deterministic": args.deterministic,
        "smoothing_window": args.smoothing_window,
        "groups": summaries,
        "all_groups_csv": str(combined_csv_path),
        "all_groups_decision_csv": str(combined_decision_csv_path),
        "summary_csv": str(summary_csv_path),
        "plot_path": str(plot_path),
    }
    write_json(output_dir / "manifest.json", manifest)
    write_progress_snapshot(
        {
            "status": "complete",
            "output_dir": str(output_dir),
            "manifest_path": str(output_dir / "manifest.json"),
            "summary_csv": str(summary_csv_path),
            "plot_path": str(plot_path),
            "completed_episodes_global": completed_episodes_global,
            "total_target_episodes": args.episodes * len(group_specs),
            "elapsed_seconds": time.time() - run_start_time,
        },
        progress_path=progress_path,
        latest_progress_path=latest_progress_path,
    )

    log_line(f"Saved combined episode CSV to {combined_csv_path}")
    log_line(f"Saved combined decision CSV to {combined_decision_csv_path}")
    log_line(f"Saved summary CSV to {summary_csv_path}")
    log_line(f"Saved smoothed comparison plot to {plot_path}")


if __name__ == "__main__":
    main()
