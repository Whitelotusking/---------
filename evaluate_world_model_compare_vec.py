#!/usr/bin/env python3
"""Vectorized Kangaroo evaluation for BlendRL and world-model arbitration."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.distributions.categorical import Categorical

import evaluate_world_model_compare as base
from alt_runtime import MultiprocessKangarooEnv
from blendrl.agents.world_model_arbiter import (
    ARB_SOURCE_NAMES,
    BLEND_SOURCE,
    LOGIC_SOURCE,
    NEURAL_SOURCE,
)
from nudge.utils import load_model


OUT_PATH = Path(os.environ.get("BLENDRL_EVAL_OUT_PATH", "out/03_evaluations_main"))


@dataclass
class Args:
    env_name: str = "kangaroo"
    episodes: int = 100
    num_eval_envs: int = 16
    mp_num_workers: int = 8
    device: str = "cuda:0"
    seed: int = 0
    run_alias: str = "vec_latest"
    action_mode: str = "argmax"
    deterministic: bool = True
    max_steps_per_episode: int = 108000
    progress_log_every_steps: int = 1000
    decision_log_mode: str = "planned"
    decision_log_max_rows_per_group: int = 0
    output_dir: str = str(OUT_PATH / "eval_vec_d7_d10")
    world_model_planning_mode: str = "keep"
    world_model_delta: Optional[float] = None
    group: str = (
        "baseline|"
        "out/01_blendrl_training/runs/"
        "kangaroo_softmax_blender_logic_lr_0.00025_llr_0.00025_"
        "blr_0.00025_gamma_0.99_bentcoef_0.01_numenvs_256_steps_128__0|"
        "15000000"
    )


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
        description="Vectorized single-group BlendRL/world-model Kangaroo evaluation."
    )
    parser.add_argument("--env-name", default=defaults.env_name)
    parser.add_argument("--episodes", type=int, default=defaults.episodes)
    parser.add_argument("--num-eval-envs", type=int, default=defaults.num_eval_envs)
    parser.add_argument("--mp-num-workers", type=int, default=defaults.mp_num_workers)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--run-alias", default=defaults.run_alias)
    parser.add_argument("--action-mode", choices=["argmax", "dist"], default=defaults.action_mode)
    parser.add_argument("--deterministic", type=str2bool, default=defaults.deterministic)
    parser.add_argument("--max-steps-per-episode", type=int, default=defaults.max_steps_per_episode)
    parser.add_argument("--progress-log-every-steps", type=int, default=defaults.progress_log_every_steps)
    parser.add_argument(
        "--decision-log-mode",
        choices=["none", "changed", "planned", "all"],
        default=defaults.decision_log_mode,
    )
    parser.add_argument(
        "--decision-log-max-rows-per-group",
        type=int,
        default=defaults.decision_log_max_rows_per_group,
    )
    parser.add_argument("--output-dir", default=defaults.output_dir)
    parser.add_argument(
        "--world-model-planning-mode",
        choices=["keep", "triggered", "always_plan"],
        default=defaults.world_model_planning_mode,
    )
    parser.add_argument("--world-model-delta", type=float, default=defaults.world_model_delta)
    parser.add_argument("--group", default=defaults.group)
    return Args(**vars(parser.parse_args()))


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_device_tensor(value, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(value, device=device, dtype=torch.float32)


def tensor_list(value, length: int) -> List[Optional[float]]:
    if value is None:
        return [None] * length
    if isinstance(value, torch.Tensor):
        data = value.detach().cpu().numpy().tolist()
    else:
        data = value
    if not isinstance(data, list):
        data = [data] * length
    return data


def scalar_from_info(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().flatten()
        if value.numel() == 0:
            return None
        return float(value[0].item())
    if isinstance(value, np.ndarray):
        value = value.flatten()
        if value.size == 0:
            return None
        return float(value[0])
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        return scalar_from_info(value[0])
    try:
        return float(value)
    except Exception:
        return None


def int_from_info(value: Any) -> Optional[int]:
    scalar = scalar_from_info(value)
    return int(scalar) if scalar is not None else None


def episode_info_from(info: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(info, dict):
        return None
    if isinstance(info.get("episode"), dict):
        return info["episode"]
    final_info = info.get("final_info")
    if isinstance(final_info, dict) and isinstance(final_info.get("episode"), dict):
        return final_info["episode"]
    return None


def append_csv_row(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


class CsvRowWriter:
    def __init__(self, path: Path):
        self.path = path
        self.handle = None
        self.writer = None

    def write_row(self, row: Dict[str, Any]) -> None:
        if self.writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_header = not self.path.exists() or self.path.stat().st_size == 0
            self.handle = self.path.open("a", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.handle, fieldnames=list(row.keys()))
            if write_header:
                self.writer.writeheader()
        self.writer.writerow(row)
        self.handle.flush()

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None
            self.writer = None


def action_name(action_id: Optional[int]) -> Optional[str]:
    if action_id is None:
        return None
    if 0 <= int(action_id) < len(base.ATARI_ACTION_NAMES):
        return base.ATARI_ACTION_NAMES[int(action_id)]
    return str(action_id)


def source_name(source_id: Optional[int]) -> str:
    if source_id is None:
        return ARB_SOURCE_NAMES[BLEND_SOURCE]
    return ARB_SOURCE_NAMES.get(int(source_id), str(source_id))


def select_action(model, neural_state, logic_state, args: Args) -> torch.Tensor:
    if args.action_mode == "dist":
        with torch.no_grad():
            action_probs, _, source_ids = model._compute_final_action_probs(
                neural_state, logic_state
            )
            sampled_actions = Categorical(action_probs).sample()
            argmax_actions = action_probs.argmax(dim=1)
            if source_ids is None:
                return sampled_actions.detach()
            blend_mask = source_ids.eq(BLEND_SOURCE)
            return torch.where(blend_mask, sampled_actions, argmax_actions).detach()

    return base.select_action(
        model=model,
        neural_state=neural_state,
        logic_state=logic_state,
        deterministic=True,
        force_world_model_argmax=True,
    )


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def evaluate(args: Args) -> None:
    if args.env_name != "kangaroo":
        raise ValueError("Vectorized eval currently supports Kangaroo only.")
    set_all_seeds(args.seed)
    group = base.parse_group_spec(args.group)
    device = torch.device(args.device)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = Path(args.output_dir) / f"kangaroo_vec_{args.run_alias}_{timestamp}_pid{os.getpid()}"
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_prefix = Path(args.output_dir) / f"latest_{args.run_alias}"
    write_json(latest_prefix.with_name(latest_prefix.name + "_args.json"), asdict(args))

    print("=== Vectorized Evaluation Start ===", flush=True)
    print(f"output_dir={output_dir}", flush=True)
    print("args=" + json.dumps(asdict(args), ensure_ascii=False, sort_keys=True), flush=True)
    print(
        "group=" + json.dumps(group.__dict__, ensure_ascii=False, sort_keys=True),
        flush=True,
    )

    model = load_model(group.run_path, steps=group.checkpoint_step, device=device)
    model.eval()
    wm_eval_config = base.configure_world_model_for_eval(model, args, group)
    print(
        "world_model_eval_config="
        + json.dumps(wm_eval_config, ensure_ascii=False, sort_keys=True),
        flush=True,
    )

    env = MultiprocessKangarooEnv(
        mode="deictic",
        n_envs=args.num_eval_envs,
        seed=args.seed,
        num_workers=args.mp_num_workers,
    )

    episodes_csv = output_dir / "episodes.csv"
    decisions_csv = output_dir / "decisions.csv"
    decision_writer = CsvRowWriter(decisions_csv)
    decision_rows_written = 0
    completed = 0
    returns: List[float] = []
    lengths: List[int] = []
    logic_override_counts: List[int] = []
    neural_override_counts: List[int] = []
    trigger_counts: List[int] = []

    logic_state_np, neural_state_np = env.reset()
    logic_state = to_device_tensor(logic_state_np, device)
    neural_state = to_device_tensor(neural_state_np, device)
    n = args.num_eval_envs
    ep_return = np.zeros(n, dtype=np.float64)
    ep_length = np.zeros(n, dtype=np.int64)
    ep_logic_overrides = np.zeros(n, dtype=np.int64)
    ep_neural_overrides = np.zeros(n, dtype=np.int64)
    ep_triggers = np.zeros(n, dtype=np.int64)
    episode_ids = np.arange(1, n + 1, dtype=np.int64)
    next_episode_id = n + 1
    start_time = time.time()
    total_env_steps = 0

    progress_path = output_dir / "progress.json"
    latest_progress_path = latest_prefix.with_name(latest_prefix.name + "_progress.json")

    try:
        while completed < args.episodes:
            action = select_action(model, neural_state, logic_state, args)
            arbiter_stats = model.get_last_arbiter_stats() if hasattr(model, "get_last_arbiter_stats") else {}
            arbiter_stats = arbiter_stats or {}

            source_ids = arbiter_stats.get("source_ids")
            trigger_mask = arbiter_stats.get("trigger_mask")
            if source_ids is not None:
                source_np = source_ids.detach().cpu().numpy()
                ep_logic_overrides += (source_np == LOGIC_SOURCE).astype(np.int64)
                ep_neural_overrides += (source_np == NEURAL_SOURCE).astype(np.int64)
            else:
                source_np = np.full(n, BLEND_SOURCE, dtype=np.int64)
            if trigger_mask is not None:
                trigger_np = trigger_mask.detach().cpu().numpy().astype(bool)
                ep_triggers += trigger_np.astype(np.int64)
            else:
                trigger_np = np.zeros(n, dtype=bool)

            logic_scores = tensor_list(arbiter_stats.get("logic_scores"), n)
            neural_scores = tensor_list(arbiter_stats.get("neural_scores"), n)
            logic_actions = tensor_list(arbiter_stats.get("logic_actions"), n)
            neural_actions = tensor_list(arbiter_stats.get("neural_actions"), n)
            blended_actions = tensor_list(arbiter_stats.get("blended_actions"), n)
            selected_actions = tensor_list(arbiter_stats.get("selected_actions"), n)

            (
                next_logic_state_np,
                next_neural_state_np,
            ), reward, truncations, dones, infos = env.step(action.detach().cpu().numpy())
            reward = np.asarray(reward, dtype=np.float64)
            done_flags = np.logical_or(np.asarray(truncations), np.asarray(dones))
            ep_return += reward
            ep_length += 1
            total_env_steps += n

            actual_actions = action.detach().cpu().numpy().tolist()
            if args.decision_log_mode != "none":
                for env_idx in range(n):
                    planned = bool(trigger_np[env_idx])
                    selected = selected_actions[env_idx]
                    blended = blended_actions[env_idx]
                    changed = (
                        selected is not None
                        and blended is not None
                        and int(selected) != int(blended)
                    )
                    should_log = (
                        args.decision_log_mode == "all"
                        or (args.decision_log_mode == "planned" and planned)
                        or (args.decision_log_mode == "changed" and changed)
                    )
                    if not should_log:
                        continue
                    if (
                        args.decision_log_max_rows_per_group > 0
                        and decision_rows_written >= args.decision_log_max_rows_per_group
                    ):
                        continue
                    logic_score = logic_scores[env_idx]
                    neural_score = neural_scores[env_idx]
                    margin = None
                    if logic_score is not None and neural_score is not None:
                        margin = float(logic_score) - float(neural_score)
                    row = {
                        "group": group.label,
                        "action_mode": args.action_mode,
                        "episode_slot_id": int(episode_ids[env_idx]),
                        "env_index": env_idx,
                        "step": int(ep_length[env_idx]),
                        "global_env_steps": total_env_steps,
                        "planning_mode": group.world_model_planning_mode,
                        "delta": group.world_model_delta,
                        "planned": planned,
                        "source_id": int(source_np[env_idx]),
                        "source": source_name(int(source_np[env_idx])),
                        "logic_score": logic_score if planned else None,
                        "neural_score": neural_score if planned else None,
                        "score_margin_logic_minus_neural": margin,
                        "abs_score_margin": abs(margin) if margin is not None else None,
                        "logic_action": logic_actions[env_idx],
                        "logic_action_name": action_name(logic_actions[env_idx]),
                        "neural_action": neural_actions[env_idx],
                        "neural_action_name": action_name(neural_actions[env_idx]),
                        "blended_argmax_action": blended,
                        "blended_argmax_action_name": action_name(blended),
                        "selected_argmax_action": selected,
                        "selected_argmax_action_name": action_name(selected),
                        "actual_action": int(actual_actions[env_idx]),
                        "actual_action_name": action_name(int(actual_actions[env_idx])),
                        "wm_changed_blended_argmax": changed,
                        "reward": float(reward[env_idx]),
                        "episode_return_after_step": float(ep_return[env_idx]),
                    }
                    decision_writer.write_row(row)
                    decision_rows_written += 1

            for env_idx, done in enumerate(done_flags):
                forced_timeout = ep_length[env_idx] >= args.max_steps_per_episode
                if not done and not forced_timeout:
                    continue
                info_episode = episode_info_from(infos[env_idx] if env_idx < len(infos) else None)
                info_return = (
                    scalar_from_info(info_episode.get("r")) if info_episode is not None else None
                )
                info_length = (
                    int_from_info(info_episode.get("l")) if info_episode is not None else None
                )
                row = {
                    "group": group.label,
                    "action_mode": args.action_mode,
                    "run_path": group.run_path,
                    "checkpoint_step": group.checkpoint_step,
                    "episode": completed + 1,
                    "env_index": env_idx,
                    "episode_slot_id": int(episode_ids[env_idx]),
                    "return": info_return if info_return is not None else float(ep_return[env_idx]),
                    "processed_return": float(ep_return[env_idx]),
                    "length": info_length if info_length is not None else int(ep_length[env_idx]),
                    "logic_overrides": int(ep_logic_overrides[env_idx]),
                    "neural_overrides": int(ep_neural_overrides[env_idx]),
                    "trigger_count": int(ep_triggers[env_idx]),
                    "forced_timeout": bool(forced_timeout and not done),
                    "total_env_steps": total_env_steps,
                }
                append_csv_row(episodes_csv, row)
                returns.append(float(row["return"]))
                lengths.append(int(row["length"]))
                logic_override_counts.append(int(row["logic_overrides"]))
                neural_override_counts.append(int(row["neural_overrides"]))
                trigger_counts.append(int(row["trigger_count"]))
                completed += 1
                print(
                    f"[{args.run_alias}] episode={completed}/{args.episodes} "
                    f"env={env_idx} return={row['return']:.2f} "
                    f"processed_return={row['processed_return']:.2f} "
                    f"length={row['length']} triggers={row['trigger_count']} "
                    f"logic_overrides={row['logic_overrides']} "
                    f"neural_overrides={row['neural_overrides']}",
                    flush=True,
                )
                ep_return[env_idx] = 0.0
                ep_length[env_idx] = 0
                ep_logic_overrides[env_idx] = 0
                ep_neural_overrides[env_idx] = 0
                ep_triggers[env_idx] = 0
                episode_ids[env_idx] = next_episode_id
                next_episode_id += 1
                if completed >= args.episodes:
                    break

            logic_state = to_device_tensor(next_logic_state_np, device)
            neural_state = to_device_tensor(next_neural_state_np, device)

            if (
                args.progress_log_every_steps > 0
                and total_env_steps % (args.progress_log_every_steps * n) == 0
            ):
                payload = {
                    "output_dir": str(output_dir),
                    "run_alias": args.run_alias,
                    "group": group.label,
                    "action_mode": args.action_mode,
                    "completed_episodes": completed,
                    "target_episodes": args.episodes,
                    "num_eval_envs": n,
                    "total_env_steps": total_env_steps,
                    "elapsed_seconds": time.time() - start_time,
                    "mean_return": float(np.mean(returns)) if returns else None,
                    "last_return": returns[-1] if returns else None,
                }
                write_json(progress_path, payload)
                write_json(latest_progress_path, payload)

        summary = {
            "group": group.label,
            "action_mode": args.action_mode,
            "episodes": len(returns),
            "return_mean": float(np.mean(returns)) if returns else None,
            "return_std": float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0,
            "return_min": float(np.min(returns)) if returns else None,
            "return_max": float(np.max(returns)) if returns else None,
            "length_mean": float(np.mean(lengths)) if lengths else None,
            "logic_overrides_mean": float(np.mean(logic_override_counts)) if logic_override_counts else 0.0,
            "neural_overrides_mean": float(np.mean(neural_override_counts)) if neural_override_counts else 0.0,
            "trigger_count_mean": float(np.mean(trigger_counts)) if trigger_counts else 0.0,
            "elapsed_seconds": time.time() - start_time,
            "output_dir": str(output_dir),
            "episodes_csv": str(episodes_csv),
            "decisions_csv": str(decisions_csv),
        }
        append_csv_row(output_dir / "summary.csv", summary)
        write_json(output_dir / "manifest.json", {"args": asdict(args), "summary": summary})
        final_payload = {"status": "complete", **summary}
        write_json(progress_path, final_payload)
        write_json(latest_progress_path, final_payload)
        print("summary=" + json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)
    finally:
        decision_writer.close()
        env.close()


if __name__ == "__main__":
    evaluate(parse_args())
