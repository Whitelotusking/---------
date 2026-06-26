import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from ocatari.ram.kangaroo import MAX_ESSENTIAL_OBJECTS

from blendrl.agents.world_model_arbiter import (
    ARB_SOURCE_NAMES,
    BLEND_SOURCE,
    LOGIC_SOURCE,
    NEURAL_SOURCE,
)
from nudge.env import NudgeBaseEnv
from nudge.utils import load_model


ACTION_ID_TO_NAME = {
    0: "NOOP",
    1: "FIRE",
    2: "UP",
    3: "RIGHT",
    4: "LEFT",
    5: "DOWN",
    6: "UPRIGHT",
    7: "UPLEFT",
    8: "DOWNRIGHT",
    9: "DOWNLEFT",
    10: "UPFIRE",
    11: "RIGHTFIRE",
    12: "LEFTFIRE",
    13: "DOWNFIRE",
    14: "UPRIGHTFIRE",
    15: "UPLEFTFIRE",
    16: "DOWNRIGHTFIRE",
    17: "DOWNLEFTFIRE",
}


@dataclass
class Args:
    baseline_run_path: str
    baseline_checkpoint_step: int
    wm_run_path: str
    wm_checkpoint_step: int
    episodes: int = 8
    max_steps_per_episode: int = 10000
    seed_start: int = 0
    device: str = "cpu"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit where world-model arbitration changes actions and hurts survival."
    )
    parser.add_argument("--baseline-run-path", required=True)
    parser.add_argument("--baseline-checkpoint-step", required=True, type=int)
    parser.add_argument("--wm-run-path", required=True)
    parser.add_argument("--wm-checkpoint-step", required=True, type=int)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--max-steps-per-episode", type=int, default=10000)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    return parser


def parse_args() -> Args:
    namespace = build_arg_parser().parse_args()
    return Args(
        baseline_run_path=namespace.baseline_run_path,
        baseline_checkpoint_step=namespace.baseline_checkpoint_step,
        wm_run_path=namespace.wm_run_path,
        wm_checkpoint_step=namespace.wm_checkpoint_step,
        episodes=namespace.episodes,
        max_steps_per_episode=namespace.max_steps_per_episode,
        seed_start=namespace.seed_start,
        device=namespace.device,
    )


def load_eval_model(run_path: str, checkpoint_step: int, device: torch.device):
    model = load_model(run_path, steps=checkpoint_step, device=device)
    model.eval()
    return model


def deterministic_action(model, neural_state, logic_state):
    with torch.no_grad():
        action_probs, _, _ = model._compute_final_action_probs(neural_state, logic_state)
        action = action_probs.argmax(dim=1)
    stats = {}
    if hasattr(model, "get_last_arbiter_stats"):
        stats = model.get_last_arbiter_stats() or {}
    return action.detach(), stats


def object_schema() -> List[str]:
    labels: List[str] = []
    for category, max_count in MAX_ESSENTIAL_OBJECTS.items():
        for index in range(max_count):
            labels.append(f"{category}#{index}")
    return labels


SCHEMA = object_schema()


def visible_objects(logic_state: torch.Tensor) -> List[Dict[str, Any]]:
    state = logic_state.squeeze(0).detach().cpu()
    rows: List[Dict[str, Any]] = []
    for idx, label in enumerate(SCHEMA):
        visible = int(state[idx, 0].item())
        if visible != 1:
            continue
        rows.append(
            {
                "label": label,
                "category": label.split("#")[0],
                "x": float(state[idx, 1].item()),
                "y": float(state[idx, 2].item()),
                "orientation": float(state[idx, 3].item()),
            }
        )
    return rows


def nearest_object(
    player: Dict[str, Any],
    objects: List[Dict[str, Any]],
    category: str,
) -> Optional[Dict[str, Any]]:
    candidates = [obj for obj in objects if obj["category"] == category]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda obj: abs(obj["x"] - player["x"]) + abs(obj["y"] - player["y"]),
    )


def summarize_state(logic_state: torch.Tensor) -> Dict[str, Any]:
    objects = visible_objects(logic_state)
    player = next((obj for obj in objects if obj["category"] == "Player"), None)
    if player is None:
        return {"player": None, "objects_visible": len(objects)}

    summary = {
        "player": player,
        "objects_visible": len(objects),
        "nearest_monkey": nearest_object(player, objects, "Monkey"),
        "nearest_falling_coconut": nearest_object(player, objects, "FallingCoconut"),
        "nearest_thrown_coconut": nearest_object(player, objects, "ThrownCoconut"),
        "nearest_ladder": nearest_object(player, objects, "Ladder"),
        "nearest_fruit": nearest_object(player, objects, "Fruit"),
        "nearest_bell": nearest_object(player, objects, "Bell"),
    }
    return summary


def action_name(action_tensor: torch.Tensor) -> str:
    action_id = int(action_tensor.squeeze().item())
    return ACTION_ID_TO_NAME.get(action_id, str(action_id))


def scalar_from_stats(stats: Dict[str, Any], key: str) -> Optional[float]:
    value = stats.get(key)
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        flat = value.reshape(-1)
        if flat.numel() == 0:
            return None
        return float(flat[0].item())
    return float(value)


def action_from_stats(stats: Dict[str, Any], key: str) -> Optional[str]:
    value = stats.get(key)
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        flat = value.reshape(-1)
        if flat.numel() == 0:
            return None
        return ACTION_ID_TO_NAME.get(int(flat[0].item()), str(int(flat[0].item())))
    return None


def source_from_stats(stats: Dict[str, Any]) -> str:
    value = stats.get("source_ids")
    if value is None:
        return ARB_SOURCE_NAMES[BLEND_SOURCE]
    if isinstance(value, torch.Tensor):
        flat = value.reshape(-1)
        if flat.numel() == 0:
            return ARB_SOURCE_NAMES[BLEND_SOURCE]
        return ARB_SOURCE_NAMES.get(int(flat[0].item()), "unknown")
    return ARB_SOURCE_NAMES.get(int(value), "unknown")


def step_env(env, action: torch.Tensor):
    (next_logic_state, next_neural_state), reward, done, terminated, infos = env.step(action)
    next_logic_state = next_logic_state
    next_neural_state = torch.as_tensor(next_neural_state)
    finished = bool(done) or bool(terminated)
    return next_logic_state, next_neural_state, float(reward), finished, infos


def run_episode_audit(
    baseline_model,
    wm_model,
    seed: int,
    max_steps_per_episode: int,
    device: torch.device,
) -> Dict[str, Any]:
    baseline_env = NudgeBaseEnv.from_name("kangaroo", mode="deictic", seed=seed, render_oc_overlay=False)
    wm_env = NudgeBaseEnv.from_name("kangaroo", mode="deictic", seed=seed, render_oc_overlay=False)

    baseline_logic, baseline_neural = baseline_env.reset()
    wm_logic, wm_neural = wm_env.reset()
    baseline_logic = baseline_logic.to(device)
    baseline_neural = torch.as_tensor(baseline_neural, device=device)
    wm_logic = wm_logic.to(device)
    wm_neural = torch.as_tensor(wm_neural, device=device)

    divergence: Optional[Dict[str, Any]] = None
    baseline_return = 0.0
    wm_return = 0.0
    baseline_length = 0
    wm_length = 0
    baseline_done = False
    wm_done = False
    baseline_action_time = 0.0
    wm_action_time = 0.0
    baseline_action_calls = 0
    wm_action_calls = 0

    while (not baseline_done or not wm_done) and max(baseline_length, wm_length) < max_steps_per_episode:
        if not baseline_done:
            t0 = time.perf_counter()
            baseline_action, baseline_stats = deterministic_action(
                baseline_model, baseline_neural, baseline_logic
            )
            baseline_action_time += time.perf_counter() - t0
            baseline_action_calls += 1
        else:
            baseline_action = torch.tensor([0], device=device)
            baseline_stats = {}

        if not wm_done:
            t0 = time.perf_counter()
            wm_action, wm_stats = deterministic_action(wm_model, wm_neural, wm_logic)
            wm_action_time += time.perf_counter() - t0
            wm_action_calls += 1
        else:
            wm_action = torch.tensor([0], device=device)
            wm_stats = {}

        if divergence is None and (not baseline_done) and (not wm_done):
            wm_source = source_from_stats(wm_stats)
            if wm_source != ARB_SOURCE_NAMES[BLEND_SOURCE] and int(baseline_action.item()) != int(wm_action.item()):
                divergence = {
                    "seed": seed,
                    "divergence_step": baseline_length,
                    "baseline_action": action_name(baseline_action),
                    "wm_final_action": action_name(wm_action),
                    "wm_source": wm_source,
                    "wm_logic_action": action_from_stats(wm_stats, "logic_actions"),
                    "wm_neural_action": action_from_stats(wm_stats, "neural_actions"),
                    "wm_logic_score": scalar_from_stats(wm_stats, "logic_scores"),
                    "wm_neural_score": scalar_from_stats(wm_stats, "neural_scores"),
                    "wm_logic_confidence": scalar_from_stats(wm_stats, "logic_confidence"),
                    "state_summary": summarize_state(wm_logic),
                    "baseline_return_before_divergence": baseline_return,
                    "wm_return_before_divergence": wm_return,
                }

        if not baseline_done:
            baseline_logic, baseline_neural, reward, baseline_done, _ = step_env(
                baseline_env, baseline_action
            )
            baseline_logic = baseline_logic.to(device)
            baseline_neural = baseline_neural.to(device)
            baseline_return += reward
            baseline_length += 1

        if not wm_done:
            wm_logic, wm_neural, reward, wm_done, _ = step_env(wm_env, wm_action)
            wm_logic = wm_logic.to(device)
            wm_neural = wm_neural.to(device)
            wm_return += reward
            wm_length += 1

    baseline_env.close()
    wm_env.close()

    payload = {
        "seed": seed,
        "baseline_return": baseline_return,
        "wm_return": wm_return,
        "baseline_length": baseline_length,
        "wm_length": wm_length,
        "return_gap_baseline_minus_wm": baseline_return - wm_return,
        "length_gap_baseline_minus_wm": baseline_length - wm_length,
        "baseline_action_time_ms": (
            1000.0 * baseline_action_time / max(baseline_action_calls, 1)
        ),
        "wm_action_time_ms": (
            1000.0 * wm_action_time / max(wm_action_calls, 1)
        ),
        "divergence": divergence,
    }
    if divergence is not None:
        payload["divergence"]["baseline_remaining_return_after_divergence"] = (
            baseline_return - divergence["baseline_return_before_divergence"]
        )
        payload["divergence"]["wm_remaining_return_after_divergence"] = (
            wm_return - divergence["wm_return_before_divergence"]
        )
        payload["divergence"]["baseline_remaining_steps_after_divergence"] = (
            baseline_length - divergence["divergence_step"]
        )
        payload["divergence"]["wm_remaining_steps_after_divergence"] = (
            wm_length - divergence["divergence_step"]
        )
    return payload


def main():
    args = parse_args()
    device = torch.device(args.device)
    baseline_model = load_eval_model(
        args.baseline_run_path,
        args.baseline_checkpoint_step,
        device,
    )
    wm_model = load_eval_model(
        args.wm_run_path,
        args.wm_checkpoint_step,
        device,
    )

    cases: List[Dict[str, Any]] = []
    for episode_offset in range(args.episodes):
        seed = args.seed_start + episode_offset
        case = run_episode_audit(
            baseline_model=baseline_model,
            wm_model=wm_model,
            seed=seed,
            max_steps_per_episode=args.max_steps_per_episode,
            device=device,
        )
        cases.append(case)

    harmed_cases = [
        case
        for case in cases
        if case["divergence"] is not None
        and case["return_gap_baseline_minus_wm"] > 0
        and case["length_gap_baseline_minus_wm"] > 0
    ]
    harmed_cases.sort(
        key=lambda case: (
            case["return_gap_baseline_minus_wm"],
            case["length_gap_baseline_minus_wm"],
        ),
        reverse=True,
    )

    payload = {
        "args": vars(args),
        "episodes_audited": len(cases),
        "cases_with_divergence": sum(1 for case in cases if case["divergence"] is not None),
        "cases_where_wm_underperformed": len(harmed_cases),
        "mean_baseline_action_time_ms": sum(case["baseline_action_time_ms"] for case in cases) / max(len(cases), 1),
        "mean_wm_action_time_ms": sum(case["wm_action_time_ms"] for case in cases) / max(len(cases), 1),
        "top_harmed_cases": harmed_cases[:5],
        "all_cases": cases,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
