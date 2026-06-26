import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.distributions import Categorical

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nudge.env import NudgeBaseEnv
from nudge.utils import get_most_recent_checkpoint_step, load_model


FALLBACK_ACTION_NAMES = [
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
class TeacherHint:
    label: str
    confidence: float
    reason: str


def parse_args():
    parser = argparse.ArgumentParser(
        description="Diagnose BlendRL Kangaroo transitions and save s-a-s' evidence."
    )
    parser.add_argument(
        "--agent-path",
        type=str,
        required=True,
        help="Run directory that contains config.yaml and checkpoints/",
    )
    parser.add_argument(
        "--checkpoint-step",
        type=int,
        default=None,
        help="Specific checkpoint step. Defaults to most recent checkpoint in the run.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Maximum episodes to roll before stopping.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--save-root",
        type=str,
        default="out/05_diagnostics_analysis/diagnostics",
        help="Directory to save screenshots, manifests, and JSON outputs.",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use argmax action instead of sampling from the final blended policy.",
    )
    parser.add_argument(
        "--max-cases-per-category",
        type=int,
        default=4,
        help="Limit saved visual cases per category.",
    )
    parser.add_argument(
        "--teacher-threshold",
        type=float,
        default=0.8,
        help="Minimum predicate strength for a teacher hint to become decisive.",
    )
    parser.add_argument(
        "--logic-low-threat-threshold",
        type=float,
        default=0.25,
        help="Maximum hazard score to allow a strong 'prefer logic' hint.",
    )
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def save_frame(frame: np.ndarray, path: Path):
    Image.fromarray(frame).save(path)


def safe_list(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return value


def snapshot_objects(objects):
    snapshots = []
    for obj in objects:
        orientation = None
        if getattr(obj, "orientation", None) is not None:
            orientation = getattr(obj.orientation, "value", obj.orientation)
        snapshots.append(
            {
                "category": obj.category,
                "xy": safe_list(getattr(obj, "xy", None)),
                "wh": safe_list(getattr(obj, "wh", None)),
                "xywh": safe_list(getattr(obj, "xywh", None)),
                "center": safe_list(getattr(obj, "center", None)),
                "orientation": orientation,
                "value": getattr(obj, "value", None),
            }
        )
    return snapshots


def first_object(objects, category):
    for obj in objects:
        if obj["category"] == category:
            return obj
    return None


def euclidean(a, b):
    if a is None or b is None:
        return None
    ax, ay = a
    bx, by = b
    return float(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5)


def get_player_delta(before_objects, after_objects):
    before_player = first_object(before_objects, "Player")
    after_player = first_object(after_objects, "Player")
    if not before_player or not after_player:
        return {"dx": None, "dy": None, "moved": None}
    before_center = before_player["center"]
    after_center = after_player["center"]
    dx = float(after_center[0] - before_center[0])
    dy = float(after_center[1] - before_center[1])
    return {"dx": dx, "dy": dy, "moved": float((dx**2 + dy**2) ** 0.5)}


def min_distance_to_categories(objects, categories):
    player = first_object(objects, "Player")
    if not player:
        return None
    player_center = player["center"]
    dists = []
    for obj in objects:
        if obj["category"] in categories and obj["center"] is not None:
            dists.append(euclidean(player_center, obj["center"]))
    if not dists:
        return None
    return float(min(dists))


def get_action_names(env):
    try:
        action_names = env.env.get_action_meanings()
        if action_names:
            return action_names
    except Exception:
        pass
    return FALLBACK_ACTION_NAMES


def tensor_to_probs(tensor):
    return tensor.detach().cpu().numpy().astype(float).tolist()


def get_top_entries(values_by_name, top_k=6):
    items = sorted(values_by_name.items(), key=lambda item: item[1], reverse=True)
    return [{"name": name, "value": float(value)} for name, value in items[:top_k]]


def get_predicate_values(nsfr, initial_valuation=False):
    values = {}
    for predname in nsfr.prednames:
        values[predname] = float(
            nsfr.get_predicate_valuation(predname, initial_valuation=initial_valuation)
        )
    return values


def get_max_atom_value(nsfr, predicate_name, initial_valuation=True):
    valuation = nsfr.V_0 if initial_valuation else nsfr.V_T
    max_value = 0.0
    best_atom = None
    for idx, atom in enumerate(nsfr.atoms):
        if atom.pred.name != predicate_name:
            continue
        value = float(valuation[0][idx].item())
        if value > max_value:
            max_value = value
            best_atom = str(atom)
    return max_value, best_atom


def get_top_atoms(nsfr, initial_valuation=False, min_value=0.5, top_k=12):
    valuation = nsfr.V_0 if initial_valuation else nsfr.V_T
    scored = []
    for idx, atom in enumerate(nsfr.atoms):
        value = float(valuation[0][idx].item())
        if value >= min_value:
            scored.append((str(atom), value))
    scored.sort(key=lambda item: item[1], reverse=True)
    return [{"atom": atom, "value": value} for atom, value in scored[:top_k]]


def read_ram_byte(env, index):
    candidates = [
        getattr(env.env, "_env", None),
        env.env,
    ]
    for candidate in candidates:
        current = candidate
        for attr in ("unwrapped",):
            current = getattr(current, attr, None)
            if current is None:
                break
        if current is None:
            continue
        ale = getattr(current, "ale", None)
        if ale is None:
            continue
        try:
            ram = ale.getRAM()
            return int(ram[index])
        except Exception:
            continue
    return None


def dominant_policy(weights):
    return "neural" if weights[0] >= weights[1] else "logic"


def classify_teacher_hint(
    logic_nsfr,
    blender_pred_values,
    teacher_threshold,
    logic_low_threat_threshold,
):
    on_ladder, on_ladder_atom = get_max_atom_value(logic_nsfr, "on_ladder", True)
    left_ladder, left_ladder_atom = get_max_atom_value(logic_nsfr, "left_of_ladder", True)
    right_ladder, right_ladder_atom = get_max_atom_value(
        logic_nsfr, "right_of_ladder", True
    )
    monkey_close, monkey_atom = get_max_atom_value(logic_nsfr, "close_by_monkey", True)
    coconut_close, coconut_atom = get_max_atom_value(
        logic_nsfr, "close_by_throwncoconut", True
    )

    ladder_signal = max(on_ladder, left_ladder, right_ladder)
    ladder_atom = max(
        [
            (on_ladder, on_ladder_atom),
            (left_ladder, left_ladder_atom),
            (right_ladder, right_ladder_atom),
        ],
        key=lambda item: item[0],
    )[1]
    hazard_signal = max(monkey_close, coconut_close)
    hazard_atom = max(
        [(monkey_close, monkey_atom), (coconut_close, coconut_atom)],
        key=lambda item: item[0],
    )[1]

    if hazard_signal >= teacher_threshold:
        reason = (
            f"Nearby hazard is strong ({hazard_signal:.3f}; atom={hazard_atom}), "
            "so the teacher hint prefers the neural branch."
        )
        return TeacherHint("neural", hazard_signal, reason)

    if ladder_signal >= teacher_threshold and hazard_signal <= logic_low_threat_threshold:
        reason = (
            f"Ladder relation is strong ({ladder_signal:.3f}; atom={ladder_atom}) "
            f"while hazard is weak ({hazard_signal:.3f}), so the teacher hint prefers the logic branch."
        )
        return TeacherHint("logic", ladder_signal, reason)

    nothing_around = float(blender_pred_values.get("logic_agent", 0.0))
    if nothing_around >= teacher_threshold and hazard_signal <= logic_low_threat_threshold:
        reason = (
            f"Blender logic branch is active ({nothing_around:.3f}) with weak hazard "
            f"({hazard_signal:.3f}), but ladder evidence is not decisive."
        )
        return TeacherHint("logic_soft", nothing_around, reason)

    return TeacherHint(
        "undecided",
        max(ladder_signal, hazard_signal),
        "Neither hazard evidence nor ladder evidence is decisive enough for a hard teacher label.",
    )


def summarize_transition_outcome(before_objects, after_objects, reward, action_name):
    delta = get_player_delta(before_objects, after_objects)
    before_hazard_dist = min_distance_to_categories(
        before_objects, {"Monkey", "ThrownCoconut", "FallingCoconut"}
    )
    after_hazard_dist = min_distance_to_categories(
        after_objects, {"Monkey", "ThrownCoconut", "FallingCoconut"}
    )
    hazard_delta = None
    if before_hazard_dist is not None and after_hazard_dist is not None:
        hazard_delta = float(after_hazard_dist - before_hazard_dist)

    moved = delta["moved"] if delta["moved"] is not None else 0.0
    no_progress = moved < 2.0
    climb_progress = delta["dy"] is not None and delta["dy"] < -2.0
    empty_fire = "FIRE" in action_name and reward == 0.0 and no_progress
    return {
        "player_delta": delta,
        "hazard_distance_before": before_hazard_dist,
        "hazard_distance_after": after_hazard_dist,
        "hazard_distance_delta": hazard_delta,
        "no_progress": no_progress,
        "climb_progress": climb_progress,
        "empty_fire": empty_fire,
    }


def detect_categories(
    teacher_hint,
    weights,
    action_name,
    logic_top_name,
    outcome,
):
    categories = []
    dominant = dominant_policy(weights)
    w_neural, w_logic = weights

    if (
        teacher_hint.label == "logic"
        and dominant == "neural"
        and outcome["no_progress"]
    ):
        score = float((w_neural - w_logic) + teacher_hint.confidence)
        categories.append(
            {
                "name": "teacher_logic_but_neural_override",
                "score": score,
                "reason": (
                    f"Teacher hint prefers logic, but the selector favored neural "
                    f"({w_neural:.3f} vs {w_logic:.3f}) and the next state showed no progress."
                ),
            }
        )

    if outcome["empty_fire"]:
        score = float(w_neural + 0.5)
        categories.append(
            {
                "name": "high_confidence_empty_fire",
                "score": score,
                "reason": (
                    f"Action {action_name} produced an empty swing: zero reward and almost no movement."
                ),
            }
        )

    if (
        teacher_hint.label in {"logic", "logic_soft"}
        and "FIRE" in action_name
        and logic_top_name in {"UP", "RIGHT", "LEFT"}
    ):
        score = float(teacher_hint.confidence + w_neural)
        categories.append(
            {
                "name": "ladder_rule_conflict",
                "score": score,
                "reason": (
                    f"Logic branch suggests ladder navigation ({logic_top_name}), but the executed action "
                    f"was {action_name}."
                ),
            }
        )

    if teacher_hint.label == "neural" and outcome["empty_fire"]:
        score = float(weights[0] + teacher_hint.confidence)
        categories.append(
            {
                "name": "teacher_neural_empty_fire",
                "score": score,
                "reason": (
                    "Teacher hint prefers neural because a nearby hazard is active, "
                    f"but the executed action {action_name} still produced an empty swing."
                ),
            }
        )

    if (
        teacher_hint.label == "neural"
        and outcome["hazard_distance_delta"] is not None
        and outcome["hazard_distance_delta"] < -2.0
    ):
        score = float(weights[0] + teacher_hint.confidence + abs(outcome["hazard_distance_delta"]) / 10.0)
        categories.append(
            {
                "name": "teacher_neural_hazard_regression",
                "score": score,
                "reason": (
                    "Teacher hint prefers neural because of nearby danger, but the next state moved the agent "
                    f"closer to hazard by {outcome['hazard_distance_delta']:.3f}."
                ),
            }
        )

    if dominant == "logic" and outcome["no_progress"] and teacher_hint.label == "undecided":
        score = float(w_logic)
        categories.append(
            {
                "name": "logic_dominant_but_goal_blind",
                "score": score,
                "reason": (
                    "Logic branch dominated even though the teacher hint was undecided, and the state barely changed."
                ),
            }
        )

    return categories


def write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def append_jsonl(path: Path, data):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(data, ensure_ascii=False) + "\n")


def build_case_prefix(case_index, episode_index, step_index, category_name, action_name):
    action_slug = action_name.lower()
    return (
        f"case_{case_index:04d}_ep{episode_index:03d}_step{step_index:06d}_"
        f"cat-{category_name}_a-{action_slug}"
    )


def build_summary(
    args,
    checkpoint_step,
    run_dir,
    manifest,
    case_records,
    category_counts,
):
    lines = []
    lines.append("# Kangaroo Transition Diagnostics")
    lines.append("")
    lines.append("## Run")
    lines.append(
        f"- Agent path: `{manifest['agent_path']}`"
    )
    lines.append(f"- Checkpoint step: `{checkpoint_step}`")
    lines.append(f"- Seed: `{args.seed}`")
    lines.append(f"- Evaluated steps: `{manifest['evaluated_steps']}`")
    lines.append(f"- Episodes completed: `{manifest['episodes_completed']}`")
    lines.append(f"- Deterministic policy: `{args.deterministic}`")
    lines.append("")
    lines.append("## Policy Usage")
    for name, count in sorted(manifest["teacher_hint_counts"].items()):
        lines.append(f"- Teacher `{name}`: {count}")
    for name, count in sorted(manifest["dominant_policy_counts"].items()):
        lines.append(f"- Dominant `{name}`: {count}")
    top_actions = sorted(
        manifest["action_counts"].items(), key=lambda item: item[1], reverse=True
    )[:8]
    for name, count in top_actions:
        lines.append(f"- Action `{name}`: {count}")
    lines.append("")
    lines.append("## Category Counts")
    if category_counts:
        for name, count in sorted(category_counts.items()):
            lines.append(f"- `{name}`: {count}")
    else:
        lines.append("- No flagged categories in this run.")
    lines.append("")
    lines.append("## Key Findings")
    lines.append(
        "- The most important risk is proxy optimization under a narrow task definition: this Kangaroo setup still repeats forced level 0, so high score does not automatically imply level-general competence."
    )
    lines.append(
        "- BlendRL can fail when the selector heavily prefers one branch in a state where the other branch has clearer short-horizon structure; the saved cases are meant to expose those mismatches directly through `s, a, s'`."
    )
    lines.append(
        "- The saved `teacher_hint` field can be reused later as an auxiliary supervision target for the selector during training."
    )
    lines.append("")
    lines.append("## Suggested Fixes")
    lines.append(
        "- Add an auxiliary selector loss: when `teacher_hint` is decisive, supervise the blender weights toward the hinted branch."
    )
    lines.append(
        "- Train and evaluate across multiple true Kangaroo levels instead of only the repeated first level."
    )
    lines.append(
        "- Expand the logic side from ladder-only rules to goal-progress rules, such as when to approach fruit, bell, or safe horizontal transitions."
    )
    lines.append(
        "- Audit disagreement states explicitly: when neural and logic policies diverge sharply, store and relabel those transitions instead of letting them vanish into aggregate return."
    )
    lines.append("")
    lines.append("## Saved Cases")
    if case_records:
        for record in case_records:
            lines.append(
                f"- `{record['prefix']}`: {record['category']} | action={record['action_name']} | "
                f"dominant={record['dominant_policy']} | teacher={record['teacher_hint']['label']} | "
                f"reward={record['reward']}"
            )
    else:
        lines.append("- No case files were saved.")
    lines.append("")
    (run_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    set_seed(args.seed)

    agent_path = Path(args.agent_path)
    checkpoint_step = args.checkpoint_step
    if checkpoint_step is None:
        checkpoint_step = get_most_recent_checkpoint_step(agent_path / "checkpoints")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = (
        f"kangaroo_seed{args.seed:03d}_ckpt{checkpoint_step:08d}_"
        f"{'det' if args.deterministic else 'sample'}_{timestamp}"
    )
    run_dir = Path(args.save_root) / run_name
    cases_dir = run_dir / "cases"
    ensure_dir(cases_dir)

    model = load_model(
        str(agent_path),
        steps=checkpoint_step,
        device=torch.device(args.device),
        explain=False,
    )
    model.eval()

    env = NudgeBaseEnv.from_name(
        "kangaroo",
        mode="deictic",
        seed=args.seed,
        render_mode="rgb_array",
        render_oc_overlay=False,
    )
    action_names = get_action_names(env)
    transitions_path = run_dir / "all_transitions.jsonl"

    obs, obs_nn = env.reset()
    obs = obs.to(model.device)
    obs_nn = obs_nn.to(model.device)

    category_saved_counts = Counter()
    category_total_counts = Counter()
    case_records = []
    global_step = 0
    episode_index = 0
    saved_case_index = 0
    teacher_hint_counts = Counter()
    dominant_policy_counts = Counter()
    action_counts = Counter()

    while global_step < args.steps and episode_index < args.episodes:
        before_frame = env.env.render()
        before_objects = snapshot_objects(env.env.objects)
        before_logic_state = obs.detach().cpu()

        with torch.no_grad():
            action_probs, blending_weights = model.actor(obs_nn, obs)
            dist = Categorical(action_probs)
            if args.deterministic:
                action = torch.argmax(action_probs, dim=1)
            else:
                action = dist.sample()
            if torch.numel(action) > 1:
                action = action[:1]
            action_prob = float(torch.exp(dist.log_prob(action))[0].item())
            blend_entropy = float(Categorical(blending_weights).entropy()[0].item())
            neural_value = float(model.get_neural_value(obs_nn)[0].item())
            logic_value = float(model.get_logic_value(obs)[0].item())
            blended_value = float(
                blending_weights[0, 0] * neural_value + blending_weights[0, 1] * logic_value
            )

        action_id = int(action[0].item())
        action_name = action_names[action_id] if action_id < len(action_names) else str(action_id)
        weights = tensor_to_probs(blending_weights[0])
        final_action_probs = tensor_to_probs(action_probs[0])
        neural_action_probs = tensor_to_probs(model.actor.neural_action_probs[0])
        logic_action_probs = tensor_to_probs(model.actor.logic_action_probs[0])

        logic_pred_values = get_predicate_values(
            model.actor.logic_actor, initial_valuation=False
        )
        blender_pred_values = get_predicate_values(
            model.actor.blender, initial_valuation=False
        )
        logic_top = get_top_entries(
            {
                action_names[idx] if idx < len(action_names) else str(idx): prob
                for idx, prob in enumerate(logic_action_probs)
            },
            top_k=6,
        )
        neural_top = get_top_entries(
            {
                action_names[idx] if idx < len(action_names) else str(idx): prob
                for idx, prob in enumerate(neural_action_probs)
            },
            top_k=6,
        )
        final_top = get_top_entries(
            {
                action_names[idx] if idx < len(action_names) else str(idx): prob
                for idx, prob in enumerate(final_action_probs)
            },
            top_k=6,
        )

        teacher_hint = classify_teacher_hint(
            model.actor.logic_actor,
            blender_pred_values,
            teacher_threshold=args.teacher_threshold,
            logic_low_threat_threshold=args.logic_low_threat_threshold,
        )

        (next_obs, next_obs_nn), reward, done, truncation, infos = env.step(action)
        after_frame = env.env.render()
        after_objects = snapshot_objects(env.env.objects)
        after_logic_state = next_obs.detach().cpu()

        reward = float(reward)
        outcome = summarize_transition_outcome(
            before_objects=before_objects,
            after_objects=after_objects,
            reward=reward,
            action_name=action_name,
        )

        categories = detect_categories(
            teacher_hint=teacher_hint,
            weights=weights,
            action_name=action_name,
            logic_top_name=logic_top[0]["name"] if logic_top else "UNKNOWN",
            outcome=outcome,
        )

        dominant = dominant_policy(weights)
        teacher_hint_counts[teacher_hint.label] += 1
        dominant_policy_counts[dominant] += 1
        action_counts[action_name] += 1
        ram36_level = read_ram_byte(env, 36)

        transition_record = {
            "episode_index": episode_index,
            "step_index": global_step,
            "checkpoint_step": checkpoint_step,
            "seed": args.seed,
            "action_id": action_id,
            "action_name": action_name,
            "action_prob": action_prob,
            "reward": reward,
            "done": bool(done),
            "truncation": bool(truncation),
            "weights": {
                "neural": weights[0],
                "logic": weights[1],
                "dominant_policy": dominant,
            },
            "teacher_hint": {
                "label": teacher_hint.label,
                "confidence": teacher_hint.confidence,
                "reason": teacher_hint.reason,
            },
            "values": {
                "neural": neural_value,
                "logic": logic_value,
                "blended": blended_value,
            },
            "blend_entropy": blend_entropy,
            "ram36_level": ram36_level,
            "top_actions": {
                "final": final_top,
                "neural": neural_top,
                "logic": logic_top,
            },
            "logic_predicates": logic_pred_values,
            "blender_predicates": blender_pred_values,
            "outcome": outcome,
            "categories": categories,
        }
        append_jsonl(transitions_path, transition_record)

        for category in categories:
            category_total_counts[category["name"]] += 1
            if category_saved_counts[category["name"]] >= args.max_cases_per_category:
                continue
            saved_case_index += 1
            category_saved_counts[category["name"]] += 1
            prefix = build_case_prefix(
                case_index=saved_case_index,
                episode_index=episode_index,
                step_index=global_step,
                category_name=category["name"],
                action_name=action_name,
            )
            before_path = cases_dir / f"{prefix}_before.png"
            after_path = cases_dir / f"{prefix}_after.png"
            meta_path = cases_dir / f"{prefix}_meta.json"
            save_frame(before_frame, before_path)
            save_frame(after_frame, after_path)

            case_meta = {
                **transition_record,
                "category": category["name"],
                "category_score": category["score"],
                "category_reason": category["reason"],
                "before_image": str(before_path),
                "after_image": str(after_path),
                "logic_top_atoms_input": get_top_atoms(
                    model.actor.logic_actor, initial_valuation=True
                ),
                "logic_top_atoms_output": get_top_atoms(
                    model.actor.logic_actor, initial_valuation=False
                ),
                "blender_top_atoms_output": get_top_atoms(
                    model.actor.blender, initial_valuation=False
                ),
                "logic_state_before": safe_list(before_logic_state),
                "logic_state_after": safe_list(after_logic_state),
                "objects_before": before_objects,
                "objects_after": after_objects,
            }
            write_json(meta_path, case_meta)
            case_records.append(
                {
                    "prefix": prefix,
                    "category": category["name"],
                    "action_name": action_name,
                    "reward": reward,
                    "dominant_policy": dominant,
                    "teacher_hint": {
                        "label": teacher_hint.label,
                        "confidence": teacher_hint.confidence,
                    },
                    "meta_path": str(meta_path),
                    "before_path": str(before_path),
                    "after_path": str(after_path),
                }
            )

        global_step += 1
        obs, obs_nn = next_obs.to(model.device), next_obs_nn.to(model.device)

        if done or truncation:
            episode_index += 1
            if global_step >= args.steps or episode_index >= args.episodes:
                break
            obs, obs_nn = env.reset()
            obs = obs.to(model.device)
            obs_nn = obs_nn.to(model.device)

    manifest = {
        "agent_path": str(agent_path),
        "checkpoint_step": checkpoint_step,
        "seed": args.seed,
        "device": args.device,
        "deterministic": args.deterministic,
        "evaluated_steps": global_step,
        "episodes_completed": episode_index + 1,
        "teacher_threshold": args.teacher_threshold,
        "logic_low_threat_threshold": args.logic_low_threat_threshold,
        "saved_case_counts": dict(category_saved_counts),
        "total_category_counts": dict(category_total_counts),
        "teacher_hint_counts": dict(teacher_hint_counts),
        "dominant_policy_counts": dict(dominant_policy_counts),
        "action_counts": dict(action_counts),
        "created_at": datetime.now().isoformat(),
        "run_dir": str(run_dir),
    }
    write_json(run_dir / "manifest.json", manifest)
    build_summary(
        args=args,
        checkpoint_step=checkpoint_step,
        run_dir=run_dir,
        manifest=manifest,
        case_records=case_records,
        category_counts=category_total_counts,
    )

    env.close()
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
