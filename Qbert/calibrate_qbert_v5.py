import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Qbert.qbert_v5_env import QbertV5Env


ACTION_NAMES = {
    0: "NOOP",
    1: "FIRE",
    2: "UP",
    3: "RIGHT",
    4: "LEFT",
    5: "DOWN",
}


def find_player(objects):
    for obj in objects:
        if getattr(obj, "category", None) == "Player":
            return tuple(int(v) for v in getattr(obj, "center", (0, 0)))
    return None


def visible_objects(objects):
    rows = []
    for obj in objects:
        cat = getattr(obj, "category", None)
        if cat is None or cat == "unknown":
            continue
        center = getattr(obj, "center", None)
        rgb = getattr(obj, "rgb", None)
        rows.append({"category": cat, "center": center, "rgb": rgb})
    return rows


def cube_centers(objects):
    centers = []
    for obj in objects:
        if getattr(obj, "category", None) == "Cube":
            centers.append(tuple(int(v) for v in getattr(obj, "center", (0, 0))))
    return sorted(centers, key=lambda xy: (xy[1], xy[0]))


def nearest_cube(center, cubes):
    if center is None or not cubes:
        return None
    return min(cubes, key=lambda xy: (xy[0] - center[0]) ** 2 + (xy[1] - center[1]) ** 2)


def collect_player_after_start(env, fire_steps):
    trace = []
    player = find_player(env.ocatari_state)
    trace.append(player)
    for _ in range(fire_steps):
        env.step(1)
        player = find_player(env.ocatari_state)
        trace.append(player)
    return trace


def wait_until_player_visible(env, max_steps):
    trace = []
    for _ in range(max_steps):
        player = find_player(env.ocatari_state)
        trace.append(player)
        if player is not None:
            return trace
        env.step(0)
    return trace


def run_trial(action, repeats, fire_steps, seed, wrappers):
    env = QbertV5Env(
        mode="eval",
        seed=seed,
        apply_blendrl_wrappers=wrappers,
    )
    try:
        env.reset()
        cubes = cube_centers(env.ocatari_state)
        start_trace = collect_player_after_start(env, fire_steps)
        initial_player = next((p for p in reversed(start_trace) if p is not None), None)
        initial_cube = nearest_cube(initial_player, cubes)
        trace = []
        rewards = []
        done = False
        trunc = False
        for step in range(repeats):
            (_, _), reward, done, trunc, _ = env.step(action)
            player = find_player(env.ocatari_state)
            trace.append(player)
            rewards.append(float(reward))
            if done or trunc:
                break
        final_player = next((p for p in reversed(trace) if p is not None), None)
        final_cube = nearest_cube(final_player, cubes)
        delta = None
        if initial_player is not None and final_player is not None:
            delta = (
                int(final_player[0] - initial_player[0]),
                int(final_player[1] - initial_player[1]),
            )
        cube_delta = None
        if initial_cube is not None and final_cube is not None:
            cube_delta = (
                int(final_cube[0] - initial_cube[0]),
                int(final_cube[1] - initial_cube[1]),
            )
        return {
            "action": action,
            "action_name": ACTION_NAMES[action],
            "seed": seed,
            "wrappers": wrappers,
            "start_trace": start_trace,
            "initial_player": initial_player,
            "final_trace_tail": trace[-8:],
            "final_player": final_player,
            "initial_cube": initial_cube,
            "final_cube": final_cube,
            "player_delta": delta,
            "cube_delta": cube_delta,
            "reward_sum": sum(rewards),
            "done": bool(done),
            "trunc": bool(trunc),
            "visible_objects": visible_objects(env.ocatari_state),
        }
    finally:
        env.close()


def settle_with_action(env, action, repeats):
    trace = []
    rewards = []
    done = False
    trunc = False
    for _ in range(repeats):
        (_, _), reward, done, trunc, _ = env.step(action)
        trace.append(find_player(env.ocatari_state))
        rewards.append(float(reward))
        if done or trunc:
            break
    return trace, sum(rewards), done, trunc


def pulse_action(env, action, hold_frames, wait_frames):
    trace = []
    rewards = []
    done = False
    trunc = False
    for _ in range(hold_frames):
        (_, _), reward, done, trunc, _ = env.step(action)
        trace.append(find_player(env.ocatari_state))
        rewards.append(float(reward))
        if done or trunc:
            return trace, sum(rewards), done, trunc
    for _ in range(wait_frames):
        (_, _), reward, done, trunc, _ = env.step(0)
        trace.append(find_player(env.ocatari_state))
        rewards.append(float(reward))
        if done or trunc:
            break
    return trace, sum(rewards), done, trunc


def run_transition_trial(
    prefix_action,
    action,
    repeats,
    fire_steps,
    ready_wait_frames,
    hold_frames,
    wait_frames,
    seed,
    wrappers,
):
    env = QbertV5Env(
        mode="eval",
        seed=seed,
        apply_blendrl_wrappers=wrappers,
    )
    try:
        env.reset()
        cubes = cube_centers(env.ocatari_state)
        collect_player_after_start(env, fire_steps)
        wait_until_player_visible(env, ready_wait_frames)
        prefix_trace, prefix_reward, prefix_done, prefix_trunc = pulse_action(
            env, prefix_action, hold_frames, wait_frames
        )
        initial_player = next((p for p in reversed(prefix_trace) if p is not None), None)
        initial_cube = nearest_cube(initial_player, cubes)
        trace, reward_sum, done, trunc = pulse_action(env, action, hold_frames, wait_frames)
        final_player = next((p for p in reversed(trace) if p is not None), None)
        final_cube = nearest_cube(final_player, cubes)
        player_delta = None
        cube_delta = None
        if initial_player is not None and final_player is not None:
            player_delta = (
                int(final_player[0] - initial_player[0]),
                int(final_player[1] - initial_player[1]),
            )
        if initial_cube is not None and final_cube is not None:
            cube_delta = (
                int(final_cube[0] - initial_cube[0]),
                int(final_cube[1] - initial_cube[1]),
            )
        return {
            "prefix_action": prefix_action,
            "prefix_action_name": ACTION_NAMES[prefix_action],
            "action": action,
            "action_name": ACTION_NAMES[action],
            "seed": seed,
            "wrappers": wrappers,
            "prefix_trace_tail": prefix_trace[-8:],
            "initial_player": initial_player,
            "initial_cube": initial_cube,
            "trace_tail": trace[-8:],
            "final_player": final_player,
            "final_cube": final_cube,
            "player_delta": player_delta,
            "cube_delta": cube_delta,
            "reward_sum": reward_sum,
            "prefix_reward_sum": prefix_reward,
            "done": bool(done or prefix_done),
            "trunc": bool(trunc or prefix_trunc),
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--fire-steps", type=int, default=8)
    parser.add_argument("--hold-frames", type=int, default=4)
    parser.add_argument("--wait-frames", type=int, default=28)
    parser.add_argument("--ready-wait-frames", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wrappers", action="store_true")
    parser.add_argument("--transition-grid", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("Qbert/qbert_v5_calibration.json"))
    args = parser.parse_args()

    results = []
    if args.transition_grid:
        for prefix_action in [3, 5]:
            for action in [2, 3, 4, 5]:
                results.append(
                    run_transition_trial(
                        prefix_action=prefix_action,
                        action=action,
                        repeats=args.repeats,
                        fire_steps=args.fire_steps,
                        ready_wait_frames=args.ready_wait_frames,
                        hold_frames=args.hold_frames,
                        wait_frames=args.wait_frames,
                        seed=args.seed,
                        wrappers=args.wrappers,
                    )
                )
    else:
        for action in [2, 3, 4, 5]:
            results.append(
                run_trial(
                    action=action,
                    repeats=args.repeats,
                    fire_steps=args.fire_steps,
                    seed=args.seed,
                    wrappers=args.wrappers,
                )
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for row in results:
        if args.transition_grid:
            print(
                f"{row['prefix_action_name']}->{row['action_name']}: "
                f"initial_player={row['initial_player']} final_player={row['final_player']} "
                f"player_delta={row['player_delta']} initial_cube={row['initial_cube']} "
                f"final_cube={row['final_cube']} cube_delta={row['cube_delta']} "
                f"reward_sum={row['reward_sum']}"
            )
        else:
            print(
                f"{row['action_name']}: initial_player={row['initial_player']} "
                f"final_player={row['final_player']} player_delta={row['player_delta']} "
                f"initial_cube={row['initial_cube']} final_cube={row['final_cube']} "
                f"cube_delta={row['cube_delta']} reward_sum={row['reward_sum']}"
            )
    print(f"saved={args.out}")


if __name__ == "__main__":
    main()
