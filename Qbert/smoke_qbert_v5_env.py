import argparse
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Qbert.qbert_v5_env import QbertV5Env


def object_counts(objects):
    return Counter(getattr(obj, "category", "unknown") for obj in objects)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-wrappers", action="store_true")
    args = parser.parse_args()

    env = QbertV5Env(
        mode="eval",
        seed=args.seed,
        apply_blendrl_wrappers=not args.no_wrappers,
    )
    try:
        logic_state, neural_state = env.reset()
        print(f"env=ALE/Qbert-v5")
        print(f"action_meanings={env.action_meanings}")
        print(f"n_actions={env.n_actions} n_objects={env.n_objects} n_features={env.n_features}")
        print(f"reset logic_shape={tuple(logic_state.shape)} neural_shape={tuple(neural_state.shape)}")
        print(f"reset visible_objects={int(logic_state[0, :, 0].sum())} object_counts={dict(object_counts(env.ocatari_state))}")

        for step in range(args.steps):
            action = step % env.n_actions
            (logic_state, neural_state), reward, done, trunc, info = env.step(action)
            visible = int(logic_state[0, :, 0].sum())
            cube_statuses = sorted(set(int(v) for v in logic_state[0, env.obj_offsets["Cube"]:env.obj_offsets["Disk"], 3].tolist() if v))
            print(
                f"step={step + 1:03d} action={action} reward={reward} done={done} "
                f"trunc={trunc} visible={visible} cube_statuses={cube_statuses} "
                f"objects={dict(object_counts(env.ocatari_state))}"
            )
            if done or trunc:
                logic_state, neural_state = env.reset()
                print(f"reset_after_done visible_objects={int(logic_state[0, :, 0].sum())}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
