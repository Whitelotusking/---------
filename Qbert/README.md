# Qbert-v5 Adapter

This folder contains Qbert-only work so the existing BlendRL Kangaroo and
Seaquest code paths stay unchanged.

## Environment

- Env id: `ALE/Qbert-v5`
- Wrapper style: the same BlendRL Atari preprocessing stack used by current
  project environments unless `--no-wrappers` is passed to the smoke test.
- Action space: 6 actions, `NOOP`, `FIRE`, `UP`, `RIGHT`, `LEFT`, `DOWN`.
- Logic state shape: `(1, 29, 4)`.
- Neural state shape after wrappers: `(1, 4, 84, 84)`.

## Logic State

Each object row is `[visible, x_center, y_center, status]`.

The object slots are:

- `Player`: 1
- `Cube`: 21
- `Disk`: 2
- `PurpleBall`: 1
- `RedBall`: 1
- `GreenBall`: 1
- `Coily`: 1
- `Sam`: 1

For cubes, `status` is a stable RGB bucket so rules and skill packages can
separate unvisited/visited/target-colored cubes. For other objects, `status=1`
means the object is visible.

## Smoke Test

```bash
cd /home/yingnan/*/czx/blendRL
./.venv/bin/python Qbert/smoke_qbert_v5_env.py --steps 12
```
