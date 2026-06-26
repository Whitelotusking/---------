# Qbert Symbolic System Draft

This is a first BlendRL-style symbolic system for `ALE/Qbert-v5`, generated
after calibrating action geometry in the real game.

## Calibrated Action Geometry

`ALE/Qbert-v5` exposes six actions:

- `NOOP`
- `FIRE`
- `UP`
- `RIGHT`
- `LEFT`
- `DOWN`

The four movement actions are diagonal moves on the Qbert pyramid:

- `UP`: move to the upper-right adjacent cube.
- `LEFT`: move to the upper-left adjacent cube.
- `RIGHT`: move to the lower-right adjacent cube.
- `DOWN`: move to the lower-left adjacent cube.

This was calibrated by starting the game, moving to the second row, and testing
single action pulses. Example measured transitions:

- From cube `(66, 64)`, `UP` reaches `(78, 36)`.
- From cube `(94, 64)`, `LEFT` reaches `(78, 36)`.
- From cube `(94, 64)`, `RIGHT` reaches `(106, 93)`.
- From cube `(66, 64)`, `DOWN` reaches `(54, 93)`.

## Object Layout

The logic state emitted by `qbert_v5_env.py` has shape `(1, 29, 4)`.
Each row is `[visible, x_center, y_center, status]`.

- `0`: Player
- `1:22`: Cube
- `22:24`: Disk
- `24`: PurpleBall
- `25`: RedBall
- `26`: GreenBall
- `27`: Coily
- `28`: Sam

The first-level unvisited cube color bucket is `7`. Visited cubes get a
different status bucket, so `cube_unvisited(C)` currently checks `status == 7`.

## Rule Intent

The optimized symbolic policy is intentionally conservative and close to the
BlendRL paper template:

- If a neighboring cube is still unvisited, jump toward it.
- If Coily, balls, or Sam are close, the blender should prefer the neural agent.

The first draft contained explicit disk-escape rules and active `logic_agent`
blender rules. They were removed in this optimized version:

- Disk escape is timing-sensitive; a hand-written one-step rule can easily jump
  at the wrong time and damage the baseline.
- `logic_agent(X):-nothing_around(X).` and
  `logic_agent(X):-target_cube_adjacent(X).` over-trigger logic in Qbert because
  adjacent cubes are almost always available.
- Keeping only danger-triggered `neural_agent` rules makes the blender closer
  to the Kangaroo design and leaves non-danger states to normal learned mixing.

## Generated Files

- `logic/default/preds.txt`: action and blender heads.
- `logic/default/consts.txt`: object constants.
- `logic/default/neural_preds.txt`: predicate signatures.
- `logic/default/clauses.txt`: action rules.
- `logic/default/blender_clauses.txt`: neural-vs-logic blending rules.
- `valuation.py`: predicate implementations.
- `mlp.py`: Qbert-sized logic critic MLP.

## Known Limitations

This is a first rule system, not a tuned final policy:

- `cube_unvisited` is calibrated to the first-level Qbert color bucket. Later
  levels may use different color progress semantics.
- The logic policy only reasons over immediate adjacent cubes. Longer routes
  should be handled by learning, neural policy, world model planning, or skill
  priors.
- Enemy avoidance is assigned to the blending policy, matching BlendRL's
  original idea that reactive danger handling should often prefer neural control.
