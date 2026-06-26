import torch as th

from nsfr.utils.common import bool_to_probs


# Object layout emitted by Qbert/qbert_v5_env.py:
# 0 Player, 1:22 Cubes, 22:24 Disks, 24 PurpleBall, 25 RedBall,
# 26 GreenBall, 27 Coily, 28 Sam.
UNVISITED_CUBE_STATUS = 7


def _visible(obj: th.Tensor) -> th.Tensor:
    return obj[..., 0] > 0.5


def _object_prob(obj: th.Tensor) -> th.Tensor:
    return obj[..., 0].float()


def cube_unvisited(cube: th.Tensor) -> th.Tensor:
    status = cube[..., 3].round().long()
    return bool_to_probs(status == UNVISITED_CUBE_STATUS) * _object_prob(cube)


def disk_available(disk: th.Tensor) -> th.Tensor:
    return bool_to_probs(_visible(disk)) * _object_prob(disk)


def _diag_reaches(player: th.Tensor, obj: th.Tensor, x_sign: int, y_sign: int) -> th.Tensor:
    dx = obj[..., 1] - player[..., 1]
    dy = obj[..., 2] - player[..., 2]
    if x_sign > 0:
        x_ok = dx > 6
    else:
        x_ok = dx < -6
    if y_sign > 0:
        y_ok = dy > 6
    else:
        y_ok = dy < -6

    # Qbert jumps on a diagonal pyramid. The thresholds are calibrated from
    # ALE/Qbert-v5 object centers, not from screen-space cardinal directions.
    near_x = dx.abs() < 32
    near_y = dy.abs() < 48
    return bool_to_probs(x_ok & y_ok & near_x & near_y) * _object_prob(player) * _object_prob(obj)


def up_reaches_cube(player: th.Tensor, cube: th.Tensor) -> th.Tensor:
    return _diag_reaches(player, cube, x_sign=1, y_sign=-1)


def right_reaches_cube(player: th.Tensor, cube: th.Tensor) -> th.Tensor:
    return _diag_reaches(player, cube, x_sign=1, y_sign=1)


def left_reaches_cube(player: th.Tensor, cube: th.Tensor) -> th.Tensor:
    return _diag_reaches(player, cube, x_sign=-1, y_sign=-1)


def down_reaches_cube(player: th.Tensor, cube: th.Tensor) -> th.Tensor:
    return _diag_reaches(player, cube, x_sign=-1, y_sign=1)


def up_reaches_disk(player: th.Tensor, disk: th.Tensor) -> th.Tensor:
    return _diag_reaches(player, disk, x_sign=1, y_sign=-1)


def right_reaches_disk(player: th.Tensor, disk: th.Tensor) -> th.Tensor:
    return _diag_reaches(player, disk, x_sign=1, y_sign=1)


def left_reaches_disk(player: th.Tensor, disk: th.Tensor) -> th.Tensor:
    return _diag_reaches(player, disk, x_sign=-1, y_sign=-1)


def down_reaches_disk(player: th.Tensor, disk: th.Tensor) -> th.Tensor:
    return _diag_reaches(player, disk, x_sign=-1, y_sign=1)


def _close_by(player: th.Tensor, obj: th.Tensor, threshold: float = 36.0) -> th.Tensor:
    dx = player[..., 1] - obj[..., 1]
    dy = player[..., 2] - obj[..., 2]
    dist = th.sqrt(dx.pow(2) + dy.pow(2))
    return bool_to_probs(dist < threshold) * _object_prob(player) * _object_prob(obj)


def coily_close(player: th.Tensor, coily: th.Tensor) -> th.Tensor:
    return _close_by(player, coily, threshold=40.0)


def purple_ball_close(player: th.Tensor, ball: th.Tensor) -> th.Tensor:
    return _close_by(player, ball, threshold=36.0)


def red_ball_close(player: th.Tensor, ball: th.Tensor) -> th.Tensor:
    return _close_by(player, ball, threshold=36.0)


def green_ball_close(player: th.Tensor, ball: th.Tensor) -> th.Tensor:
    return _close_by(player, ball, threshold=36.0)


def sam_close(player: th.Tensor, sam: th.Tensor) -> th.Tensor:
    return _close_by(player, sam, threshold=32.0)


def nothing_around(objs: th.Tensor) -> th.Tensor:
    player = objs[:, 0]
    hazards = objs[:, 24:29]
    if hazards.numel() == 0:
        return th.ones(objs.size(0), device=objs.device)

    expanded_player = player.unsqueeze(1).expand(-1, hazards.size(1), -1).reshape(-1, objs.size(-1))
    flat_hazards = hazards.reshape(-1, objs.size(-1))
    close = _close_by(expanded_player, flat_hazards, threshold=40.0).view(objs.size(0), -1)
    max_close = close.max(dim=1).values
    return (1.0 - max_close).clamp(0.01, 0.99)


def target_cube_adjacent(objs: th.Tensor) -> th.Tensor:
    player = objs[:, 0]
    cubes = objs[:, 1:22]
    expanded_player = player.unsqueeze(1).expand(-1, cubes.size(1), -1).reshape(-1, objs.size(-1))
    flat_cubes = cubes.reshape(-1, objs.size(-1))

    unvisited = cube_unvisited(flat_cubes)
    reachable = th.stack(
        [
            up_reaches_cube(expanded_player, flat_cubes),
            right_reaches_cube(expanded_player, flat_cubes),
            left_reaches_cube(expanded_player, flat_cubes),
            down_reaches_cube(expanded_player, flat_cubes),
        ],
        dim=1,
    ).max(dim=1).values
    scores = (unvisited * reachable).view(objs.size(0), -1)
    return scores.max(dim=1).values
