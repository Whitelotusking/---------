from __future__ import annotations

import atexit
import multiprocessing as mp
import os
import sys
import traceback
from pathlib import Path
from typing import List, Sequence

import numpy as np
from hackatari.core import HackAtari
from ocatari.ram.kangaroo import MAX_ESSENTIAL_OBJECTS

from blendrl.env_utils import kangaroo_modifs, make_env
from blendrl.env_vectorized import VectorizedNudgeBaseEnv


REPO_ROOT = Path(__file__).resolve().parents[1]
REWARD_PATH = REPO_ROOT / "in" / "envs" / "kangaroo" / "blenderl_reward.py"


def _default_start_method() -> str:
    return "forkserver" if sys.platform != "win32" else "spawn"


def _resolve_num_workers(requested_workers: int, n_envs: int) -> int:
    if requested_workers > 0:
        return min(requested_workers, n_envs)

    cpu_count = os.cpu_count() or 1
    return max(1, min(n_envs, 16, cpu_count))


def _split_env_counts(n_envs: int, num_workers: int) -> List[int]:
    base = n_envs // num_workers
    remainder = n_envs % num_workers
    return [base + (1 if worker_idx < remainder else 0) for worker_idx in range(num_workers)]


def _build_single_env(render_mode: str, render_oc_overlay: bool):
    env = HackAtari(
        env_name="ALE/Kangaroo-v5",
        mode="ram",
        obs_mode="ori",
        modifs=kangaroo_modifs,
        rewardfunc_path=str(REWARD_PATH),
        render_mode=render_mode,
        render_oc_overlay=render_oc_overlay,
    )
    env._env = make_env(env._env)
    return env


def _extract_logic_state(objects, obj_offsets, relevant_objects, n_objects: int, n_features: int):
    state = np.zeros((n_objects, n_features), dtype=np.float32)
    obj_count = {name: 0 for name in MAX_ESSENTIAL_OBJECTS.keys()}

    for obj in objects:
        category = obj.category
        if category not in relevant_objects:
            continue

        idx = obj_offsets[category] + obj_count[category]
        if category == "Time":
            state[idx] = np.asarray([1.0, float(obj.value), 0.0, 0.0], dtype=np.float32)
        else:
            orientation = float(obj.orientation.value if obj.orientation is not None else 0)
            center_x, center_y = obj.center
            state[idx] = np.asarray(
                [1.0, float(center_x), float(center_y), orientation],
                dtype=np.float32,
            )
        obj_count[category] += 1

    return state


def _extract_neural_state(obs) -> np.ndarray:
    return np.asarray(obs, dtype=np.float32)


def _convert_state(objects, obs, obj_offsets, relevant_objects, n_objects: int, n_features: int):
    logic_state = _extract_logic_state(
        objects,
        obj_offsets=obj_offsets,
        relevant_objects=relevant_objects,
        n_objects=n_objects,
        n_features=n_features,
    )
    neural_state = _extract_neural_state(obs)
    return logic_state, neural_state


def _worker_main(
    conn,
    env_count: int,
    initial_seed: int | None,
    render_mode: str,
    render_oc_overlay: bool,
):
    obj_offsets = {}
    offset = 0
    for obj_name, max_count in MAX_ESSENTIAL_OBJECTS.items():
        obj_offsets[obj_name] = offset
        offset += max_count
    relevant_objects = set(MAX_ESSENTIAL_OBJECTS.keys())
    n_objects = 49
    n_features = 4
    envs = []

    try:
        envs = [_build_single_env(render_mode, render_oc_overlay) for _ in range(env_count)]

        while True:
            cmd, payload = conn.recv()

            if cmd == "close":
                conn.send(("ok", None))
                break

            if cmd == "reset":
                logic_states = []
                neural_states = []
                seeds = payload

                for env, seed in zip(envs, seeds):
                    obs, _ = env.reset(seed=seed)
                    logic_state, neural_state = _convert_state(
                        env.objects,
                        obs,
                        obj_offsets=obj_offsets,
                        relevant_objects=relevant_objects,
                        n_objects=n_objects,
                        n_features=n_features,
                    )
                    logic_states.append(logic_state)
                    neural_states.append(neural_state)

                conn.send(
                    (
                        "ok",
                        (
                            np.stack(logic_states, axis=0),
                            np.stack(neural_states, axis=0),
                        ),
                    )
                )
                continue

            if cmd == "step":
                actions = payload
                logic_states = []
                neural_states = []
                rewards = []
                truncations = []
                dones = []
                infos = []

                for env, action in zip(envs, actions):
                    obs, reward, truncation, done, info = env.step(int(action))
                    logic_state, neural_state = _convert_state(
                        env.objects,
                        obs,
                        obj_offsets=obj_offsets,
                        relevant_objects=relevant_objects,
                        n_objects=n_objects,
                        n_features=n_features,
                    )
                    logic_states.append(logic_state)
                    neural_states.append(neural_state)
                    rewards.append(float(reward))
                    truncations.append(bool(truncation))
                    dones.append(bool(done))
                    infos.append(info)

                conn.send(
                    (
                        "ok",
                        (
                            np.stack(logic_states, axis=0),
                            np.stack(neural_states, axis=0),
                            np.asarray(rewards, dtype=np.float32),
                            np.asarray(truncations, dtype=np.bool_),
                            np.asarray(dones, dtype=np.bool_),
                            infos,
                        ),
                    )
                )
                continue

            raise ValueError(f"Unknown command received by worker: {cmd}")
    except Exception:
        conn.send(("error", traceback.format_exc()))
    finally:
        for env in envs:
            try:
                env.close()
            except Exception:
                pass
        conn.close()


class MultiprocessKangarooEnv(VectorizedNudgeBaseEnv):
    """
    Kangaroo vectorized environment backed by multiple worker processes.

    This keeps the original environment semantics, but moves sampling work out of
    a single Python for-loop and returns batched numpy arrays so the training
    script can move data to GPU in one shot.
    """

    name = "kangaroo"
    pred2action = {
        "noop": 0,
        "fire": 1,
        "up": 2,
        "right": 3,
        "left": 4,
        "down": 5,
    }
    pred_names: Sequence

    def __init__(
        self,
        mode: str,
        n_envs: int,
        render_mode: str = "rgb_array",
        render_oc_overlay: bool = False,
        seed: int | None = None,
        num_workers: int = 0,
        start_method: str | None = None,
    ):
        super().__init__(mode)
        self.n_envs = n_envs
        self.n_actions = 6
        self.n_raw_actions = 18
        self.n_objects = 49
        self.n_features = 4
        self.seed = seed
        self.render_mode = render_mode
        self.render_oc_overlay = render_oc_overlay
        self.num_workers = _resolve_num_workers(num_workers, n_envs)
        self.start_method = start_method or _default_start_method()

        ctx = mp.get_context(self.start_method)
        self._worker_counts = _split_env_counts(self.n_envs, self.num_workers)
        self._workers = []
        self._parents = []
        self._closed = False

        next_seed = self.seed
        for env_count in self._worker_counts:
            parent_conn, child_conn = ctx.Pipe()
            worker_seed = next_seed
            if next_seed is not None:
                next_seed += env_count
            worker = ctx.Process(
                target=_worker_main,
                args=(
                    child_conn,
                    env_count,
                    worker_seed,
                    self.render_mode,
                    self.render_oc_overlay,
                ),
                daemon=True,
            )
            worker.start()
            child_conn.close()
            self._parents.append(parent_conn)
            self._workers.append(worker)

        atexit.register(self.close)

    def _recv(self, parent_conn):
        status, payload = parent_conn.recv()
        if status == "ok":
            return payload
        raise RuntimeError(f"Multiprocess Kangaroo worker failed:\n{payload}")

    def _seed_batches(self) -> List[List[int | None]]:
        if self.seed is None:
            return [[None] * env_count for env_count in self._worker_counts]

        batches = []
        next_seed = self.seed
        for env_count in self._worker_counts:
            batches.append(list(range(next_seed, next_seed + env_count)))
            next_seed += env_count
        return batches

    def reset(self):
        for parent_conn, seeds in zip(self._parents, self._seed_batches()):
            parent_conn.send(("reset", seeds))

        logic_batches = []
        neural_batches = []
        for parent_conn in self._parents:
            logic_state, neural_state = self._recv(parent_conn)
            logic_batches.append(logic_state)
            neural_batches.append(neural_state)

        return (
            np.concatenate(logic_batches, axis=0),
            np.concatenate(neural_batches, axis=0),
        )

    def step(self, actions, is_mapped: bool = False):
        del is_mapped

        if len(actions) != self.n_envs:
            raise ValueError(
                f"Invalid number of actions: n_actions is {len(actions)} and n_envs is {self.n_envs}"
            )

        actions = np.asarray(actions)
        cursor = 0
        for parent_conn, env_count in zip(self._parents, self._worker_counts):
            parent_conn.send(("step", actions[cursor : cursor + env_count]))
            cursor += env_count

        logic_batches = []
        neural_batches = []
        reward_batches = []
        truncation_batches = []
        done_batches = []
        infos = []

        for parent_conn in self._parents:
            logic_state, neural_state, rewards, truncations, dones, worker_infos = self._recv(
                parent_conn
            )
            logic_batches.append(logic_state)
            neural_batches.append(neural_state)
            reward_batches.append(rewards)
            truncation_batches.append(truncations)
            done_batches.append(dones)
            infos.extend(worker_infos)

        return (
            (
                np.concatenate(logic_batches, axis=0),
                np.concatenate(neural_batches, axis=0),
            ),
            np.concatenate(reward_batches, axis=0),
            np.concatenate(truncation_batches, axis=0),
            np.concatenate(done_batches, axis=0),
            infos,
        )

    def close(self):
        if self._closed:
            return

        self._closed = True
        for parent_conn in self._parents:
            try:
                parent_conn.send(("close", None))
            except Exception:
                pass

        for parent_conn in self._parents:
            try:
                parent_conn.recv()
            except Exception:
                pass
            try:
                parent_conn.close()
            except Exception:
                pass

        for worker in self._workers:
            worker.join(timeout=5)
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=1)

        self._parents.clear()
        self._workers.clear()
