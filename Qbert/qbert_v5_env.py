from collections import OrderedDict
from typing import Sequence

import torch as th
from hackatari.core import HackAtari
from nudge.env import NudgeBaseEnv

from blendrl.env_utils import make_env


QBERT_OBJECT_COUNTS = OrderedDict(
    [
        ("Player", 1),
        ("Cube", 21),
        ("Disk", 2),
        ("PurpleBall", 1),
        ("RedBall", 1),
        ("GreenBall", 1),
        ("Coily", 1),
        ("Sam", 1),
    ]
)


class QbertV5Env(NudgeBaseEnv):
    """Standalone BlendRL-style adapter for ALE/Qbert-v5.

    The logic state is an object-centered tensor with rows grouped by object
    category. Each row is [visible, x_center, y_center, status]. For cubes,
    status is a stable RGB bucket so rules/skill packages can detect cube
    progress. For all other objects, status is 1 when visible.
    """

    name = "qbert_v5"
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
        mode: str = "train",
        render_mode: str = "rgb_array",
        render_oc_overlay: bool = False,
        seed=None,
        apply_blendrl_wrappers: bool = True,
    ):
        super().__init__(mode)
        self.env = HackAtari(
            env_name="ALE/Qbert-v5",
            mode="ram",
            obs_mode="ori",
            render_mode=render_mode,
            render_oc_overlay=render_oc_overlay,
        )
        self._action_meanings = self._read_action_meanings()
        if apply_blendrl_wrappers:
            self.env._env = make_env(self.env._env)

        self.n_actions = 6
        self.n_raw_actions = 6
        self.n_objects = sum(QBERT_OBJECT_COUNTS.values())
        self.n_features = 4
        self.seed = seed

        self.obj_offsets = {}
        offset = 0
        for obj_name, max_count in QBERT_OBJECT_COUNTS.items():
            self.obj_offsets[obj_name] = offset
            offset += max_count
        self.relevant_objects = set(QBERT_OBJECT_COUNTS.keys())
        self.bboxes = th.zeros((self.n_objects, 4), dtype=th.int32)
        self.ocatari_state = None

    @property
    def action_meanings(self):
        return self._action_meanings

    def reset(self):
        raw_state, _ = self.env.reset(seed=self.seed)
        state = self.env.objects
        self.ocatari_state = state
        logic_state, neural_state = self.convert_state(state, raw_state)
        return logic_state.unsqueeze(0), neural_state

    def step(self, action, is_mapped: bool = False):
        if not is_mapped and not isinstance(action, int):
            action = int(action)
        raw_state, reward, truncations, done, infos = self.env.step(action)
        state = self.env.objects
        self.ocatari_state = state
        logic_state, neural_state = self.convert_state(state, raw_state)
        return (logic_state.unsqueeze(0), neural_state), reward, done, truncations, infos

    def extract_logic_state(self, input_state):
        state = th.zeros((self.n_objects, self.n_features), dtype=th.int32)
        self.bboxes = th.zeros((self.n_objects, 4), dtype=th.int32)
        obj_count = {k: 0 for k in QBERT_OBJECT_COUNTS}

        for obj in input_state:
            category = getattr(obj, "category", None)
            if category not in self.relevant_objects:
                continue
            if obj_count[category] >= QBERT_OBJECT_COUNTS[category]:
                continue

            idx = self.obj_offsets[category] + obj_count[category]
            center = getattr(obj, "center", (0, 0)) or (0, 0)
            xywh = getattr(obj, "xywh", (0, 0, 0, 0)) or (0, 0, 0, 0)
            status = self._object_status(obj)
            state[idx] = th.tensor([1, int(center[0]), int(center[1]), status])
            self.bboxes[idx] = th.tensor([int(v) for v in xywh])
            obj_count[category] += 1
        return state

    def extract_neural_state(self, raw_input_state):
        return th.as_tensor(raw_input_state, dtype=th.float32).unsqueeze(0)

    def _object_status(self, obj) -> int:
        category = getattr(obj, "category", None)
        if category == "Cube":
            rgb = getattr(obj, "rgb", None)
            if rgb is None:
                return 1
            return self._rgb_bucket(rgb)
        return 1

    @staticmethod
    def _rgb_bucket(rgb) -> int:
        r, g, b = [int(v) for v in rgb[:3]]
        return 1 + (r // 64) * 16 + (g // 64) * 4 + (b // 64)

    def _read_action_meanings(self):
        try:
            return self.env.unwrapped.get_action_meanings()
        except Exception:
            return ["NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN"]

    def close(self):
        self.env.close()
