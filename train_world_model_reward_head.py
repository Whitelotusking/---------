"""Train the fixed-policy world model with a switchable reward head.

This script keeps the original scalar reward head available, but defaults to
the Dreamer-style symlog two-hot reward head for reward-prediction experiments.
"""

from dataclasses import dataclass

import tyro

from train_world_model_fixed import Args as FixedWorldModelArgs
from train_world_model_fixed import main as run_fixed_world_model_training


@dataclass
class Args(FixedWorldModelArgs):
    world_model_reward_head_type: str = "symlog_twohot"
    """reward prediction head: scalar or symlog_twohot"""
    world_model_reward_num_bins: int = 127
    """number of symlog two-hot reward bins"""
    world_model_reward_symlog_min: float = -1.0
    """minimum symlog reward bin"""
    world_model_reward_symlog_max: float = 4.0
    """maximum symlog reward bin"""


if __name__ == "__main__":
    run_fixed_world_model_training(tyro.cli(Args))
