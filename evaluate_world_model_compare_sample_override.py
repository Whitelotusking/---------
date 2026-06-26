#!/usr/bin/env python3
"""Evaluate BlendRL with stochastic blend actions and deterministic WM overrides.

This entry point reuses evaluate_world_model_compare.py but replaces action
selection with:

- source == blend: sample from the BlendRL mixed action distribution.
- source == logic/neural: execute the world-model-selected argmax action.
"""

import torch
from torch.distributions.categorical import Categorical

import evaluate_world_model_compare as base
from blendrl.agents.world_model_arbiter import BLEND_SOURCE


def select_action(
    model,
    neural_state,
    logic_state,
    deterministic: bool,
    force_world_model_argmax: bool,
) -> torch.Tensor:
    """Sample blend decisions, but make world-model overrides deterministic."""
    if hasattr(model, "_compute_final_action_probs"):
        with torch.no_grad():
            action_probs, _, source_ids = model._compute_final_action_probs(
                neural_state, logic_state
            )
            sampled_actions = Categorical(action_probs).sample()
            argmax_actions = action_probs.argmax(dim=1)
            if source_ids is None:
                return sampled_actions.detach()
            blend_mask = source_ids.eq(BLEND_SOURCE)
            action = torch.where(blend_mask, sampled_actions, argmax_actions)
        return action.detach()

    # Fallback for non-BlendRL models: preserve stochastic policy evaluation.
    with torch.no_grad():
        action, _ = model.act(neural_state, logic_state)
    if not isinstance(action, torch.Tensor):
        action = torch.tensor(action)
    if action.ndim == 0:
        action = action.unsqueeze(0)
    return action.detach()


def main() -> None:
    base.select_action = select_action
    base.main()


if __name__ == "__main__":
    main()
