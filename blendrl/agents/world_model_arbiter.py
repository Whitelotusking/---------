from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


BLEND_SOURCE = 0
LOGIC_SOURCE = 1
NEURAL_SOURCE = 2

ARB_SOURCE_NAMES = {
    BLEND_SOURCE: "blend",
    LOGIC_SOURCE: "logic",
    NEURAL_SOURCE: "neural",
}


@dataclass
class WorldModelArbiterConfig:
    enabled: bool = False
    planning_mode: str = "triggered"
    horizon: int = 5
    gamma: float = 0.99
    delta: float = 0.0
    logic_action_confidence_threshold: float = 0.8
    neural_override_threshold: float = 0.5
    warmup_steps: int = 250000
    state_loss_coef: float = 1.0
    neural_state_loss_coef: float = 1.0
    reward_loss_coef: float = 1.0
    done_loss_coef: float = 0.25
    reward_head_type: str = "scalar"
    reward_num_bins: int = 255
    reward_symlog_min: float = -20.0
    reward_symlog_max: float = 20.0


class VisualSymbolicWorldModelArbiter(nn.Module):
    """
    Learned dual-branch world model for arbitration.

    Inputs:
    - symbolic state (logic_state)
    - stacked 4-frame visual state (neural_state)
    - action

    Outputs:
    - next symbolic state
    - next visual state
    - shaped reward
    - termination probability

    The symbolic and visual inputs are encoded separately and are fused only
    inside the transition trunk. This keeps each modality stable on its own
    while still allowing cross-modal interaction in the dynamics model.
    """

    def __init__(
        self,
        num_objects,
        num_features,
        num_actions,
        neural_channels=4,
        neural_height=84,
        neural_width=84,
        logic_hidden_size=256,
        logic_latent_size=128,
        visual_latent_size=512,
        fusion_hidden_size=512,
        action_embedding_size=64,
        reward_head_type="scalar",
        reward_num_bins=255,
        reward_symlog_min=-20.0,
        reward_symlog_max=20.0,
    ):
        super().__init__()
        if reward_head_type not in {"scalar", "symlog_twohot"}:
            raise ValueError(
                "reward_head_type must be either 'scalar' or 'symlog_twohot'."
            )
        self.num_objects = num_objects
        self.num_features = num_features
        self.num_actions = num_actions
        self.reward_head_type = reward_head_type
        self.reward_num_bins = int(reward_num_bins)
        self.reward_symlog_min = float(reward_symlog_min)
        self.reward_symlog_max = float(reward_symlog_max)
        self.state_dim = num_objects * num_features
        self.neural_channels = neural_channels
        self.neural_height = neural_height
        self.neural_width = neural_width

        self.logic_encoder = nn.Sequential(
            nn.Linear(self.state_dim, logic_hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(logic_hidden_size, logic_latent_size),
            nn.ReLU(inplace=True),
        )
        self.visual_encoder = nn.Sequential(
            nn.Conv2d(neural_channels, 32, 8, stride=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, visual_latent_size),
            nn.ReLU(inplace=True),
        )
        self.action_embedding = nn.Embedding(num_actions, action_embedding_size)
        fusion_input_size = (
            logic_latent_size + visual_latent_size + action_embedding_size
        )
        self.dynamics = nn.Sequential(
            nn.Linear(fusion_input_size, fusion_hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(fusion_hidden_size, fusion_hidden_size),
            nn.ReLU(inplace=True),
        )
        self.logic_transition_head = nn.Sequential(
            nn.Linear(fusion_hidden_size + logic_latent_size, fusion_hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(fusion_hidden_size, self.state_dim),
        )
        self.visual_transition_head = nn.Sequential(
            nn.Linear(fusion_hidden_size + visual_latent_size, 64 * 7 * 7),
            nn.ReLU(inplace=True),
        )
        self.visual_decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 64, 3, stride=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, 8, stride=4),
            nn.Sigmoid(),
        )
        reward_output_size = (
            self.reward_num_bins if self.reward_head_type == "symlog_twohot" else 1
        )
        self.reward_head = nn.Linear(fusion_hidden_size, reward_output_size)
        self.done_head = nn.Linear(fusion_hidden_size, 1)

        feature_scale = torch.tensor([1.0, 160.0, 210.0, 4.0], dtype=torch.float32)
        feature_low = torch.tensor([0.0, 0.0, 0.0, -4.0], dtype=torch.float32)
        feature_high = torch.tensor([1.0, 160.0, 210.0, 4.0], dtype=torch.float32)
        self.register_buffer("feature_scale", feature_scale.view(1, 1, -1))
        self.register_buffer("feature_low", feature_low.view(1, 1, -1))
        self.register_buffer("feature_high", feature_high.view(1, 1, -1))
        reward_bins = torch.linspace(
            self.reward_symlog_min,
            self.reward_symlog_max,
            self.reward_num_bins,
            dtype=torch.float32,
        )
        self.register_buffer("reward_symlog_bins", reward_bins, persistent=False)

    def _clamp_actions(self, action):
        return action.long().clamp(min=0, max=self.num_actions - 1)

    def _normalize_logic_state(self, logic_state):
        return logic_state.float() / self.feature_scale

    def _denormalize_logic_state(self, logic_state_norm):
        logic_state = logic_state_norm * self.feature_scale
        return torch.maximum(
            torch.minimum(logic_state, self.feature_high), self.feature_low
        )

    def _normalize_neural_state(self, neural_state):
        return neural_state.float() / 255.0

    def _denormalize_neural_state(self, neural_state_norm):
        return neural_state_norm.clamp(0.0, 1.0) * 255.0

    def encode_logic_state(self, logic_state):
        logic_state_norm = self._normalize_logic_state(logic_state)
        return self.logic_encoder(logic_state_norm.view(-1, self.state_dim))

    def encode_visual_state(self, neural_state):
        neural_state_norm = self._normalize_neural_state(neural_state)
        return self.visual_encoder(neural_state_norm)

    def _compose_next_neural_state(self, neural_state_norm, next_frame_norm):
        return torch.cat([neural_state_norm[:, 1:], next_frame_norm], dim=1)

    @staticmethod
    def _symlog(value):
        return torch.sign(value) * torch.log1p(torch.abs(value))

    @staticmethod
    def _symexp(value):
        return torch.sign(value) * torch.expm1(torch.abs(value))

    def _decode_reward(self, reward_output):
        if self.reward_head_type == "scalar":
            return reward_output.squeeze(-1)
        probs = F.softmax(reward_output, dim=-1)
        symlog_reward = torch.sum(probs * self.reward_symlog_bins, dim=-1)
        return self._symexp(symlog_reward)

    def _twohot_symlog_target(self, reward_target):
        symlog_reward = self._symlog(reward_target.float()).clamp(
            self.reward_symlog_min, self.reward_symlog_max
        )
        bins = self.reward_symlog_bins
        scaled = (symlog_reward - bins[0]) / (bins[-1] - bins[0]).clamp_min(1e-8)
        scaled = scaled * (bins.numel() - 1)
        lower = scaled.floor().long().clamp(0, bins.numel() - 1)
        upper = (lower + 1).clamp(0, bins.numel() - 1)
        upper_weight = (scaled - lower.float()).clamp(0.0, 1.0)
        lower_weight = 1.0 - upper_weight
        target = torch.zeros(
            reward_target.shape + (bins.numel(),),
            device=reward_target.device,
            dtype=torch.float32,
        )
        target.scatter_add_(-1, lower.unsqueeze(-1), lower_weight.unsqueeze(-1))
        target.scatter_add_(-1, upper.unsqueeze(-1), upper_weight.unsqueeze(-1))
        return target

    def _transition_core(self, logic_state, neural_state, action, return_reward_output=False):
        action = self._clamp_actions(action)
        logic_state_norm = self._normalize_logic_state(logic_state)
        neural_state_norm = self._normalize_neural_state(neural_state)

        logic_latent = self.logic_encoder(logic_state_norm.view(-1, self.state_dim))
        visual_latent = self.visual_encoder(neural_state_norm)
        fused_hidden = self.dynamics(
            torch.cat(
                [logic_latent, visual_latent, self.action_embedding(action)], dim=1
            )
        )

        logic_delta_norm = self.logic_transition_head(
            torch.cat([fused_hidden, logic_latent], dim=1)
        ).view(-1, self.num_objects, self.num_features)
        next_logic_state_norm = logic_state_norm + logic_delta_norm

        visual_hidden = self.visual_transition_head(
            torch.cat([fused_hidden, visual_latent], dim=1)
        ).view(-1, 64, 7, 7)
        next_frame_norm = self.visual_decoder(visual_hidden)
        next_neural_state_norm = self._compose_next_neural_state(
            neural_state_norm, next_frame_norm
        )

        reward_output = self.reward_head(fused_hidden)
        reward = self._decode_reward(reward_output)
        done_logit = self.done_head(fused_hidden).squeeze(-1)
        if return_reward_output:
            return (
                next_logic_state_norm,
                next_neural_state_norm,
                reward,
                done_logit,
                reward_output,
            )
        return next_logic_state_norm, next_neural_state_norm, reward, done_logit

    def _reward_loss(self, reward_pred, reward_output, reward_target):
        if self.reward_head_type == "scalar":
            return F.smooth_l1_loss(reward_pred, reward_target.float())
        target = self._twohot_symlog_target(reward_target)
        log_probs = F.log_softmax(reward_output, dim=-1)
        return -(target * log_probs).sum(dim=-1).mean()

    def predict_transition(self, logic_state, neural_state, action):
        next_logic_state_norm, next_neural_state_norm, reward, done_logit = (
            self._transition_core(logic_state, neural_state, action)
        )
        next_logic_state = self._denormalize_logic_state(next_logic_state_norm)
        next_neural_state = self._denormalize_neural_state(next_neural_state_norm)
        return next_logic_state, next_neural_state, reward, done_logit

    def rollout_return(
        self,
        logic_state,
        neural_state,
        first_action,
        rollout_policy_fn,
        leaf_value_fn,
        horizon,
        gamma,
    ):
        if horizon <= 0:
            return leaf_value_fn(neural_state, logic_state)

        logic_state = logic_state.float()
        neural_state = neural_state.float()
        action = self._clamp_actions(first_action)
        batch_size = logic_state.size(0)
        alive = torch.ones(batch_size, device=logic_state.device)
        discount = torch.ones(batch_size, device=logic_state.device)
        total_return = torch.zeros(batch_size, device=logic_state.device)

        for step in range(horizon):
            logic_state, neural_state, reward, done_logit = self.predict_transition(
                logic_state, neural_state, action
            )
            done_prob = torch.sigmoid(done_logit)
            total_return = total_return + alive * discount * reward
            alive = alive * (1.0 - done_prob)
            discount = discount * gamma
            if step < horizon - 1:
                action = self._clamp_actions(
                    rollout_policy_fn(neural_state, logic_state)
                )

        total_return = total_return + alive * discount * leaf_value_fn(
            neural_state, logic_state
        )
        return total_return

    def compute_losses(
        self,
        logic_state,
        neural_state,
        action,
        next_logic_state,
        next_neural_state,
        reward_target,
        done_target,
        config: WorldModelArbiterConfig,
    ):
        (
            next_logic_state_norm_pred,
            next_neural_state_norm_pred,
            reward_pred,
            done_logit,
            reward_output,
        ) = self._transition_core(
            logic_state, neural_state, action, return_reward_output=True
        )
        next_logic_state_norm_target = self._normalize_logic_state(next_logic_state)
        next_neural_state_norm_target = self._normalize_neural_state(next_neural_state)

        logic_state_loss = F.smooth_l1_loss(
            next_logic_state_norm_pred, next_logic_state_norm_target
        )
        neural_state_loss = F.smooth_l1_loss(
            next_neural_state_norm_pred, next_neural_state_norm_target
        )
        reward_loss = self._reward_loss(reward_pred, reward_output, reward_target)
        done_loss = F.binary_cross_entropy_with_logits(
            done_logit, done_target.float()
        )

        total_loss = (
            config.state_loss_coef * logic_state_loss
            + config.neural_state_loss_coef * neural_state_loss
            + config.reward_loss_coef * reward_loss
            + config.done_loss_coef * done_loss
        )
        return {
            "total_loss": total_loss,
            "logic_state_loss": logic_state_loss,
            "neural_state_loss": neural_state_loss,
            "reward_loss": reward_loss,
            "done_loss": done_loss,
        }


# Backward-compatible alias for older imports.
SymbolicWorldModelArbiter = VisualSymbolicWorldModelArbiter
