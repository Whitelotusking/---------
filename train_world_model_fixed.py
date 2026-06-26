import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
import yaml
from torch.utils.tensorboard import SummaryWriter

from alt_runtime import MultiprocessKangarooEnv
from blendrl.agents.blender_agent import BlenderActorCritic
from blendrl.agents.world_model_arbiter import WorldModelArbiterConfig
from blendrl.env_vectorized import VectorizedNudgeBaseEnv

OUT_PATH = Path(os.environ.get("BLENDRL_OUT_PATH", "out/02_world_model_training"))


@dataclass
class Args:
    base_run_path: str = (
        "out/01_blendrl_training/runs/"
        "kangaroo_softmax_blender_logic_lr_0.00025_llr_0.00025_"
        "blr_0.00025_gamma_0.99_bentcoef_0.01_numenvs_256_steps_128__0"
    )
    """path to the pretrained BlendRL run directory"""
    base_checkpoint_step: int = 15000000
    """checkpoint step from the base run used to collect fixed-policy trajectories"""
    total_timesteps: int = 1500000
    """number of fixed-policy environment transitions used to train the world model"""
    seed: int = 0
    """random seed"""
    torch_deterministic: bool = True
    """if toggled, cudnn.deterministic will be enabled"""
    cuda: bool = True
    """if toggled, cuda will be enabled when available"""
    num_envs: int = 32
    """number of vectorized environments used to collect world-model data"""
    num_steps: int = 128
    """number of rollout steps per collection iteration"""
    minibatch_size: int = 512
    """world-model minibatch size"""
    world_model_learning_rate: float = 1.0e-4
    """learning rate used to optimize the world model"""
    world_model_update_epochs: int = 4
    """number of optimization epochs over each collected rollout batch"""
    max_grad_norm: float = 0.5
    """maximum gradient norm"""
    save_every_steps: int = 500000
    """save a checkpoint every this many environment steps"""
    world_model_planning_mode: str = "triggered"
    """arbiter mode saved for later evaluation"""
    world_model_horizon: int = 5
    """arbiter rollout horizon used later at evaluation time"""
    world_model_delta: float = 0.0
    """minimum return margin required before overriding the blended action"""
    world_model_logic_action_confidence_threshold: float = 0.8
    """minimum logic confidence required before arbitration is allowed"""
    world_model_neural_override_threshold: float = 0.5
    """minimum neural blender weight required before the arbiter can trigger"""
    world_model_state_loss_coef: float = 1.0
    """loss weight for next symbolic-state prediction"""
    world_model_neural_state_loss_coef: float = 1.0
    """loss weight for next visual-state prediction"""
    world_model_reward_loss_coef: float = 1.0
    """loss weight for reward prediction"""
    world_model_done_loss_coef: float = 0.25
    """loss weight for done prediction"""
    world_model_reward_head_type: str = "scalar"
    """reward prediction head: scalar or symlog_twohot"""
    world_model_reward_num_bins: int = 255
    """number of symlog two-hot reward bins"""
    world_model_reward_symlog_min: float = -20.0
    """minimum symlog reward bin"""
    world_model_reward_symlog_max: float = 20.0
    """maximum symlog reward bin"""
    mp_num_workers: int = 0
    """number of worker processes for multiprocessing backend; 0 picks an automatic value"""
    mp_start_method: str = ""
    """multiprocessing start method; blank uses the backend default"""


def build_world_model_config(args: Args, gamma: float) -> WorldModelArbiterConfig:
    return WorldModelArbiterConfig(
        enabled=True,
        planning_mode=args.world_model_planning_mode,
        horizon=args.world_model_horizon,
        gamma=gamma,
        delta=args.world_model_delta,
        logic_action_confidence_threshold=(
            args.world_model_logic_action_confidence_threshold
        ),
        neural_override_threshold=args.world_model_neural_override_threshold,
        warmup_steps=args.total_timesteps + 1,
        state_loss_coef=args.world_model_state_loss_coef,
        neural_state_loss_coef=args.world_model_neural_state_loss_coef,
        reward_loss_coef=args.world_model_reward_loss_coef,
        done_loss_coef=args.world_model_done_loss_coef,
        reward_head_type=args.world_model_reward_head_type,
        reward_num_bins=args.world_model_reward_num_bins,
        reward_symlog_min=args.world_model_reward_symlog_min,
        reward_symlog_max=args.world_model_reward_symlog_max,
    )


def resolve_mp_worker_count(num_envs: int, requested_workers: int) -> int:
    if requested_workers > 0:
        return min(requested_workers, num_envs)
    cpu_count = os.cpu_count() or 1
    return max(1, min(num_envs, 16, cpu_count))


def build_vectorized_env(args: Args, base_config: dict, resolved_mp_workers: int):
    env_name = base_config.get("env_name", "")
    if env_name == "kangaroo":
        return MultiprocessKangarooEnv(
            mode=base_config["algorithm"],
            n_envs=args.num_envs,
            seed=args.seed,
            num_workers=resolved_mp_workers,
            start_method=args.mp_start_method or None,
        )
    return VectorizedNudgeBaseEnv.from_name(
        env_name, n_envs=args.num_envs, mode=base_config["algorithm"], seed=args.seed
    )


def freeze_policy_modules(agent: BlenderActorCritic):
    modules = [
        agent.visual_neural_actor,
        agent.logic_actor,
        agent.logic_critic,
        agent.blender,
    ]
    for module in modules:
        module.eval()
        for param in module.parameters():
            param.requires_grad = False


def save_run_config(path: Path, base_config: dict, args: Args):
    payload = dict(base_config)
    payload.update(vars(args))
    payload["use_world_model_arbiter"] = True
    payload["world_model_training_mode"] = "fixed_policy_streaming"
    with open(path, "w", encoding="utf-8") as handle:
        yaml.dump(payload, handle)


def main(args: Optional[Args] = None):
    if args is None:
        args = tyro.cli(Args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    base_run_path = Path(args.base_run_path)
    base_config_path = base_run_path / "config.yaml"
    base_checkpoint_path = (
        base_run_path / "checkpoints" / f"step_{args.base_checkpoint_step}.pth"
    )
    if not base_config_path.exists():
        raise FileNotFoundError(f"Base config not found: {base_config_path}")
    if not base_checkpoint_path.exists():
        raise FileNotFoundError(f"Base checkpoint not found: {base_checkpoint_path}")

    with open(base_config_path, "r", encoding="utf-8") as handle:
        base_config = yaml.load(handle, Loader=yaml.Loader)

    world_model_config = build_world_model_config(args, gamma=base_config["gamma"])

    run_name = (
        f"{Path(args.base_run_path).name}_wm_fixed_ckpt_{args.base_checkpoint_step}"
        f"_collect_{args.total_timesteps}_envs_{args.num_envs}_seed_{args.seed}"
        f"_reward_{args.world_model_reward_head_type}"
    )
    experiment_dir = OUT_PATH / "world_model_runs" / run_name
    checkpoint_dir = experiment_dir / "checkpoints"
    writer_dir = experiment_dir / "tensorboard"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    writer_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(writer_dir)

    resolved_mp_workers = resolve_mp_worker_count(args.num_envs, args.mp_num_workers)
    envs = build_vectorized_env(args, base_config, resolved_mp_workers)
    env_is_mp = base_config.get("env_name", "") == "kangaroo"
    if env_is_mp:
        print(
            f"Using Kangaroo multiprocessing backend with {resolved_mp_workers} worker processes"
        )
    agent = BlenderActorCritic(
        envs,
        base_config["rules"],
        base_config["actor_mode"],
        base_config["blender_mode"],
        base_config["blend_function"],
        base_config.get("reasoner", "nsfr"),
        device,
        world_model_arbiter_config=world_model_config,
    ).to(device)

    state_dict = torch.load(base_checkpoint_path, map_location="cpu")
    incompatible = agent.load_state_dict(state_dict, strict=False)
    print(f"Loaded base policy from {base_checkpoint_path}")
    if incompatible.missing_keys:
        print("Missing keys while loading base checkpoint:")
        for key in incompatible.missing_keys:
            print(f"  {key}")
    if incompatible.unexpected_keys:
        print("Unexpected keys while loading base checkpoint:")
        for key in incompatible.unexpected_keys:
            print(f"  {key}")

    if agent.world_model_arbiter is None:
        raise RuntimeError("World model arbiter module was not created.")

    freeze_policy_modules(agent)
    agent.set_world_model_arbiter_active(False)

    optimizer = optim.Adam(
        agent.world_model_arbiter.parameters(),
        lr=args.world_model_learning_rate,
        eps=1e-5,
    )

    observation_space = (4, 84, 84)
    logic_observation_space = (envs.n_objects, envs.n_features)
    batch_size = args.num_envs * args.num_steps

    global_step = 0
    next_save_step = args.save_every_steps
    start_time = time.time()
    next_logic_obs, next_obs = envs.reset()
    next_logic_obs = torch.as_tensor(next_logic_obs, device=device)
    next_obs = torch.as_tensor(next_obs, device=device)
    next_done = torch.zeros(args.num_envs, device=device)

    save_run_config(experiment_dir / "config.yaml", base_config, args)

    while global_step < args.total_timesteps:
        steps_this_iter = min(args.num_steps, (args.total_timesteps - global_step) // args.num_envs)
        if steps_this_iter <= 0:
            steps_this_iter = 1
        logic_obs = torch.zeros(
            (steps_this_iter, args.num_envs) + logic_observation_space,
            dtype=torch.int16,
        )
        obs = torch.zeros(
            (steps_this_iter, args.num_envs) + observation_space,
            dtype=torch.uint8,
        )
        next_logic_targets = torch.zeros_like(logic_obs)
        next_obs_targets = torch.zeros_like(obs)
        actions = torch.zeros((steps_this_iter, args.num_envs), dtype=torch.long)
        rewards = torch.zeros((steps_this_iter, args.num_envs), dtype=torch.float32)
        next_dones = torch.zeros((steps_this_iter, args.num_envs), dtype=torch.float32)

        for step in range(steps_this_iter):
            obs[step] = next_obs.detach().cpu().clamp(0, 255).to(torch.uint8)
            logic_obs[step] = next_logic_obs.detach().cpu().to(torch.int16)

            with torch.no_grad():
                action, _, _, _, _ = agent.get_action_and_value(next_obs, next_logic_obs)
            actions[step] = action.detach().cpu().long()

            (new_logic_obs, new_obs), reward, terminations, truncations, infos = envs.step(
                action.cpu().numpy()
            )
            terminations = np.asarray(terminations, dtype=np.bool_)
            truncations = np.asarray(truncations, dtype=np.bool_)
            done_array = np.logical_or(terminations, truncations)
            next_logic_targets[step] = torch.as_tensor(new_logic_obs).cpu().to(torch.int16)
            next_obs_targets[step] = (
                torch.as_tensor(new_obs).cpu().clamp(0, 255).to(torch.uint8)
            )
            rewards[step] = torch.as_tensor(reward, dtype=torch.float32)
            next_dones[step] = torch.as_tensor(done_array, dtype=torch.float32)

            next_logic_obs = torch.as_tensor(new_logic_obs, device=device).float()
            next_obs = torch.as_tensor(new_obs, device=device)
            next_done = torch.as_tensor(done_array, dtype=torch.float32, device=device)
            global_step += args.num_envs

        b_obs = obs.reshape((-1,) + observation_space)
        b_logic_obs = logic_obs.reshape((-1,) + logic_observation_space)
        b_next_obs = next_obs_targets.reshape((-1,) + observation_space)
        b_next_logic_obs = next_logic_targets.reshape((-1,) + logic_observation_space)
        b_actions = actions.reshape(-1)
        b_rewards = rewards.reshape(-1)
        b_next_dones = next_dones.reshape(-1)

        wm_total_loss = 0.0
        wm_logic_state_loss = 0.0
        wm_neural_state_loss = 0.0
        wm_reward_loss = 0.0
        wm_done_loss = 0.0
        wm_updates = 0

        wm_inds = np.arange(b_actions.shape[0])
        for _ in range(args.world_model_update_epochs):
            np.random.shuffle(wm_inds)
            for start in range(0, b_actions.shape[0], args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = wm_inds[start:end]
                if len(mb_inds) == 0:
                    continue
                wm_losses = agent.world_model_arbiter.compute_losses(
                    logic_state=b_logic_obs[mb_inds].to(device),
                    neural_state=b_obs[mb_inds].to(device),
                    action=b_actions[mb_inds].to(device),
                    next_logic_state=b_next_logic_obs[mb_inds].to(device),
                    next_neural_state=b_next_obs[mb_inds].to(device),
                    reward_target=b_rewards[mb_inds].to(device),
                    done_target=b_next_dones[mb_inds].to(device),
                    config=world_model_config,
                )
                optimizer.zero_grad()
                wm_losses["total_loss"].backward()
                nn.utils.clip_grad_norm_(
                    agent.world_model_arbiter.parameters(), args.max_grad_norm
                )
                optimizer.step()

                wm_total_loss += float(wm_losses["total_loss"].item())
                wm_logic_state_loss += float(wm_losses["logic_state_loss"].item())
                wm_neural_state_loss += float(wm_losses["neural_state_loss"].item())
                wm_reward_loss += float(wm_losses["reward_loss"].item())
                wm_done_loss += float(wm_losses["done_loss"].item())
                wm_updates += 1

        if wm_updates > 0:
            wm_total_loss /= wm_updates
            wm_logic_state_loss /= wm_updates
            wm_neural_state_loss /= wm_updates
            wm_reward_loss /= wm_updates
            wm_done_loss /= wm_updates

        sps = int(global_step / max(time.time() - start_time, 1e-6))
        print(
            f"global_step={global_step} "
            f"wm_total={wm_total_loss:.4f} "
            f"logic={wm_logic_state_loss:.4f} "
            f"visual={wm_neural_state_loss:.4f} "
            f"reward={wm_reward_loss:.4f} "
            f"done={wm_done_loss:.4f} "
            f"SPS={sps}"
        )

        writer.add_scalar("losses/world_model_total_loss", wm_total_loss, global_step)
        writer.add_scalar(
            "losses/world_model_logic_state_loss", wm_logic_state_loss, global_step
        )
        writer.add_scalar(
            "losses/world_model_neural_state_loss", wm_neural_state_loss, global_step
        )
        writer.add_scalar("losses/world_model_reward_loss", wm_reward_loss, global_step)
        writer.add_scalar("losses/world_model_done_loss", wm_done_loss, global_step)
        writer.add_scalar("charts/SPS", sps, global_step)

        if global_step >= next_save_step or global_step >= args.total_timesteps:
            checkpoint_path = checkpoint_dir / f"step_{global_step}.pth"
            agent.save(checkpoint_path, checkpoint_dir, [], [], [])
            print(f"Saved world-model checkpoint to {checkpoint_path}")
            next_save_step += args.save_every_steps

    envs.close()
    writer.close()


if __name__ == "__main__":
    main()
