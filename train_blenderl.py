import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter


# added
from blendrl.agents.blender_agent import BlenderActorCritic
from blendrl.agents.world_model_arbiter import WorldModelArbiterConfig
from blendrl.env_vectorized import VectorizedNudgeBaseEnv
from alt_runtime import MultiprocessKangarooEnv, MultiprocessSeaquestEnv
from nudge.utils import save_hyperparams
import os
import sys
import time
from pathlib import Path

import pickle
import random
import numpy as np
from rtpt import RTPT

from nudge.utils import load_model_train

# Log in to your W&B account
import wandb

OUT_PATH = Path(os.environ.get("BLENDRL_OUT_PATH", "out/01_blendrl_training"))
IN_PATH = Path("in/")

torch.set_num_threads(5)


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 0
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "blendeRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    # Algorithm specific arguments
    env_id: str = "Seaquest-v4"
    """the id of the environment"""
    total_timesteps: int = 60000000
    """total timesteps of the experiments"""
    num_envs: int = 20
    """the number of parallel game environments"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 10
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.1
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.01
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL divergence threshold"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""

    # added
    env_name: str = "seaquest"
    """the name of the environment"""
    algorithm: str = "blender"
    """the algorithm used in the agent"""
    blender_mode: str = "logic"
    """the mode for the blend (logic or neural)"""
    blend_function: str = "softmax"
    """the function to blend the neural and logic agents: softmax or gumbel_softmax"""
    actor_mode: str = "hybrid"
    """the mode for the agent"""
    rules: str = "default"
    """the ruleset used in the agent"""
    save_steps: int = 5000000
    """the number of steps to save models"""
    pretrained: bool = False
    """to use pretrained neural agent"""
    joint_training: bool = False
    """jointly train neural actor and logic actor and blender"""
    learning_rate: float = 2.5e-4
    """the learning rate of the optimizer (neural)"""
    logic_learning_rate: float = 2.5e-4
    """the learning rate of the optimizer (logic)"""
    blender_learning_rate: float = 2.5e-4
    """the learning rate of the optimizer (blender)"""
    blend_ent_coef: float = 0.01
    """coefficient of the blend entropy"""
    recover: bool = False
    """recover the training from the last checkpoint"""
    reasoner: str = "nsfr"
    """the reasoner used in the agent; nsfr or neumann"""
    use_world_model_arbiter: bool = False
    """enable the learned visual-symbolic world-model arbiter"""
    world_model_checkpoint: str = ""
    """optional checkpoint whose world_model_arbiter weights are loaded before training"""
    world_model_freeze: bool = False
    """freeze a loaded world-model arbiter instead of updating it online"""
    world_model_learning_rate: float = 1.0e-4
    """the learning rate of the world-model arbiter"""
    world_model_update_epochs: int = 2
    """number of world-model updates per PPO iteration"""
    world_model_warmup_steps: int = 250000
    """number of environment steps to collect before enabling arbitration"""
    world_model_planning_mode: str = "triggered"
    """arbiter mode: triggered keeps old rules, always_plan plans on every branch disagreement"""
    world_model_horizon: int = 5
    """short-horizon rollout depth used by the arbiter"""
    world_model_delta: float = 0.0
    """minimum score margin before overriding the original blended policy"""
    world_model_logic_action_confidence_threshold: float = 0.8
    """minimum logic action confidence required before arbitration is allowed"""
    world_model_neural_override_threshold: float = 0.5
    """minimum neural blender weight required before the arbiter is triggered"""
    world_model_state_loss_coef: float = 1.0
    """loss weight for next symbolic-state prediction"""
    world_model_neural_state_loss_coef: float = 1.0
    """loss weight for next visual-state prediction"""
    world_model_reward_loss_coef: float = 1.0
    """loss weight for reward prediction"""
    world_model_done_loss_coef: float = 0.25
    """loss weight for done prediction"""
    world_model_reward_head_type: str = "scalar"
    """reward prediction head used by the world-model arbiter: scalar or symlog_twohot"""
    world_model_reward_num_bins: int = 255
    """number of reward bins when using symlog_twohot reward head"""
    world_model_reward_symlog_min: float = -20.0
    """minimum symlog reward bin"""
    world_model_reward_symlog_max: float = 20.0
    """maximum symlog reward bin"""
    mp_num_workers: int = 0
    """number of worker processes for fast multiprocessing backends; 0 picks an automatic value"""
    mp_start_method: str = ""
    """multiprocessing start method for the Kangaroo fast backend; blank uses the backend default"""


def resolve_mp_worker_count(num_envs: int, requested_workers: int) -> int:
    if requested_workers > 0:
        return min(requested_workers, num_envs)

    cpu_count = os.cpu_count() or 1
    return max(1, min(num_envs, 16, cpu_count))


def build_vectorized_env(args: Args, resolved_mp_workers: int):
    if args.env_name == "kangaroo":
        return MultiprocessKangarooEnv(
            mode=args.algorithm,
            n_envs=args.num_envs,
            seed=args.seed,
            num_workers=resolved_mp_workers,
            start_method=args.mp_start_method or None,
        )
    if args.env_name == "seaquest":
        return MultiprocessSeaquestEnv(
            mode=args.algorithm,
            n_envs=args.num_envs,
            seed=args.seed,
            num_workers=resolved_mp_workers,
            start_method=args.mp_start_method or None,
        )

    return VectorizedNudgeBaseEnv.from_name(
        args.env_name, n_envs=args.num_envs, mode=args.algorithm, seed=args.seed
    )


def load_world_model_arbiter_checkpoint(agent, checkpoint_path: str, device):
    checkpoint = Path(checkpoint_path)
    if not checkpoint.exists():
        raise FileNotFoundError(f"World-model checkpoint not found: {checkpoint}")
    if agent.world_model_arbiter is None:
        raise ValueError(
            "--world-model-checkpoint requires --use-world-model-arbiter true"
        )

    state_dict = torch.load(checkpoint, map_location="cpu")
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]

    prefix = "world_model_arbiter."
    arbiter_state_dict = {
        key[len(prefix) :]: value
        for key, value in state_dict.items()
        if key.startswith(prefix)
    }
    if not arbiter_state_dict:
        arbiter_state_dict = state_dict

    missing, unexpected = agent.world_model_arbiter.load_state_dict(
        arbiter_state_dict, strict=True
    )
    if missing or unexpected:
        raise RuntimeError(
            "Could not load world-model arbiter checkpoint cleanly: "
            f"missing={missing}, unexpected={unexpected}"
        )
    agent.world_model_arbiter.to(device)
    print(f"Loaded world-model arbiter from {checkpoint}")


def to_device_tensor(value, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(value, device=device, dtype=torch.float32)


def main():

    args = tyro.cli(Args)
    if args.world_model_checkpoint and not args.use_world_model_arbiter:
        raise ValueError(
            "--world-model-checkpoint requires --use-world-model-arbiter true"
        )
    if args.world_model_freeze and not args.world_model_checkpoint:
        raise ValueError(
            "--world-model-freeze true requires --world-model-checkpoint"
        )
    rtpt = RTPT(
        name_initials="HS",
        experiment_name="BlendeRL",
        max_iterations=int(args.total_timesteps / args.save_steps),
    )
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    resolved_mp_workers = resolve_mp_worker_count(args.num_envs, args.mp_num_workers)
    model_description = "{}_blender_{}".format(args.blend_function, args.blender_mode)
    backend_description = ""
    if args.env_name in {"kangaroo", "seaquest"}:
        backend_description = f"backend_mp_workers_{resolved_mp_workers}_"
    learning_description = f"lr_{args.learning_rate}_llr_{args.logic_learning_rate}_blr_{args.blender_learning_rate}_gamma_{args.gamma}_bentcoef_{args.blend_ent_coef}_numenvs_{args.num_envs}_steps_{args.num_steps}_{backend_description}"
    run_name = f"{args.env_name}_{model_description}_{learning_description}_{args.seed}"
    if args.track:
        wandb.init(
            project=args.wandb_project_name + "_" + args.env_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )

    # for logging and model saving
    experiment_dir = OUT_PATH / "runs" / run_name  # / now.strftime("%y-%m-%d-%H-%M")
    checkpoint_dir = experiment_dir / "checkpoints"
    writer_base_dir = OUT_PATH / "tensorboard"  # Path("tensorboard")
    writer_dir = writer_base_dir / run_name
    image_dir = experiment_dir / "images"
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(writer_dir, exist_ok=True)

    writer = SummaryWriter(writer_dir)
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s"
        % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    envs = build_vectorized_env(args, resolved_mp_workers)
    if args.env_name in {"kangaroo", "seaquest"}:
        print(
            f"Using {args.env_name} multiprocessing backend with {resolved_mp_workers} worker processes"
        )

    world_model_arbiter_config = WorldModelArbiterConfig(
        enabled=args.use_world_model_arbiter,
        planning_mode=args.world_model_planning_mode,
        horizon=args.world_model_horizon,
        gamma=args.gamma,
        delta=args.world_model_delta,
        logic_action_confidence_threshold=args.world_model_logic_action_confidence_threshold,
        neural_override_threshold=args.world_model_neural_override_threshold,
        warmup_steps=args.world_model_warmup_steps,
        state_loss_coef=args.world_model_state_loss_coef,
        neural_state_loss_coef=args.world_model_neural_state_loss_coef,
        reward_loss_coef=args.world_model_reward_loss_coef,
        done_loss_coef=args.world_model_done_loss_coef,
        reward_head_type=args.world_model_reward_head_type,
        reward_num_bins=args.world_model_reward_num_bins,
        reward_symlog_min=args.world_model_reward_symlog_min,
        reward_symlog_max=args.world_model_reward_symlog_max,
    )
    agent = BlenderActorCritic(
        envs,
        args.rules,
        args.actor_mode,
        args.blender_mode,
        args.blend_function,
        args.reasoner,
        device,
        world_model_arbiter_config=world_model_arbiter_config,
    )
    if args.world_model_checkpoint:
        load_world_model_arbiter_checkpoint(
            agent, args.world_model_checkpoint, device=device
        )
        if args.world_model_freeze:
            for parameter in agent.world_model_arbiter.parameters():
                parameter.requires_grad_(False)
            agent.world_model_arbiter.eval()
            print("World-model arbiter is frozen during policy training.")
    if args.pretrained:
        # load neural agent weights
        agent.visual_neural_actor.load_state_dict(
            torch.load("models/neural_ppo_agent_Seaquest-v4.pth")
        )
        print("Pretrained neural agent loaded!!!")
        agent.to(device)

    if args.recover:
        # load saved agent with the most recent step
        agent, most_recent_step = load_model_train(
            experiment_dir, n_envs=args.num_envs, device=device
        )
        # load training logs
        with open(checkpoint_dir / "training_log.pkl", "rb") as f:
            (
                episodic_returns,
                episodic_lengths,
                value_losses,
                policy_losses,
                entropies,
                blend_entropies,
            ) = pickle.load(f)
    else:
        episodic_returns = []
        episodic_lengths = []
        value_losses = []
        policy_losses = []
        entropies = []
        blend_entropies = []

    # rewards actually used to train modes
    episodic_game_returns = torch.zeros((args.num_envs)).to(device)

    agent._print()
    if args.track:
        watched_modules = [
            agent.logic_actor,
            agent.logic_critic,
            agent.visual_neural_actor,
            agent.blender,
        ]
        if agent.world_model_arbiter is not None:
            watched_modules.append(agent.world_model_arbiter)
        wandb.watch(watched_modules)  # , log="all")

    rtpt.start()
    optimizer = optim.Adam(
        [
            {
                "params": agent.visual_neural_actor.parameters(),
                "lr": args.learning_rate,
            },
            {"params": agent.logic_actor.parameters(), "lr": args.logic_learning_rate},
            {"params": agent.logic_critic.parameters(), "lr": args.learning_rate},
            {"params": agent.blender.parameters(), "lr": args.blender_learning_rate},
        ],
        lr=args.learning_rate,
        eps=1e-5,
    )
    world_model_optimizer = None
    if agent.world_model_arbiter is not None and not args.world_model_freeze:
        world_model_optimizer = optim.Adam(
            agent.world_model_arbiter.parameters(),
            lr=args.world_model_learning_rate,
            eps=1e-5,
        )

    # ALGO Logic: Storage setup
    observation_space = (4, 84, 84)
    # logic_observation_space = (84, 51, 4)
    logic_observation_space = (envs.n_objects, 4)
    # logic_observation_space = (84, 43, 4)
    action_space = ()
    obs = torch.zeros((args.num_steps, args.num_envs) + observation_space).to(device)
    logic_obs = torch.zeros(
        (args.num_steps, args.num_envs) + logic_observation_space
    ).to(device)
    next_logic_targets = torch.zeros_like(logic_obs).to(device)
    next_obs_targets = torch.zeros_like(obs).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + action_space).to(device)
    arbiter_sources = torch.zeros(
        (args.num_steps, args.num_envs), dtype=torch.long, device=device
    )
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    next_dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    save_step_bar = 0  # args.save_steps
    if args.recover:
        global_step = most_recent_step
        save_step_bar = most_recent_step + args.save_steps
    start_iteration = global_step // args.batch_size + 1
    start_time = time.time()
    next_logic_obs, next_obs = envs.reset()  # (seed=seed)
    next_logic_obs = to_device_tensor(next_logic_obs, device)
    next_obs = to_device_tensor(next_obs, device)
    next_done = torch.zeros(args.num_envs, device=device)

    for iteration in range(start_iteration, args.num_iterations + 1):
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        arbiter_trigger_count = 0
        arbiter_logic_override_count = 0
        arbiter_neural_override_count = 0

        for step in range(0, args.num_steps):
            # update rtpt
            global_step += args.num_envs
            agent.set_world_model_arbiter_active(
                args.use_world_model_arbiter
                and global_step >= args.world_model_warmup_steps
            )
            obs[step] = next_obs
            # print(logic_obs.shape)
            # print(next_logic_obs.shape)
            logic_obs[step] = next_logic_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                # next_obs: (1, 4, 84, 84)
                # next_logic_obs: (1, 84, 51, 4)
                action, logprob, _, _, value = agent.get_action_and_value(
                    next_obs, next_logic_obs
                )
                values[step] = value.flatten()
                arbiter_stats = agent.get_last_arbiter_stats()
                source_ids = arbiter_stats.get("source_ids")
                if source_ids is not None:
                    source_ids = source_ids.to(device)
                    arbiter_sources[step] = source_ids
                    arbiter_logic_override_count += int((source_ids == 1).sum().item())
                    arbiter_neural_override_count += int(
                        (source_ids == 2).sum().item()
                    )
                trigger_mask = arbiter_stats.get("trigger_mask")
                if trigger_mask is not None:
                    arbiter_trigger_count += int(trigger_mask.sum().item())
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            (next_logic_obs, next_obs), reward, terminations, truncations, infos = (
                envs.step(action.cpu().numpy())
            )
            terminations = np.asarray(terminations, dtype=np.bool_)
            truncations = np.asarray(truncations, dtype=np.bool_)
            next_done = np.logical_or(terminations, truncations)
            reward_tensor = to_device_tensor(reward, device).view(-1)
            rewards[step] = reward_tensor
            next_obs, next_logic_obs, next_done = (
                to_device_tensor(next_obs, device),
                to_device_tensor(next_logic_obs, device),
                to_device_tensor(next_done, device),
            )
            next_logic_targets[step] = next_logic_obs
            next_obs_targets[step] = next_obs
            next_dones[step] = next_done

            episodic_game_returns += reward_tensor

            for k, info in enumerate(infos):
                if "episode" in info:
                    print(
                        f"env={k}, global_step={global_step}, episodic_game_return={np.round(episodic_game_returns[k].detach().cpu().numpy(), 2)}, episodic_return={info['episode']['r']}, episodic_length={info['episode']['l']}"
                    )
                    writer.add_scalar(
                        "charts/episodic_return", info["episode"]["r"], global_step
                    )
                    writer.add_scalar(
                        "charts/episodic_length", info["episode"]["l"], global_step
                    )
                    episodic_returns.append(info["episode"]["r"])
                    episodic_lengths.append(info["episode"]["l"])

                    # save the game reward and reset
                    writer.add_scalar(
                        "charts/episodic_game_return",
                        episodic_game_returns[k],
                        global_step,
                    )
                    episodic_game_returns[k] = 0
                    print("Environment {} has been reset".format(k))

            # Save the model
            if global_step > save_step_bar:
                rtpt.step()
                checkpoint_path = checkpoint_dir / f"step_{save_step_bar}.pth"
                agent.save(checkpoint_path, checkpoint_dir, [], [], [])
                print("\nSaved model at:", checkpoint_path)

                # save hyper params
                save_hyperparams(
                    args=args,  # signature(main),
                    # local_scope=locals(),
                    save_path=experiment_dir / "config.yaml",
                    print_summary=True,
                )

                # save training data
                training_log = (
                    episodic_returns,
                    episodic_lengths,
                    value_losses,
                    policy_losses,
                    entropies,
                    blend_entropies,
                )
                with open(checkpoint_dir / "training_log.pkl", "wb") as f:
                    pickle.dump(training_log, f)

                # increase the updated bar
                save_step_bar += args.save_steps

        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs, next_logic_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = (
                    rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                )
                advantages[t] = lastgaelam = (
                    delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                )
            returns = advantages + values

        # flatten the batch
        b_obs = obs.reshape((-1,) + observation_space)
        b_next_obs = next_obs_targets.reshape((-1,) + observation_space)
        b_logic_obs = logic_obs.reshape((-1,) + logic_observation_space)
        b_next_logic_obs = next_logic_targets.reshape((-1,) + logic_observation_space)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + action_space)
        b_arbiter_sources = arbiter_sources.reshape(-1)
        b_rewards = rewards.reshape(-1)
        b_next_dones = next_dones.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]
                # print(b_obs[mb_inds])
                _, newlogprob, entropy, blend_entropy, newvalue = (
                    agent.get_action_and_value(
                        b_obs[mb_inds],
                        b_logic_obs[mb_inds],
                        b_actions.long()[mb_inds],
                        arbiter_source=b_arbiter_sources[mb_inds],
                    )
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [
                        ((ratio - 1.0).abs() > args.clip_coef).float().mean().item()
                    ]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                        mb_advantages.std() + 1e-8
                    )

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(
                    ratio, 1 - args.clip_coef, 1 + args.clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                blend_entropy_loss = blend_entropy.mean()
                # __import__('ipdb').set_trace()
                joint_entropy_loss = (
                    -args.ent_coef * entropy_loss
                    - args.blend_ent_coef * blend_entropy_loss
                )
                loss = pg_loss + joint_entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward(retain_graph=True)
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        world_model_total_loss = 0.0
        world_model_logic_state_loss = 0.0
        world_model_neural_state_loss = 0.0
        world_model_reward_loss = 0.0
        world_model_done_loss = 0.0
        world_model_updates = 0
        if world_model_optimizer is not None:
            wm_inds = np.arange(args.batch_size)
            for _ in range(args.world_model_update_epochs):
                np.random.shuffle(wm_inds)
                for start in range(0, args.batch_size, args.minibatch_size):
                    end = start + args.minibatch_size
                    mb_inds = wm_inds[start:end]
                    wm_losses = agent.world_model_arbiter.compute_losses(
                        logic_state=b_logic_obs[mb_inds],
                        neural_state=b_obs[mb_inds],
                        action=b_actions.long()[mb_inds],
                        next_logic_state=b_next_logic_obs[mb_inds],
                        next_neural_state=b_next_obs[mb_inds],
                        reward_target=b_rewards[mb_inds],
                        done_target=b_next_dones[mb_inds],
                        config=world_model_arbiter_config,
                    )
                    world_model_optimizer.zero_grad()
                    wm_losses["total_loss"].backward()
                    nn.utils.clip_grad_norm_(
                        agent.world_model_arbiter.parameters(), args.max_grad_norm
                    )
                    world_model_optimizer.step()

                    world_model_total_loss += float(wm_losses["total_loss"].item())
                    world_model_logic_state_loss += float(
                        wm_losses["logic_state_loss"].item()
                    )
                    world_model_neural_state_loss += float(
                        wm_losses["neural_state_loss"].item()
                    )
                    world_model_reward_loss += float(wm_losses["reward_loss"].item())
                    world_model_done_loss += float(wm_losses["done_loss"].item())
                    world_model_updates += 1

        if world_model_updates > 0:
            world_model_total_loss /= world_model_updates
            world_model_logic_state_loss /= world_model_updates
            world_model_neural_state_loss /= world_model_updates
            world_model_reward_loss /= world_model_updates
            world_model_done_loss /= world_model_updates

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar(
            "charts/learning_rate", optimizer.param_groups[0]["lr"], global_step
        )
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar(
            "losses/blend_entropy", blend_entropy_loss.item(), global_step
        )
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        if world_model_optimizer is not None:
            writer.add_scalar(
                "losses/world_model_total_loss",
                world_model_total_loss,
                global_step,
            )
            writer.add_scalar(
                "losses/world_model_logic_state_loss",
                world_model_logic_state_loss,
                global_step,
            )
            writer.add_scalar(
                "losses/world_model_neural_state_loss",
                world_model_neural_state_loss,
                global_step,
            )
            writer.add_scalar(
                "losses/world_model_reward_loss",
                world_model_reward_loss,
                global_step,
            )
            writer.add_scalar(
                "losses/world_model_done_loss",
                world_model_done_loss,
                global_step,
            )
        writer.add_scalar(
            "charts/world_model_arbiter_active",
            1.0 if agent.world_model_arbiter_active else 0.0,
            global_step,
        )
        writer.add_scalar(
            "charts/world_model_arbiter_trigger_rate",
            arbiter_trigger_count / max(args.batch_size, 1),
            global_step,
        )
        writer.add_scalar(
            "charts/world_model_logic_overrides",
            arbiter_logic_override_count,
            global_step,
        )
        writer.add_scalar(
            "charts/world_model_neural_overrides",
            arbiter_neural_override_count,
            global_step,
        )
        # the first SPS after the recovery is not accurate
        if int(global_step / (time.time() - start_time)) < 10000:
            print("SPS:", int(global_step / (time.time() - start_time)))
            writer.add_scalar(
                "charts/SPS", int(global_step / (time.time() - start_time)), global_step
            )

        # save training data
        value_losses.append(v_loss.item())
        policy_losses.append(pg_loss.item())
        entropies.append(entropy_loss.item())
        blend_entropies.append(blend_entropy_loss.item())

        # print current agent information
        agent._print()

    envs.close()
    writer.close()


if __name__ == "__main__":
    main()
