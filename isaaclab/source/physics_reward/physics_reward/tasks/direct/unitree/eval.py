"""Evaluate trained Unitree B2 RSL-RL policies.

Mirrors the structure of ``eval.py`` at the repo root: takes one or more
checkpoint paths, runs them on the locomotion task, prints mean ± std of
per-episode reward and episode length, and optionally records a video.
"""

import argparse
import os
import sys

import numpy as np
import torch

from isaaclab.app import AppLauncher

# local imports
from physics_reward.scripts.rsl_rl import cli_args

TASK_UNITREE_B2 = "Isaac-Velocity-Rough-Unitree-B2-v0"
TASK_UNITREE_B2_PLAY = "Isaac-Velocity-Rough-Unitree-B2-Play-v0"

parser = argparse.ArgumentParser(description="Evaluate Unitree B2 RL agents.")
parser.add_argument("--num_envs", type=int, default=64, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=TASK_UNITREE_B2_PLAY,
                    help=f"Gym task id. Default: {TASK_UNITREE_B2_PLAY}. "
                         f"Train cfg: {TASK_UNITREE_B2}.")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point",
                    help="Name of the RL agent configuration entry point.")
parser.add_argument("--seed", type=int, default=32, help="Seed used for the environment")
parser.add_argument("--model1", type=str, nargs="+", required=True,
                    help="Path(s) to checkpoint (.pt). One result block per path.")
parser.add_argument("--num_episodes", type=int, default=200,
                    help="Number of completed episodes to evaluate per checkpoint.")
parser.add_argument("--video", action="store_true", default=False,
                    help="Record videos during evaluation.")
parser.add_argument("--video_length", type=int, default=1000,
                    help="Length of the recorded video (in steps).")
parser.add_argument("--debug", action="store_true", default=False,
                    help="Dump per-env diagnostics: termination cause, base height, joint-limit hits, "
                         "and the dominant reward terms each episode.")

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import importlib.metadata as metadata  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    handle_deprecated_rsl_rl_cfg,
)

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import physics_reward.tasks  # noqa: F401, E402

installed_version = metadata.version("rsl-rl-lib")


@torch.inference_mode()
def evaluate_model(model_path, env, agent_cfg, num_episodes):
    print(f"Evaluating model: {model_path}")

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=env.unwrapped.device)
    runner.load(model_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    env.reset()
    obs = env.get_observations()

    num_envs = env.num_envs
    device = env.unwrapped.device

    # One-time setup dump for debugging the init pose.
    if args_cli.debug:
        u = env.unwrapped
        robot = u.scene["robot"]
        print("\n[DEBUG] --- robot diagnostics ---")
        print(f"[DEBUG] body_names         : {robot.data.body_names}")
        print(f"[DEBUG] joint_names        : {robot.data.joint_names}")
        soft_lo = robot.data.soft_joint_pos_limits[..., 0][0]
        soft_hi = robot.data.soft_joint_pos_limits[..., 1][0]
        print(f"[DEBUG] soft_joint_lo      : {soft_lo.cpu().numpy()}")
        print(f"[DEBUG] soft_joint_hi      : {soft_hi.cpu().numpy()}")
        print(f"[DEBUG] default_joint_pos  : {robot.data.default_joint_pos[0].cpu().numpy()}")
        print(f"[DEBUG] init root height z : "
              f"{robot.data.root_pos_w[:, 2].mean().item():.3f} "
              f"(min {robot.data.root_pos_w[:, 2].min().item():.3f}, "
              f"max {robot.data.root_pos_w[:, 2].max().item():.3f})")
        try:
            term_names = list(u.termination_manager.active_terms)
            print(f"[DEBUG] termination_terms  : {term_names}")
        except Exception as e:
            print(f"[DEBUG] termination_terms unavailable: {e}")
        print("[DEBUG] -----------------------------\n")

    current_rewards = torch.zeros(num_envs, device=device)
    episode_lengths = torch.zeros(num_envs, dtype=torch.long, device=device)

    # Termination-cause tallies (debug only).
    term_counts: dict[str, int] = {}

    ep_rewards = []
    ep_lengths = []
    timestep = 0

    while len(ep_rewards) < num_episodes:
        actions = policy(obs)
        obs, rewards, dones, _ = env.step(actions)

        current_rewards += rewards
        episode_lengths += 1
        timestep += 1

        if args_cli.debug and timestep <= 5:
            u = env.unwrapped
            robot = u.scene["robot"]
            z = robot.data.root_pos_w[:, 2]
            print(f"[DEBUG step={timestep}] base_z mean={z.mean().item():.3f} "
                  f"min={z.min().item():.3f} | reward mean={rewards.mean().item():.3f} "
                  f"| dones={int(dones.sum().item())}")

        if args_cli.video and timestep >= args_cli.video_length:
            break

        if dones.any():
            done_idx = dones.nonzero(as_tuple=False).squeeze(-1)

            # Per-terminator tally: who fired for each done env this step.
            if args_cli.debug:
                try:
                    tm = env.unwrapped.termination_manager
                    for term_name in tm.active_terms:
                        t = tm.get_term(term_name).bool()
                        hits = int(t[done_idx].sum().item())
                        if hits:
                            term_counts[term_name] = term_counts.get(term_name, 0) + hits
                except Exception as e:
                    print(f"[DEBUG] could not read terminations: {e}")

            for idx in done_idx:
                if len(ep_rewards) >= num_episodes:
                    break
                ep_rewards.append(current_rewards[idx].item())
                ep_lengths.append(episode_lengths[idx].item())
                current_rewards[idx] = 0.0
                episode_lengths[idx] = 0

    n = len(ep_rewards)
    mean_r, std_r = float(np.mean(ep_rewards)), float(np.std(ep_rewards))
    mean_l, std_l = float(np.mean(ep_lengths)), float(np.std(ep_lengths))

    print("\n========================================")
    print(f"Results for {model_path} ({n} eval episodes):")
    print(f"  Episode Reward:  {mean_r:.4f} ± {std_r:.4f}")
    print(f"  Episode Length:  {mean_l:.2f} ± {std_l:.2f}")
    if args_cli.debug and term_counts:
        total = sum(term_counts.values())
        print("  Termination causes (env-count, share):")
        for name, c in sorted(term_counts.items(), key=lambda kv: -kv[1]):
            print(f"    {name:<32s} {c:>6d}  ({100.0 * c / total:5.1f}%)")
    print("========================================\n")

    return {
        "mean_reward": mean_r,
        "std_reward": std_r,
        "mean_length": mean_l,
        "std_length": std_l,
    }


def print_seed_average(results, label):
    if len(results) <= 1:
        return
    keys = ["mean_reward", "mean_length"]
    means = {k: np.mean([r[k] for r in results]) for k in keys}
    stds = {k: np.std([r[k] for r in results]) for k in keys}
    print(f"\n{'='*50}")
    print(f"Average across {len(results)} seeds for {label}:")
    print(f"  Episode Reward:  {means['mean_reward']:.4f} ± {stds['mean_reward']:.4f}")
    print(f"  Episode Length:  {means['mean_length']:.2f} ± {stds['mean_length']:.2f}")
    print(f"{'='*50}\n")


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join("videos", "eval_unitree"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during evaluation.")
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    results = []
    for path in args_cli.model1:
        results.append(evaluate_model(path, env, agent_cfg, num_episodes=args_cli.num_episodes))
    print_seed_average(results, "model1")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
