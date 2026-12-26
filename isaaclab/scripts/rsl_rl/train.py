# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--reward_type", type=str, default=None, help="Reward type for the environment (e.g., control or energy).")
parser.add_argument(
    "--penalty_type",
    type=str,
    default=None,
    choices=["linear", "quadratic", "log", "softplus"],
    help="Joint-constraint penalty function. If omitted, no penalty is applied.",
)
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
parser.add_argument("--export_io_descriptors", action="store_true", default=False, help="Export IO descriptors.")
parser.add_argument(
    "--ray-proc-id", "-rid", type=int, default=None, help="Automatically configured by Ray integration, otherwise None."
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform

from packaging import version

# check minimum supported rsl-rl version
RSL_RL_VERSION = "3.0.1"
installed_version = metadata.version("rsl-rl-lib")
if version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import logging
import os
import time
from datetime import datetime

import gymnasium as gym
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# import logger
logger = logging.getLogger(__name__)

import physics_reward.tasks  # noqa: F401

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    
    if hasattr(env_cfg, "reward_type"):
        if hasattr(args_cli, "reward_type") and args_cli.reward_type is not None:
            env_cfg.reward_type = args_cli.reward_type
            print(f"[INFO] Overriding reward_type to: {args_cli.reward_type}")
        elif hasattr(args_cli, "reward_type") and args_cli.reward_type is None:
            env_cfg.reward_type = None
            print(f"[INFO] No reward_type specified, setting to None (distance-only reward)")
    else:
        print(f"[WARN] Environment config does not have a 'reward_type' attribute to override.")

    if hasattr(env_cfg, "penalty_type"):
        # None => no joint-constraint penalty
        env_cfg.penalty_type = args_cli.penalty_type
        if args_cli.penalty_type is not None:
            print(f"[INFO] Overriding penalty_type to: {args_cli.penalty_type}")
        else:
            print(f"[INFO] No penalty_type specified, no joint-constraint penalty applied")
    elif args_cli.penalty_type is not None:
        print(f"[WARN] Environment config does not have a 'penalty_type' attribute to override.")

    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # handle deprecated configurations
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    # check for invalid combination of CPU device with distributed training
    if args_cli.distributed and args_cli.device is not None and "cpu" in args_cli.device:
        raise ValueError(
            "Distributed training is not supported when using CPU device. "
            "Please use GPU device (e.g., --device cuda) for distributed training."
        )

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_seed{seed}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir += f"_seed{agent_cfg.seed}"
    if args_cli.reward_type is None:
        log_dir += "_no_reward"
    elif args_cli.reward_type == "control" and hasattr(env_cfg, "rew_scale_ctrl"):
        log_dir += f"_rew_ctrl_scale{env_cfg.rew_scale_ctrl}"
    elif args_cli.reward_type == "energy" and hasattr(env_cfg, "rew_scale_energy"):
        log_dir += f"_rew_energy_scale{env_cfg.rew_scale_energy}"
    elif args_cli.reward_type == "pbrs" and hasattr(env_cfg, "rew_scale_pbrs"):
        log_dir += f"_rew_pbrs_scale{env_cfg.rew_scale_pbrs}"
    elif args_cli.reward_type == "pbrs":
        log_dir += "_pbrs"

    # joint-constraint penalty tag (nothing appended when no penalty is used)
    if args_cli.penalty_type is not None:
        log_dir += f"_pen_{args_cli.penalty_type}"

    # The Ray Tune workflow extracts experiment name using the logging line below, hence, do not
    # change it (see PR #2346, comment-2819298849)
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # set the IO descriptors export flag if requested
    if isinstance(env_cfg, ManagerBasedRLEnvCfg):
        env_cfg.export_io_descriptors = args_cli.export_io_descriptors
    else:
        logger.warning(
            "IO descriptors are only supported for manager based RL environments. No IO descriptors will be exported."
        )

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # save resume path before creating a new log_dir
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    start_time = time.time()

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # create runner from rsl-rl
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # ------------------------------------------------------------------
    # DEBUG INSTRUMENTATION (remove once the std>=0 crash is understood)
    # Catches the three things that cause `normal expects std >= 0.0`:
    #   1. non-finite observations / rewards coming out of the env
    #   2. non-finite MLP output (the Gaussian mean) feeding the policy
    #   3. the learnable std parameter going non-finite or <= 0
    # ------------------------------------------------------------------
    _dbg = {"iter": 0}
    _dist = runner.alg.actor.distribution  # GaussianDistribution module

    def _std_param_tensor():
        if hasattr(_dist, "std_param"):           # std_type == "scalar"
            return _dist.std_param.data
        return torch.exp(_dist.log_std_param.data)  # std_type == "log"

    # (1) wrap env.step -> detect non-finite / exploding obs & rewards
    _orig_step = env.step

    def _debug_step(actions):
        obs, rew, dones, extras = _orig_step(actions)
        if not torch.isfinite(actions).all():
            print(f"[DEBUG][step] NON-FINITE ACTIONS  min={actions.min():.3e} "
                  f"max={actions.max():.3e} n_nan={torch.isnan(actions).sum().item()}")
        if not torch.isfinite(rew).all():
            print(f"[DEBUG][step] NON-FINITE REWARD  n_nan={torch.isnan(rew).sum().item()} "
                  f"n_inf={torch.isinf(rew).sum().item()}")
        _groups = obs.items() if hasattr(obs, "items") else [("obs", obs)]
        for _k, _v in _groups:
            if not torch.is_tensor(_v):
                continue
            if not torch.isfinite(_v).all():
                print(f"[DEBUG][step] NON-FINITE OBS group '{_k}'  min={_v.min():.3e} "
                      f"max={_v.max():.3e} n_nan={torch.isnan(_v).sum().item()}")
            elif _v.abs().max() > 1.0e3:  # large but finite -> precursor to a blow-up
                print(f"[DEBUG][step] LARGE OBS group '{_k}'  abs_max={_v.abs().max():.3e}")
        return obs, rew, dones, extras

    env.step = _debug_step

    # (2) wrap the policy distribution update -> catch the bad std/mean directly
    _orig_update = _dist.update

    def _debug_update(mlp_output):
        if not torch.isfinite(mlp_output).all():
            print(f"[DEBUG][actor] NON-FINITE MEAN  min={mlp_output.min():.3e} "
                  f"max={mlp_output.max():.3e} n_nan={torch.isnan(mlp_output).sum().item()}")
        _orig_update(mlp_output)
        _std = _std_param_tensor()
        if (not torch.isfinite(_std).all()) or (_std <= 0).any():
            print(f"[DEBUG][actor] BAD STD  min={_std.min():.3e} max={_std.max():.3e} "
                  f"n_nan={torch.isnan(_std).sum().item()}  std_param={_std.tolist()}")

    _dist.update = _debug_update

    # (3) print policy std + learning rate every PPO update
    _orig_alg_update = runner.alg.update

    def _debug_alg_update():
        _dbg["iter"] += 1
        _std = _std_param_tensor()
        print(f"[DEBUG][iter {_dbg['iter']}] policy std "
              f"min={_std.min():.4f} mean={_std.mean():.4f} max={_std.max():.4f}  "
              f"lr={runner.alg.learning_rate:.2e}")
        return _orig_alg_update()

    runner.alg.update = _debug_alg_update
    # ------------------------------------------------------------------

    # success-rate evaluation: every env_cfg.eval_frequency PPO iterations, roll out the
    # deterministic policy for env_cfg.eval_env episodes and record the success rate
    if getattr(env_cfg, "success_rate", False):
        from success_rate_eval import SuccessRateEvaluator

        evaluator = SuccessRateEvaluator(
            env,
            runner,
            num_episodes=env_cfg.eval_env,
            frequency=env_cfg.eval_frequency,
            threshold=env_cfg.success_threshold,
            log_dir=log_dir,
        )
        _pre_eval_update = runner.alg.update

        def _update_with_eval():
            loss_dict = _pre_eval_update()
            evaluator.after_update()
            return loss_dict

        runner.alg.update = _update_with_eval

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    print(f"Training time: {round(time.time() - start_time, 2)} seconds")

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
1