"""In-training success-rate evaluation for RSL-RL policies.

Every ``frequency`` PPO iterations, the training environments are paused (their
state is snapshotted), reset, and rolled out with the deterministic policy until
``num_episodes`` episodes complete. An episode counts as a success if the
fingertip-target distance at its last step is <= ``threshold``. Afterwards the
pre-evaluation state (joint states, targets, episode progress, logging buffers)
is written back so training continues unaffected.

Results are appended to ``<log_dir>/success_rate.csv``, summarized in
``<log_dir>/success_rate_summary.json`` (earliest iteration/env-steps reaching
90% success and the best iteration), and logged to TensorBoard under
``Eval/success_rate``.
"""

import json
import math
import os

import torch

# env attributes that hold per-episode logging state and must survive evaluation
# (attributes an env does not define are skipped)
_ENV_LOG_BUFFERS = (
    "episode_rewards",
    "episode_lengths",
    "episode_joint_pos_violations",
    "episode_joint_vel_violations",
    "episode_joint_torque_violations",
    "last_n_distances",
    "completed_ep_last_n_dist",
    "completed_ep_final_dist",
    "has_completed_episode",
    # push-task-only debug/logging buffers (skipped for reach, which lacks them)
    "cube_radius",
    "target_radius",
    "cube_radius_bin",
    "completed_ep_pos_viol",
)


class SuccessRateEvaluator:
    def __init__(self, env, runner, num_episodes, frequency, threshold, log_dir, target_rate=0.9):
        self.env = env
        self.runner = runner
        self.num_episodes = num_episodes
        self.frequency = frequency
        self.threshold = threshold
        self.target_rate = target_rate

        self._num_updates = 0
        self._steps_per_iteration = runner.cfg["num_steps_per_env"] * env.num_envs
        self._summary = {
            "target_rate": target_rate,
            "iteration_at_target_rate": None,
            "env_steps_at_target_rate": None,
            "best_iteration": None,
            "best_success_rate": None,
        }

        self.csv_path = os.path.join(log_dir, "success_rate.csv")
        self.summary_path = os.path.join(log_dir, "success_rate_summary.json")
        os.makedirs(log_dir, exist_ok=True)
        with open(self.csv_path, "w") as f:
            f.write("iteration,env_steps,success_rate,num_episodes\n")

    def after_update(self):
        """Call once after every PPO update."""
        self._num_updates += 1
        if self._num_updates % self.frequency == 0:
            success_rate, episodes = self._evaluate()
            self._record(self._num_updates, success_rate, episodes)

    def _evaluate(self):
        env = self.env
        alg = self.runner.alg

        state = self._snapshot()
        alg.eval_mode()
        successes = 0
        collected = 0
        with torch.inference_mode():
            obs, _ = env.reset()
            obs = obs.to(self.runner.device)
            rounds = math.ceil(self.num_episodes / env.num_envs)
            max_steps = (rounds + 1) * int(env.max_episode_length) + 10
            for _ in range(max_steps):
                actions = alg.actor(obs)  # deterministic (mean) actions
                obs, _, dones, extras = env.step(actions.to(env.device))
                obs = obs.to(self.runner.device)
                dones_mask = dones.bool()
                if dones_mask.any():
                    # final-step distance of finished episodes (logged before their reset)
                    final_dist = extras["log"]["fingertip_target_distance"][dones_mask]
                    take = min(self.num_episodes - collected, final_dist.numel())
                    successes += (final_dist[:take] <= self.threshold).sum().item()
                    collected += take
                    if collected >= self.num_episodes:
                        break
        alg.train_mode()
        self._restore(state)
        return successes / max(collected, 1), collected

    def _snapshot(self):
        env_u = self.env.unwrapped
        state = {
            "joint_pos": env_u.robot.data.joint_pos.clone(),
            "joint_vel": env_u.robot.data.joint_vel.clone(),
            "target_pos": env_u.target_pos.clone(),
            "episode_length_buf": env_u.episode_length_buf.clone(),
        }
        # push task: the pushed cube is a free rigid body whose pose/velocity the
        # evaluation rollout moves around, so it must be restored too (reach has no cube)
        if hasattr(env_u, "cube"):
            state["cube_pose"] = env_u.cube.data.root_pose_w.clone()
            state["cube_vel"] = env_u.cube.data.root_vel_w.clone()
        for name in _ENV_LOG_BUFFERS:
            if hasattr(env_u, name):
                state[name] = getattr(env_u, name).clone()
        return state

    def _restore(self, state):
        env_u = self.env.unwrapped
        with torch.inference_mode():
            env_u.robot.write_joint_state_to_sim(state["joint_pos"], state["joint_vel"])
            if "cube_pose" in state:
                env_u.cube.write_root_pose_to_sim(state["cube_pose"])
                env_u.cube.write_root_velocity_to_sim(state["cube_vel"])
            env_u.target_pos.copy_(state["target_pos"])
            env_u.episode_length_buf.copy_(state["episode_length_buf"])
            for name in _ENV_LOG_BUFFERS:
                if name in state:
                    getattr(env_u, name).copy_(state[name])
            env_u.scene.write_data_to_sim()
            env_u.sim.forward()
            env_u.target_visualizer.visualize(env_u.target_pos + env_u.scene.env_origins)

    def _record(self, iteration, success_rate, episodes):
        env_steps = iteration * self._steps_per_iteration
        print(
            f"[Eval] iteration {iteration} ({env_steps} env steps): "
            f"success rate {success_rate:.3f} ({episodes} episodes, threshold {self.threshold} m)"
        )

        with open(self.csv_path, "a") as f:
            f.write(f"{iteration},{env_steps},{success_rate},{episodes}\n")

        if self._summary["best_success_rate"] is None or success_rate > self._summary["best_success_rate"]:
            self._summary["best_success_rate"] = success_rate
            self._summary["best_iteration"] = iteration
        if success_rate >= self.target_rate and self._summary["iteration_at_target_rate"] is None:
            self._summary["iteration_at_target_rate"] = iteration
            self._summary["env_steps_at_target_rate"] = env_steps
        with open(self.summary_path, "w") as f:
            json.dump(self._summary, f, indent=2)

        writer = self.runner.logger.writer
        if writer is not None:
            writer.add_scalar("Eval/success_rate", success_rate, iteration)
