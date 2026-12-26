import math
import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

from .franka_reach_torque_env_cfg import FrankaReachEnvCfg
from .energy_cal import compute_articulation_energy

class FrankaReachEnv(DirectRLEnv):
    cfg: FrankaReachEnvCfg

    def __init__(self, cfg: FrankaReachEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._arm_dof_idx, _ = self.robot.find_joints("panda_joint.*") # joints dof, what you can control, in joint space (0.02 rad)
        self._finger_dof_idx, _ = self.robot.find_joints("panda_finger_joint.*")# left finger, right finger
        self._hand_body_idx, _ = self.robot.find_bodies("panda_hand") # body, the position, cannot control (in cartesian space)

        self.joint_pos = self.robot.data.joint_pos
        self.joint_vel = self.robot.data.joint_vel
        
        # Target point
        self.target_pos = torch.zeros((self.num_envs, 3), device=self.device)
        
        # Log episode stats
        self.episode_rewards = torch.zeros(self.num_envs, device=self.device)
        self.episode_lengths = torch.zeros(self.num_envs, device=self.device)
        self.episode_joint_pos_violations = torch.zeros(self.num_envs, device=self.device)
        self.episode_joint_vel_violations = torch.zeros(self.num_envs, device=self.device)
        self.last_n_distances = torch.zeros((self.num_envs, self.cfg.last_n_timesteps), device=self.device)
        self.completed_ep_last_n_dist = torch.zeros(self.num_envs, device=self.device)
        self.has_completed_episode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        
        # Setup visualizer
        marker_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/Target",
            markers={
                "sphere": sim_utils.SphereCfg(
                    radius=self.cfg.target_radius,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=self.cfg.target_color),
                ),
            },
        )
        self.target_visualizer = VisualizationMarkers(marker_cfg)

        # Action scale
        if isinstance(self.cfg.action_scale, (list, tuple)):
            self.action_scale = torch.tensor(self.cfg.action_scale, device=self.device)
        else:
            self.action_scale = torch.tensor([self.cfg.action_scale], device=self.device)

        # Velocity limits
        self.joint_velocity_limits = torch.tensor(self.cfg.joint_velocity_limits, device=self.device)

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        # add ground plane
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        
        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # we need to explicitly filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        # add articulation to scene
        self.scene.articulations["robot"] = self.robot
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        raw_actions = actions.clone()
        clipped_actions = torch.tanh(raw_actions)
        self.actions = clipped_actions.clone() * self.action_scale

    def _apply_action(self) -> None:
        #print('actions:', self.actions)
        # Apply actions to arm joints, keep fingers fixed
        self.robot.set_joint_effort_target(self.actions, joint_ids=self._arm_dof_idx)

    def _get_observations(self) -> dict:
        arm_pos = self.joint_pos[:, self._arm_dof_idx]
        arm_vel = self.joint_vel[:, self._arm_dof_idx]
        fingertip_pos = self.robot.data.body_pos_w[:, self._hand_body_idx[0]] - self.scene.env_origins
        
        obs = torch.cat(
            (
                torch.cos(arm_pos),
                torch.sin(arm_pos),
                arm_vel,
                fingertip_pos,
                self.target_pos,
            ),
            dim=-1,
        )
        
        if self.cfg.normalize_obs:
            # Simple normalization if needed
            obs = obs / 3.0
            
        observations = {"policy": obs}
        return observations

    def _get_rewards(self) -> torch.Tensor:
        fingertip_pos = self.robot.data.body_pos_w[:, self._hand_body_idx[0]] - self.scene.env_origins
        dist = torch.norm(fingertip_pos - self.target_pos, dim=-1)
        #print('target_pos:', self.target_pos)
        
        # distance reward
        rew_dist = -dist * self.cfg.rew_scale_dist
        # print('rew_dist:', rew_dist)
        
        # control penalty
        rew_ctrl = torch.sum(torch.square(self.actions), dim=-1) * self.cfg.rew_scale_ctrl
        # print('rew_ctrl:', rew_ctrl)

        # energy reward
        energy_dict = compute_articulation_energy(self.robot)
        total_energy = energy_dict["total"]
        rew_energy = -total_energy * self.cfg.rew_scale_energy
        #print('rew_energy:', rew_energy)

        
        # joint limit penalty (logbarrier)
        arm_pos = self.joint_pos[:, self._arm_dof_idx]
        lower_limits = self.robot.data.soft_joint_pos_limits[:, self._arm_dof_idx, 0]
        upper_limits = self.robot.data.soft_joint_pos_limits[:, self._arm_dof_idx, 1]
    
        
        # log barrier
        margin = 0.001
        lower_dist = arm_pos - lower_limits
        upper_dist = upper_limits - arm_pos
        
        # Only penalize when distance is less than 1.0 rad (where -log(d) > 0)
        penalty_lower = torch.clamp(-torch.log(torch.clamp(lower_dist, min=margin)), min=0.0)
        penalty_upper = torch.clamp(-torch.log(torch.clamp(upper_dist, min=margin)), min=0.0)
        rew_joint_limit = torch.sum(penalty_lower + penalty_upper, dim=-1) * self.cfg.rew_scale_joint_limit
        
        # velocity limit penalty
        arm_vel = self.joint_vel[:, self._arm_dof_idx]
        vel_limits = self.joint_velocity_limits
        rew_vel_limit = torch.sum(torch.clamp(-torch.log(torch.clamp(vel_limits - torch.abs(arm_vel), min=margin)), min=0.0), dim=-1) * self.cfg.rew_scale_vel_limit
        
        if self.cfg.reward_type == "control":
            total_reward = rew_dist + rew_ctrl + rew_joint_limit + rew_vel_limit
        elif self.cfg.reward_type == "energy":
            total_reward = rew_dist + rew_energy + rew_joint_limit + rew_vel_limit
        else:
            total_reward = rew_dist + rew_joint_limit + rew_vel_limit
        
        # Check violations
        joint_pos_violations = torch.logical_or(arm_pos < lower_limits, arm_pos > upper_limits).sum(dim=-1, dtype=torch.float)
        joint_vel_violations = (torch.abs(arm_vel) > vel_limits).sum(dim=-1, dtype=torch.float)
        
        # Penalize violations heavily
        has_violation = torch.logical_or(joint_pos_violations > 0, joint_vel_violations > 0)
        total_reward = torch.where(has_violation, torch.tensor(-100.0, device=self.device), total_reward)
        
        self.episode_joint_pos_violations += joint_pos_violations
        self.episode_joint_vel_violations += joint_vel_violations
        
        self.episode_rewards += total_reward
        self.episode_lengths += 1
        
        n = self.cfg.last_n_timesteps
        step_idx = (self.episode_lengths - 1) % n
        self.last_n_distances[torch.arange(self.num_envs), step_idx.long()] = dist
        
        # rsl_rl averages extras["log"] across all envs and all rollout steps.
        # completed_ep_last_n_dist holds the episode-end last-N mean from the most
        # recently finished episode for each env and stays constant between resets,
        # so the average across steps equals the average across completed episodes.
        if self.has_completed_episode.any():
            valid_mask = self.has_completed_episode
            completed_ep_last_n_dist_log = self.completed_ep_last_n_dist[valid_mask].mean().expand(self.num_envs)
        else:
            completed_ep_last_n_dist_log = dist

        self.extras["log"] = {
            "fingertip_target_distance": dist.clone(),
            "completed_ep_last_n_dist": completed_ep_last_n_dist_log.clone(),
            "step_joint_pos_violations": joint_pos_violations.clone(),
            "step_joint_vel_violations": joint_vel_violations.clone(),
        }
        
        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.joint_pos = self.robot.data.joint_pos
        self.joint_vel = self.robot.data.joint_vel

        # Check for violations to terminate early
        arm_pos = self.joint_pos[:, self._arm_dof_idx]
        arm_vel = self.joint_vel[:, self._arm_dof_idx]
        lower_limits = self.robot.data.soft_joint_pos_limits[:, self._arm_dof_idx, 0]
        upper_limits = self.robot.data.soft_joint_pos_limits[:, self._arm_dof_idx, 1]
        vel_limits = self.joint_velocity_limits

        pos_violation = torch.logical_or(arm_pos < lower_limits, arm_pos > upper_limits).any(dim=-1)
        vel_violation = (torch.abs(arm_vel) > vel_limits).any(dim=-1)
        has_violation = torch.logical_or(pos_violation, vel_violation)

        time_out = self.episode_length_buf >= self.max_episode_length - 1
        out_of_bounds = has_violation # terminate on timeout or violation
        
        dones = time_out | out_of_bounds
        if dones.any():
            done_indices = dones.nonzero(as_tuple=False).squeeze(-1)
            n = self.cfg.last_n_timesteps
            valid = torch.clamp(self.episode_lengths[done_indices], min=1, max=n)
            self.completed_ep_last_n_dist[done_indices] = (
                self.last_n_distances[done_indices].sum(dim=-1) / valid
            )
            self.has_completed_episode[done_indices] = True
            self.episode_rewards[done_indices] = 0.0
            self.episode_lengths[done_indices] = 0.0
            self.last_n_distances[done_indices] = 0.0
            self.episode_joint_pos_violations[done_indices] = 0.0
            self.episode_joint_vel_violations[done_indices] = 0.0
            
        return out_of_bounds, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        # Reset arm to default pose
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]

        default_root_state = self.robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self.scene.env_origins[env_ids]

        self.joint_pos[env_ids] = joint_pos
        self.joint_vel[env_ids] = joint_vel

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
        
        # Reset target point in a 3D hemisphere around the arm
        num_resets = len(env_ids)
        phi = torch.rand(num_resets, device=self.device) * 2 * math.pi
        costheta = torch.rand(num_resets, device=self.device) # 0 to 1 for hemisphere (z > 0)
        u = torch.rand(num_resets, device=self.device)
        
        theta = torch.acos(costheta)
        r = self.cfg.max_reach_length * torch.pow(u, 1/3)
        
        x = r * torch.sin(theta) * torch.cos(phi)
        y = r * torch.sin(theta) * torch.sin(phi)
        z = r * torch.cos(theta)
        
        self.target_pos[env_ids, 0] = x
        self.target_pos[env_ids, 1] = y
        self.target_pos[env_ids, 2] = z + 0.2 # Offset Z slightly so it's not in the floor
        
        # Update target visualization
        target_pos_w = self.target_pos + self.scene.env_origins
        #print('target_pos_w:', target_pos_w)
        self.target_visualizer.visualize(target_pos_w)

