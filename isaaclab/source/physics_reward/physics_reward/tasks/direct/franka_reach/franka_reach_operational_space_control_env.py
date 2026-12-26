import math
import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.controllers import OperationalSpaceController, OperationalSpaceControllerCfg
import isaaclab.utils.math as math_utils

from .franka_reach_position_env_cfg import FrankaReachEnvCfg
from .energy_cal import compute_articulation_energy
from .penalty import (
    normalized_position,
    normalized_torque,
    normalized_velocity,
    penalty_phi,
    penalty_phi_ref,
)


class FrankaReachEnv(DirectRLEnv):
    cfg: FrankaReachEnvCfg

    def __init__(self, cfg: FrankaReachEnvCfg, render_mode: str | None = None, **kwargs):
        # Zero out actuator PD gains so the OSC can apply effort (torque) directly
        cfg.robot_cfg.actuators["panda_shoulder"].stiffness = 0.0
        cfg.robot_cfg.actuators["panda_shoulder"].damping = 0.0
        cfg.robot_cfg.actuators["panda_forearm"].stiffness = 0.0
        cfg.robot_cfg.actuators["panda_forearm"].damping = 0.0
        cfg.robot_cfg.spawn.rigid_props.disable_gravity = True

        super().__init__(cfg, render_mode, **kwargs)

        self._arm_dof_idx, _ = self.robot.find_joints("panda_joint.*")
        self._finger_dof_idx, _ = self.robot.find_joints("panda_finger_joint.*")
        self._hand_body_idx, _ = self.robot.find_bodies("panda_hand")

        self.joint_pos = self.robot.data.joint_pos
        self.joint_vel = self.robot.data.joint_vel
        
        # Target point
        self.target_pos = torch.zeros((self.num_envs, 3), device=self.device)
        
        # Log episode stats
        self.episode_rewards = torch.zeros(self.num_envs, device=self.device)
        self.episode_lengths = torch.zeros(self.num_envs, device=self.device)
        self.episode_joint_pos_violations = torch.zeros(self.num_envs, device=self.device)
        self.episode_joint_vel_violations = torch.zeros(self.num_envs, device=self.device)
        self.episode_joint_torque_violations = torch.zeros(self.num_envs, device=self.device)
        self.last_n_distances = torch.zeros((self.num_envs, self.cfg.last_n_timesteps), device=self.device)
        self.completed_ep_last_n_dist = torch.zeros(self.num_envs, device=self.device)
        self.completed_ep_final_dist = torch.zeros(self.num_envs, device=self.device)
        self.has_completed_episode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # PBRS: previous-step potential Phi(s). Reset states are at rest (KE=0 -> Phi=0).
        self.prev_potential = torch.zeros(self.num_envs, device=self.device)

        # Joint-constraint penalty scales (computed lazily on the first reward step,
        # once the effort limits / mass matrix are populated by the simulator).
        self._penalty_ready = False
        self._lambda_pos = 0.0
        self._lambda_vel = 0.0
        self._lambda_torque = 0.0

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

        # EE position visualizer (green dot, offset forward from panda_hand origin)
        ee_marker_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/EE",
            markers={
                "sphere": sim_utils.SphereCfg(
                    radius=0.04,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
                ),
            },
        )
        self.ee_visualizer = VisualizationMarkers(ee_marker_cfg)

        # Action scale
        if isinstance(self.cfg.action_scale, (list, tuple)):
            self.action_scale = torch.tensor(self.cfg.action_scale, device=self.device)
        else:
            self.action_scale = torch.tensor([self.cfg.action_scale], device=self.device)

        # Velocity limits
        self.joint_velocity_limits = torch.tensor(self.cfg.joint_velocity_limits, device=self.device)

        # Setup Operational Space Controller
        osc_cfg = OperationalSpaceControllerCfg(
            target_types=["pose_rel"],
            impedance_mode="fixed",
            inertial_dynamics_decoupling=True,
            partial_inertial_dynamics_decoupling=False,
            gravity_compensation=False,
            motion_stiffness_task=(300.0, 300.0, 300.0, 300.0, 300.0, 300.0),
            motion_damping_ratio_task=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            motion_control_axes_task=[1, 1, 1, 1, 1, 1],
            nullspace_control="position",
        )
        self.osc = OperationalSpaceController(osc_cfg, num_envs=self.num_envs, device=self.device)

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
        ee_pos_w = self.robot.data.body_pos_w[:, self._hand_body_idx[0]]
        ee_quat_w = self.robot.data.body_quat_w[:, self._hand_body_idx[0]]
        root_pos_w = self.robot.data.root_pos_w
        root_quat_w = self.robot.data.root_quat_w

        # EE pose in root frame (7D: pos + quat w,x,y,z)
        ee_pos_b, ee_quat_b = math_utils.subtract_frame_transforms(
            root_pos_w, root_quat_w, ee_pos_w, ee_quat_w
        )
        ee_pose_b = torch.cat([ee_pos_b, ee_quat_b], dim=-1)

        # EE velocity in root frame (6D: linear + angular)
        ee_vel_w = self.robot.data.body_vel_w[:, self._hand_body_idx[0], :]
        root_vel_w = self.robot.data.root_vel_w
        relative_vel_w = ee_vel_w - root_vel_w
        ee_lin_vel_b = math_utils.quat_apply_inverse(root_quat_w, relative_vel_w[:, 0:3])
        ee_ang_vel_b = math_utils.quat_apply_inverse(root_quat_w, relative_vel_w[:, 3:6])
        ee_vel_b = torch.cat([ee_lin_vel_b, ee_ang_vel_b], dim=-1)

        # Jacobian in root frame
        if self.robot.is_fixed_base:
            jacobi_body_idx = self._hand_body_idx[0] - 1
            jacobi_joint_ids = self._arm_dof_idx
        else:
            jacobi_body_idx = self._hand_body_idx[0]
            jacobi_joint_ids = [i + 6 for i in self._arm_dof_idx]

        jacobian_w = self.robot.root_physx_view.get_jacobians()[:, jacobi_body_idx, :, jacobi_joint_ids]
        base_rot_matrix = math_utils.matrix_from_quat(math_utils.quat_inv(root_quat_w))
        jacobian_b = jacobian_w.clone()
        jacobian_b[:, :3, :] = torch.bmm(base_rot_matrix, jacobian_w[:, :3, :])
        jacobian_b[:, 3:, :] = torch.bmm(base_rot_matrix, jacobian_w[:, 3:, :])

        # Mass matrix and gravity compensation vector
        mass_matrix = self.robot.root_physx_view.get_generalized_mass_matrices()[
            :, self._arm_dof_idx, :
        ][:, :, self._arm_dof_idx]
        gravity = self.robot.root_physx_view.get_gravity_compensation_forces()[:, self._arm_dof_idx]

        joint_pos = self.robot.data.joint_pos[:, self._arm_dof_idx]
        joint_vel = self.robot.data.joint_vel[:, self._arm_dof_idx]

        # Pad 3D position delta to 6D pose_rel command (pos delta + zero rotation delta)
        osc_command = torch.cat([
            self.actions,
            torch.zeros(self.num_envs, 3, device=self.device),
        ], dim=-1)

        self.osc.set_command(osc_command, current_ee_pose_b=ee_pose_b)

        # Null-space target: drive redundant DOFs toward the centre of joint limits
        joint_centers = torch.mean(
            self.robot.data.soft_joint_pos_limits[:, self._arm_dof_idx, :], dim=-1
        )

        joint_efforts = self.osc.compute(
            jacobian_b=jacobian_b,
            current_ee_pose_b=ee_pose_b,
            current_ee_vel_b=ee_vel_b,
            mass_matrix=mass_matrix,
            gravity=gravity,
            current_joint_pos=joint_pos,
            current_joint_vel=joint_vel,
            nullspace_joint_pos_target=joint_centers,
        )

        self.robot.set_joint_effort_target(joint_efforts, joint_ids=self._arm_dof_idx)

    def _get_observations(self) -> dict:
        ee_pos_w = self.robot.data.body_pos_w[:, self._hand_body_idx[0]]
        ee_vel_w = self.robot.data.body_lin_vel_w[:, self._hand_body_idx[0]]
        
        # position in env frame
        ee_pos = ee_pos_w - self.scene.env_origins
        ee_vel = ee_vel_w

        # Offset marker along hand's local z-axis (toward fingertips) so it's visible
        ee_quat_w = self.robot.data.body_quat_w[:, self._hand_body_idx[0]]
        ee_z_axis = math_utils.quat_apply(ee_quat_w, torch.tensor([[0.0, 0.0, 1.0]], device=self.device).expand(self.num_envs, -1))
        ee_marker_pos = ee_pos_w + ee_z_axis * 0
        self.ee_visualizer.visualize(ee_marker_pos)
        
        arm_joint_pos = self.robot.data.joint_pos[:, self._arm_dof_idx]
        arm_joint_vel = self.robot.data.joint_vel[:, self._arm_dof_idx]

        obs = torch.cat(
            (
                ee_pos,
                ee_vel,
                self.target_pos,
                arm_joint_pos,
                arm_joint_vel,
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

        # joint state and limits (used for both the penalty and violation logging).
        # Torque uses computed_torque (the raw commanded effort) rather than
        # applied_torque, which is already clipped to the effort limit and so can
        # never register a violation.
        arm_pos = self.robot.data.joint_pos[:, self._arm_dof_idx]
        arm_vel = self.robot.data.joint_vel[:, self._arm_dof_idx]
        arm_torque = self.robot.data.computed_torque[:, self._arm_dof_idx]
        lower_limits = self.robot.data.soft_joint_pos_limits[:, self._arm_dof_idx, 0]
        upper_limits = self.robot.data.soft_joint_pos_limits[:, self._arm_dof_idx, 1]
        vel_limits = self.joint_velocity_limits
        torque_limits = self.robot.data.joint_effort_limits[:, self._arm_dof_idx]

        if self.cfg.reward_type == "control":
            # control penalty
            applied_torques = self.robot.data.applied_torque[:, self._arm_dof_idx]
            rew_ctrl = torch.sum(torch.square(applied_torques), dim=-1) * self.cfg.rew_scale_ctrl
            # print('rew_ctrl:', rew_ctrl)
            total_reward = rew_dist + rew_ctrl
        elif self.cfg.reward_type == "energy":
            # energy reward
            energy_dict = compute_articulation_energy(self.robot)
            kinetic_energy = energy_dict["kinetic"]

            rew_energy = -kinetic_energy * self.cfg.rew_scale_energy
            # print('rew_energy:', rew_energy)
            total_reward = rew_dist + rew_energy
        elif self.cfg.reward_type == "pbrs":
            # potential-based reward shaping with kinetic energy as potential
            # Phi(s) = -rew_scale_pbrs * kinetic_energy(s)
            # F(s, s') = gamma * Phi(s') - Phi(s), invariant to the optimal policy
            energy_dict = compute_articulation_energy(self.robot)
            kinetic_energy = energy_dict["kinetic"]

            potential = -kinetic_energy * self.cfg.rew_scale_pbrs
            rew_pbrs = self.cfg.rew_pbrs_gamma * potential - self.prev_potential
            self.prev_potential = potential.clone()
            # print('rew_pbrs:', rew_pbrs)
            total_reward = rew_dist + rew_pbrs
        else:
            total_reward = rew_dist

        # joint-constraint penalty:  -lambda * phi(x)  for position, velocity and torque
        joint_penalty = self._compute_joint_penalty(
            arm_pos, arm_vel, arm_torque, lower_limits, upper_limits, vel_limits, torque_limits
        )
        total_reward = total_reward - joint_penalty

        rew_close = torch.where(dist < 0.020, 1.0, 0.0)
        # total_reward = total_reward + rew_close


        # Check violations
        joint_pos_violations = torch.logical_or(arm_pos < lower_limits, arm_pos > upper_limits).sum(dim=-1, dtype=torch.float)
        joint_vel_violations = (torch.abs(arm_vel) > vel_limits).sum(dim=-1, dtype=torch.float)
        joint_torque_violations = (torch.abs(arm_torque) > torque_limits).sum(dim=-1, dtype=torch.float)

        self.episode_joint_pos_violations += joint_pos_violations
        self.episode_joint_vel_violations += joint_vel_violations
        self.episode_joint_torque_violations += joint_torque_violations
        
        self.episode_rewards += total_reward
        self.episode_lengths += 1
        
        n = self.cfg.last_n_timesteps
        step_idx = (self.episode_lengths - 1) % n
        self.last_n_distances[torch.arange(self.num_envs), step_idx.long()] = dist
        
        if hasattr(self, '_current_dones') and self._current_dones.any():
            done_indices = self._current_dones.nonzero(as_tuple=False).squeeze(-1)
            self.completed_ep_final_dist[done_indices] = dist[done_indices]

        # rsl_rl averages extras["log"] across all envs and all rollout steps.
        # completed_ep_* buffers hold values from the most recently finished episode
        # for each env and stay constant between resets, so the average across steps
        # equals the average across completed episodes.
        if self.has_completed_episode.any():
            valid_mask = self.has_completed_episode
            completed_ep_last_n_dist_log = self.completed_ep_last_n_dist[valid_mask].mean().expand(self.num_envs)
            completed_ep_final_dist_log = self.completed_ep_final_dist[valid_mask].mean().expand(self.num_envs)
        else:
            completed_ep_last_n_dist_log = dist
            completed_ep_final_dist_log = dist

        self.extras["log"] = {
            "fingertip_target_distance": dist.clone(),
            "completed_ep_last_n_dist": completed_ep_last_n_dist_log.clone(),
            "completed_ep_final_dist": completed_ep_final_dist_log.clone(),
            "step_joint_pos_violations": joint_pos_violations.clone(),
            "step_joint_vel_violations": joint_vel_violations.clone(),
            "step_joint_torque_violations": joint_torque_violations.clone(),
            "step_joint_penalty": joint_penalty.clone(),
        }

        return total_reward

    def _compute_penalty_lambdas(self) -> None:
        """Compute the penalty scales lambda for the position, velocity and torque penalties.

        lambda = (R_energy_max + dR_task_max) / phi_ref, so that phi at the constraint
        limit has a magnitude comparable to the maximum contribution of the remaining
        reward terms (see franka_reach_nolimit_paper/joint_constraint.md).
        """
        self._penalty_ready = True
        ptype = self.cfg.penalty_type
        if ptype is None:
            self._lambda_pos = 0.0
            self._lambda_vel = 0.0
            self._lambda_torque = 0.0
            return

        # dR_task_max: max one-step task-reward improvement. The policy commands an EE
        # displacement of at most action_scale [m] per step, so the fingertip-target
        # distance can drop by at most action_scale.
        action_scale = float(self.action_scale.max().item())
        dR_task_max = action_scale * self.cfg.rew_scale_dist

        # R_energy_max: max magnitude of the energy/control reward term
        rt = self.cfg.reward_type
        if rt == "control":
            tau_max = self.robot.data.joint_effort_limits[0, self._arm_dof_idx]
            R_energy_max = float(torch.sum(tau_max**2).item()) * abs(self.cfg.rew_scale_ctrl)
        elif rt in ("energy", "pbrs"):
            mass_matrix = self.robot.root_physx_view.get_generalized_mass_matrices()[
                :, self._arm_dof_idx, :
            ][:, :, self._arm_dof_idx]
            M_diag = torch.diagonal(mass_matrix, dim1=-2, dim2=-1).mean(dim=0)  # (n_joints,)
            omega_max = self.joint_velocity_limits
            KE_max = 0.5 * float(torch.sum(M_diag * omega_max**2).item())
            scale = self.cfg.rew_scale_energy if rt == "energy" else self.cfg.rew_scale_pbrs
            R_energy_max = KE_max * abs(scale)
        else:
            R_energy_max = 0.0

        numer = R_energy_max + dR_task_max
        phi_ref_pos = penalty_phi_ref(
            self.cfg.joint_limit_penalty_start, ptype,
            self.cfg.penalty_barrier_margin, self.cfg.penalty_softplus_beta,
        )
        phi_ref_vel = penalty_phi_ref(
            self.cfg.joint_velocity_penalty_start, ptype,
            self.cfg.penalty_barrier_margin, self.cfg.penalty_softplus_beta,
        )
        phi_ref_torque = penalty_phi_ref(
            self.cfg.joint_torque_penalty_start, ptype,
            self.cfg.penalty_barrier_margin, self.cfg.penalty_softplus_beta,
        )
        self._lambda_pos = numer / phi_ref_pos
        self._lambda_vel = numer / phi_ref_vel
        self._lambda_torque = numer / phi_ref_torque
        print(
            f"[INFO] joint-constraint penalty '{ptype}': R_energy_max={R_energy_max:.4g}, "
            f"dR_task_max={dR_task_max:.4g} -> lambda_pos={self._lambda_pos:.4g}, "
            f"lambda_vel={self._lambda_vel:.4g}, lambda_torque={self._lambda_torque:.4g}"
        )

    def _compute_joint_penalty(
        self, arm_pos, arm_vel, arm_torque, lower_limits, upper_limits, vel_limits, torque_limits
    ) -> torch.Tensor:
        """Return the per-env joint-constraint penalty  lambda * sum_j phi(x_j)  (>= 0)."""
        if not self._penalty_ready:
            self._compute_penalty_lambdas()
        if self.cfg.penalty_type is None:
            return torch.zeros(self.num_envs, device=self.device)

        x_pos = normalized_position(arm_pos, lower_limits, upper_limits)
        x_vel = normalized_velocity(arm_vel, vel_limits)
        x_torque = normalized_torque(arm_torque, torque_limits)
        phi_pos = penalty_phi(
            x_pos, self.cfg.joint_limit_penalty_start, self.cfg.penalty_type,
            self.cfg.penalty_barrier_margin, self.cfg.penalty_softplus_beta,
        ).sum(dim=-1)
        phi_vel = penalty_phi(
            x_vel, self.cfg.joint_velocity_penalty_start, self.cfg.penalty_type,
            self.cfg.penalty_barrier_margin, self.cfg.penalty_softplus_beta,
        ).sum(dim=-1)
        phi_torque = penalty_phi(
            x_torque, self.cfg.joint_torque_penalty_start, self.cfg.penalty_type,
            self.cfg.penalty_barrier_margin, self.cfg.penalty_softplus_beta,
        ).sum(dim=-1)
        return (
            self._lambda_pos * phi_pos
            + self._lambda_vel * phi_vel
            + self._lambda_torque * phi_torque
        )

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
        # early-termination on limit violation disabled
        # out_of_bounds = has_violation # terminate on timeout or violation
        out_of_bounds = torch.zeros_like(time_out)

        dones = time_out | out_of_bounds
        self._current_dones = dones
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
            self.episode_joint_torque_violations[done_indices] = 0.0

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

        # PBRS: reset states are at rest (zero velocities), so Phi(reset) = 0.
        # Clears the previous-episode potential so shaping does not span resets.
        self.prev_potential[env_ids] = 0.0
        
        # Reset target point in a 3D hemisphere around the arm
        num_resets = len(env_ids)
        phi = torch.rand(num_resets, device=self.device) * 2 * math.pi
        costheta = torch.rand(num_resets, device=self.device) # 0 to 1 for hemisphere (z > 0)
        u = torch.rand(num_resets, device=self.device)
        
        theta = torch.acos(costheta)
        r = self.cfg.max_reach_length * torch.pow(u, 1/3)

        # Reject target points too close to the base by resampling invalid entries
        invalid = (r * torch.sin(theta) <= 0.20) | (r * torch.cos(theta) <= 0.45)
        for _ in range(100):
            if not invalid.any():
                break
            n = invalid.sum().item()
            phi[invalid] = torch.rand(n, device=self.device) * 2 * math.pi
            costheta[invalid] = torch.rand(n, device=self.device)
            u[invalid] = torch.rand(n, device=self.device)
            theta[invalid] = torch.acos(costheta[invalid])
            r[invalid] = self.cfg.max_reach_length * torch.pow(u[invalid], 1/3)
            invalid = (r * torch.sin(theta) <= 0.20) | (r * torch.cos(theta) <= 0.45)
    
        x = r * torch.sin(theta) * torch.cos(phi)
        y = r * torch.sin(theta) * torch.sin(phi)
        z = r * torch.cos(theta)
        
        self.target_pos[env_ids, 0] = x
        self.target_pos[env_ids, 1] = y
        self.target_pos[env_ids, 2] = z + 0.1 # Offset Z slightly so it's not in the floor
        
        # Update target visualization
        target_pos_w = self.target_pos + self.scene.env_origins
        #print('target_pos_w:', target_pos_w)
        # if self.sim.has_gui():
        self.target_visualizer.visualize(target_pos_w) #improve speed? 

