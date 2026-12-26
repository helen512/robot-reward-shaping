import math
import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.controllers import OperationalSpaceController, OperationalSpaceControllerCfg
import isaaclab.utils.math as math_utils

from .franka_push_position_env_cfg import FrankaPushEnvCfg
from .energy_cal import compute_articulation_energy
from .penalty import normalized_position, normalized_velocity, penalty_phi, penalty_phi_ref


class FrankaPushEnv(DirectRLEnv):
    cfg: FrankaPushEnvCfg

    def __init__(self, cfg: FrankaPushEnvCfg, render_mode: str | None = None, **kwargs):
        # Zero out actuator PD gains so the OSC can apply effort (torque) directly
        cfg.robot_cfg.actuators["panda_shoulder"].stiffness = 0.0
        cfg.robot_cfg.actuators["panda_shoulder"].damping = 0.0
        cfg.robot_cfg.actuators["panda_forearm"].stiffness = 0.0
        cfg.robot_cfg.actuators["panda_forearm"].damping = 0.0
        cfg.robot_cfg.spawn.rigid_props.disable_gravity = False

        super().__init__(cfg, render_mode, **kwargs)

        self._arm_dof_idx, _ = self.robot.find_joints("panda_joint.*")
        self._finger_dof_idx, _ = self.robot.find_joints("panda_finger_joint.*")
        self._hand_body_idx, _ = self.robot.find_bodies("panda_hand")

        self.joint_pos = self.robot.data.joint_pos
        self.joint_vel = self.robot.data.joint_vel

        # Target point (where the cube should end up), in env frame
        self.target_pos = torch.zeros((self.num_envs, 3), device=self.device)

        # Log episode stats
        self.episode_rewards = torch.zeros(self.num_envs, device=self.device)
        self.episode_lengths = torch.zeros(self.num_envs, device=self.device)
        self.episode_joint_pos_violations = torch.zeros(self.num_envs, device=self.device)
        self.episode_joint_vel_violations = torch.zeros(self.num_envs, device=self.device)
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

        # debug diagnostics (A1/A2/A3 in doc/concern.md)
        self.cube_radius = torch.zeros(self.num_envs, device=self.device)
        self.target_radius = torch.zeros(self.num_envs, device=self.device)
        self.cube_radius_bin = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.completed_ep_pos_viol = torch.zeros(self.num_envs, device=self.device)

        # Setup target visualizer (red dot on the floor)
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

        # EE position visualizer (green dot)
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

        # Setup Operational Space Controller (identical setting to franka_reach)
        osc_cfg = OperationalSpaceControllerCfg(
            target_types=["pose_rel"],
            impedance_mode="fixed",
            inertial_dynamics_decoupling=True,
            partial_inertial_dynamics_decoupling=False,
            gravity_compensation=True,
            motion_stiffness_task=(300.0, 300.0, 300.0, 300.0, 300.0, 300.0),
            motion_damping_ratio_task=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            motion_control_axes_task=[1, 1, 1, 1, 1, 1],
            nullspace_control="position",
        )
        self.osc = OperationalSpaceController(osc_cfg, num_envs=self.num_envs, device=self.device)

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.cube = RigidObject(self.cfg.cube_cfg)
        # add ground plane
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())

        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # we need to explicitly filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        # add articulation and rigid object to scene
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["cube"] = self.cube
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

        # EE marker
        self.ee_visualizer.visualize(ee_pos_w)

        arm_joint_pos = self.robot.data.joint_pos[:, self._arm_dof_idx]
        arm_joint_vel = self.robot.data.joint_vel[:, self._arm_dof_idx]

        # cube position in env frame
        cube_pos = self.cube.data.root_pos_w - self.scene.env_origins

        obs = torch.cat(
            (
                ee_pos,
                ee_vel,
                arm_joint_pos,
                arm_joint_vel,
                cube_pos,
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
        # distance between the cube and the target position
        cube_pos = self.cube.data.root_pos_w - self.scene.env_origins
        ee_pos = self.robot.data.body_pos_w[:, self._hand_body_idx[0]] - self.scene.env_origins
        dist_cube_target = torch.norm(cube_pos - self.target_pos, dim=-1)
        dist_ee_cube = torch.norm(ee_pos - cube_pos, dim=-1)

        # distance reward (shared across all reward types)
        rew_dist = -dist_cube_target * self.cfg.rew_scale_dist
        rew_ee_cube = -0.5 * dist_ee_cube

        if self.cfg.reward_type == "control":
            # control: -distance - arm torque penalty
            applied_torques = self.robot.data.applied_torque[:, self._arm_dof_idx]
            rew_ctrl = torch.sum(torch.square(applied_torques), dim=-1) * self.cfg.rew_scale_ctrl
            total_reward = rew_dist + rew_ee_cube + rew_ctrl
        elif self.cfg.reward_type == "energy":
            # energy: -distance - kinetic energy of the Franka arm.
            # Use kinetic energy only (not total): potential energy is a near-constant
            # gravitational offset (~m*g*h) that dominates the total and would mostly
            # penalize the arm for being tall / encourage it to droop, which is unrelated
            # to the task. Kinetic energy is a clean penalty on how vigorously it moves.
            # Sign convention matches the control branch: rew_scale_energy is negative and
            # the (non-negative) penalty quantity is multiplied directly.
            energy_dict = compute_articulation_energy(self.robot)
            rew_energy = energy_dict["kinetic"] * self.cfg.rew_scale_energy
            total_reward = rew_dist + rew_ee_cube + rew_energy
        elif self.cfg.reward_type == "pbrs":
            # potential-based reward shaping with kinetic energy as potential.
            # Phi(s) = -rew_scale_pbrs * kinetic_energy(s)  (positive scale => lower KE better)
            # F(s, s') = gamma * Phi(s') - Phi(s), invariant to the optimal policy.
            energy_dict = compute_articulation_energy(self.robot)
            potential = -energy_dict["kinetic"] * self.cfg.rew_scale_pbrs
            rew_pbrs = self.cfg.rew_pbrs_gamma * potential - self.prev_potential
            self.prev_potential = potential.clone()
            total_reward = rew_dist + rew_ee_cube + rew_pbrs
        else:
            # no reward shaping: only the -distance term
            total_reward = rew_dist + rew_ee_cube

        # big penalty on the step the episode terminates due to a joint-limit violation
        # if hasattr(self, "_out_of_bounds"):
        #     total_reward = total_reward - self._out_of_bounds.float() * self.cfg.termination_penalty

        # joint-limit / velocity-limit violation bookkeeping (logging only)
        arm_pos = self.robot.data.joint_pos[:, self._arm_dof_idx]
        arm_vel = self.robot.data.joint_vel[:, self._arm_dof_idx]
        lower_limits = self.robot.data.soft_joint_pos_limits[:, self._arm_dof_idx, 0]
        upper_limits = self.robot.data.soft_joint_pos_limits[:, self._arm_dof_idx, 1]
        vel_limits = self.joint_velocity_limits

        # joint-constraint penalty:  -lambda * phi(x)  for position and velocity
        joint_penalty = self._compute_joint_penalty(arm_pos, arm_vel, lower_limits, upper_limits, vel_limits)
        total_reward = total_reward - joint_penalty

        joint_pos_violations = torch.logical_or(arm_pos < lower_limits, arm_pos > upper_limits).sum(dim=-1, dtype=torch.float)
        joint_vel_violations = (torch.abs(arm_vel) > vel_limits).sum(dim=-1, dtype=torch.float)

        self.episode_joint_pos_violations += joint_pos_violations
        self.episode_joint_vel_violations += joint_vel_violations

        self.episode_rewards += total_reward
        self.episode_lengths += 1

        n = self.cfg.last_n_timesteps
        step_idx = (self.episode_lengths - 1) % n
        self.last_n_distances[torch.arange(self.num_envs), step_idx.long()] = dist_cube_target

        if hasattr(self, '_current_dones') and self._current_dones.any():
            done_indices = self._current_dones.nonzero(as_tuple=False).squeeze(-1)
            self.completed_ep_final_dist[done_indices] = dist_cube_target[done_indices]

        # rsl_rl averages extras["log"] across all envs and all rollout steps.
        # completed_ep_* buffers hold values from the most recently finished episode
        # for each env and stay constant between resets, so the average across steps
        # equals the average across completed episodes.
        if self.has_completed_episode.any():
            valid_mask = self.has_completed_episode
            completed_ep_last_n_dist_log = self.completed_ep_last_n_dist[valid_mask].mean().expand(self.num_envs)
            completed_ep_final_dist_log = self.completed_ep_final_dist[valid_mask].mean().expand(self.num_envs)
        else:
            completed_ep_last_n_dist_log = dist_cube_target
            completed_ep_final_dist_log = dist_cube_target

        self.extras["log"] = {
            "cube_target_distance": dist_cube_target.clone(),
            # alias kept so the repo-root eval.py (which reads "fingertip_target_distance") works unchanged
            "fingertip_target_distance": dist_cube_target.clone(),
            "completed_ep_last_n_dist": completed_ep_last_n_dist_log.clone(),
            "completed_ep_final_dist": completed_ep_final_dist_log.clone(),
            "step_joint_pos_violations": joint_pos_violations.clone(),
            "step_joint_vel_violations": joint_vel_violations.clone(),
            "step_joint_penalty": joint_penalty.clone(),
        }

        # expose the raw kinetic energy so the energy-reward scale can be calibrated
        if self.cfg.reward_type in ("energy", "pbrs"):
            self.extras["log"]["arm_kinetic_energy"] = energy_dict["kinetic"].clone()

        if self.cfg.debug:
            # A1/A2 - per-joint soft-limit violations (fraction of envs saturating each joint)
            per_joint = torch.logical_or(arm_pos < lower_limits, arm_pos > upper_limits).float()
            for j in range(per_joint.shape[-1]):
                self.extras["log"][f"debug/joint_pos_viol_j{j+1}"] = per_joint[:, j].clone()

            # A3 - hard-limit (URDF) violations to compare against the soft count already logged
            hard = self.robot.data.joint_pos_limits[:, self._arm_dof_idx, :]
            hard_viol = torch.logical_or(arm_pos < hard[..., 0], arm_pos > hard[..., 1]).sum(dim=-1, dtype=torch.float)
            self.extras["log"]["debug/step_joint_pos_violations_hard"] = hard_viol.clone()

            # A1/A2 - raw radii
            self.extras["log"]["debug/cube_radius"] = self.cube_radius.clone()
            self.extras["log"]["debug/target_radius"] = self.target_radius.clone()

            # A1/A2 - final_dist & pos_viol bucketed by cube-radius bin (completed episodes)
            overall_pv = (self.completed_ep_pos_viol[self.has_completed_episode].mean().expand(self.num_envs)
                          if self.has_completed_episode.any() else joint_pos_violations)
            for b in range(self.cfg.n_radius_bins):
                in_bin = self.has_completed_episode & (self.cube_radius_bin == b)
                if in_bin.any():
                    fd = self.completed_ep_final_dist[in_bin].mean().expand(self.num_envs)
                    pv = self.completed_ep_pos_viol[in_bin].mean().expand(self.num_envs)
                else:
                    fd, pv = completed_ep_final_dist_log, overall_pv  # keep key present every step
                self.extras["log"][f"debug/final_dist_bin{b}"] = fd.clone()
                self.extras["log"][f"debug/pos_viol_bin{b}"] = pv.clone()

        return total_reward

    def _compute_penalty_lambdas(self) -> None:
        """Compute the penalty scales lambda for the position and velocity penalties.

        lambda = (R_energy_max + dR_task_max) / phi_ref, so that phi at the constraint
        limit has a magnitude comparable to the maximum contribution of the remaining
        reward terms (see franka_reach_nolimit_paper/joint_constraint.md).
        """
        self._penalty_ready = True
        ptype = self.cfg.penalty_type
        if ptype is None:
            self._lambda_pos = 0.0
            self._lambda_vel = 0.0
            return

        # dR_task_max: max one-step task-reward improvement. Each step the EE moves at
        # most action_scale [m], so the cube-target distance (scale rew_scale_dist) and
        # the ee-cube distance (scale 0.5) can each improve by at most action_scale.
        action_scale = float(self.action_scale.max().item())
        dR_task_max = action_scale * (self.cfg.rew_scale_dist + 0.5)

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
        self._lambda_pos = numer / phi_ref_pos
        self._lambda_vel = numer / phi_ref_vel
        print(
            f"[INFO] joint-constraint penalty '{ptype}': R_energy_max={R_energy_max:.4g}, "
            f"dR_task_max={dR_task_max:.4g} -> lambda_pos={self._lambda_pos:.4g}, "
            f"lambda_vel={self._lambda_vel:.4g}"
        )

    def _compute_joint_penalty(self, arm_pos, arm_vel, lower_limits, upper_limits, vel_limits) -> torch.Tensor:
        """Return the per-env joint-constraint penalty  lambda * sum_j phi(x_j)  (>= 0)."""
        if not self._penalty_ready:
            self._compute_penalty_lambdas()
        if self.cfg.penalty_type is None:
            return torch.zeros(self.num_envs, device=self.device)

        x_pos = normalized_position(arm_pos, lower_limits, upper_limits)
        x_vel = normalized_velocity(arm_vel, vel_limits)
        phi_pos = penalty_phi(
            x_pos, self.cfg.joint_limit_penalty_start, self.cfg.penalty_type,
            self.cfg.penalty_barrier_margin, self.cfg.penalty_softplus_beta,
        ).sum(dim=-1)
        phi_vel = penalty_phi(
            x_vel, self.cfg.joint_velocity_penalty_start, self.cfg.penalty_type,
            self.cfg.penalty_barrier_margin, self.cfg.penalty_softplus_beta,
        ).sum(dim=-1)
        return self._lambda_pos * phi_pos + self._lambda_vel * phi_vel

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.joint_pos = self.robot.data.joint_pos
        self.joint_vel = self.robot.data.joint_vel

        arm_pos = self.joint_pos[:, self._arm_dof_idx]
        arm_vel = self.joint_vel[:, self._arm_dof_idx]

        time_out = self.episode_length_buf >= self.max_episode_length - 1

        # only terminate early if the simulation has blown up (non-finite joint state)
        non_finite = torch.logical_or(
            ~torch.isfinite(arm_pos).all(dim=-1),
            ~torch.isfinite(arm_vel).all(dim=-1),
        )
        out_of_bounds = non_finite

        # exposed so _get_rewards can apply the termination penalty this step
        # (penalty currently disabled, so no reward effect from this)
        self._out_of_bounds = out_of_bounds

        dones = time_out | out_of_bounds
        self._current_dones = dones
        if dones.any():
            done_indices = dones.nonzero(as_tuple=False).squeeze(-1)
            n = self.cfg.last_n_timesteps
            valid = torch.clamp(self.episode_lengths[done_indices], min=1, max=n)
            self.completed_ep_last_n_dist[done_indices] = (
                self.last_n_distances[done_indices].sum(dim=-1) / valid
            )
            # per-step mean position-limit violation of the finished episode (A1/A2 debug).
            # divide by the FULL episode length (not the last-n window `valid`) since
            # episode_joint_pos_violations is accumulated over every step of the episode.
            ep_len = torch.clamp(self.episode_lengths[done_indices], min=1)
            self.completed_ep_pos_viol[done_indices] = (
                self.episode_joint_pos_violations[done_indices] / ep_len
            )
            self.has_completed_episode[done_indices] = True
            self.episode_rewards[done_indices] = 0.0
            self.episode_lengths[done_indices] = 0.0
            self.last_n_distances[done_indices] = 0.0
            self.episode_joint_pos_violations[done_indices] = 0.0
            self.episode_joint_vel_violations[done_indices] = 0.0

        return out_of_bounds, time_out

    def _sample_floor_annulus(self, n: int) -> torch.Tensor:
        """Sample n (x, y) points uniformly (by area) in an annulus around the arm base."""
        phi = torch.rand(n, device=self.device) * 2 * math.pi
        u = torch.rand(n, device=self.device)
        r_min = self.cfg.min_spawn_radius
        r_max = self.cfg.max_spawn_radius
        r = torch.sqrt(u * (r_max**2 - r_min**2) + r_min**2)
        return torch.stack([r * torch.cos(phi), r * torch.sin(phi)], dim=-1)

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

        num_resets = len(env_ids)
        cube_z = self.cfg.cube_size / 2

        # --- randomly spawn the cube on the floor, within reach but not too close to the base
        cube_xy = self._sample_floor_annulus(num_resets)

        # --- randomly place the target on the floor, far enough from the cube
        target_xy = self._sample_floor_annulus(num_resets)
        invalid = torch.norm(target_xy - cube_xy, dim=-1) < self.cfg.min_cube_target_dist
        for _ in range(100):
            if not invalid.any():
                break
            m = int(invalid.sum().item())
            target_xy[invalid] = self._sample_floor_annulus(m)
            invalid = torch.norm(target_xy - cube_xy, dim=-1) < self.cfg.min_cube_target_dist

        # record spawn radius from base + bin for the A1/A2 debug diagnostic
        self.cube_radius[env_ids] = torch.norm(cube_xy, dim=-1)
        self.target_radius[env_ids] = torch.norm(target_xy, dim=-1)
        span = self.cfg.max_spawn_radius - self.cfg.min_spawn_radius
        frac = (self.cube_radius[env_ids] - self.cfg.min_spawn_radius) / span
        self.cube_radius_bin[env_ids] = torch.clamp(
            (frac * self.cfg.n_radius_bins).long(), 0, self.cfg.n_radius_bins - 1
        )

        # store target position in env frame (z at cube-center height so the
        # cube-target distance is purely the horizontal pushing error)
        self.target_pos[env_ids, 0] = target_xy[:, 0]
        self.target_pos[env_ids, 1] = target_xy[:, 1]
        self.target_pos[env_ids, 2] = cube_z

        # --- write the cube state to the simulation
        cube_root_state = self.cube.data.default_root_state[env_ids].clone()
        cube_root_state[:, 0] = cube_xy[:, 0] + self.scene.env_origins[env_ids, 0]
        cube_root_state[:, 1] = cube_xy[:, 1] + self.scene.env_origins[env_ids, 1]
        cube_root_state[:, 2] = cube_z + self.scene.env_origins[env_ids, 2]
        # identity orientation, zero velocity
        cube_root_state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
        cube_root_state[:, 7:] = 0.0
        self.cube.write_root_pose_to_sim(cube_root_state[:, :7], env_ids)
        self.cube.write_root_velocity_to_sim(cube_root_state[:, 7:], env_ids)

        # --- update target visualization (red dot resting on the floor surface)
        target_pos_w = self.target_pos.clone()
        target_pos_w[:, 2] = self.cfg.target_radius
        target_pos_w = target_pos_w + self.scene.env_origins
        self.target_visualizer.visualize(target_pos_w)
