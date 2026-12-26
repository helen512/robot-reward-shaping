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

from .jaco_reach_position_env_cfg import JacoReachEnvCfg
from .energy_cal import compute_articulation_energy


def _zero_implicit_actuator_pd(arm_actuator, damping: float = 0.0) -> None:
    """Zero out implicit-actuator stiffness so OSC can drive efforts directly.

    Damping is left configurable (default 0.0) and applied via PhysX's *implicit*
    drive, which integrates qdot_new = (qdot_old + dt*tau_ext/I) / (1 + dt*k/I) and
    is unconditionally stable for any positive k. This is the right place for
    velocity dissipation: an explicit `tau -= k*qdot` term added on top of OSC
    blows up when k > 2*I/dt, which the smallest Kinova wrist inertia
    (~2.5e-4 kg*m^2) easily triggers at dt=16.7 ms.
    """
    if isinstance(arm_actuator.stiffness, dict):
        arm_actuator.stiffness = {k: 0.0 for k in arm_actuator.stiffness}
    else:
        arm_actuator.stiffness = 0.0
    if isinstance(arm_actuator.damping, dict):
        arm_actuator.damping = {k: float(damping) for k in arm_actuator.damping}
    else:
        arm_actuator.damping = float(damping)


class JacoReachEnv(DirectRLEnv):
    cfg: JacoReachEnvCfg

    def __init__(self, cfg: JacoReachEnvCfg, render_mode: str | None = None, **kwargs):
        # Zero implicit-actuator stiffness so OSC drives efforts directly. Keep
        # implicit damping (from cfg.joint_damping) so wrist roll joints don't
        # drift unconstrained, while staying stable at any value.
        _zero_implicit_actuator_pd(
            cfg.robot_cfg.actuators["arm"],
            damping=getattr(cfg, "joint_damping", 0.0),
        )
        cfg.robot_cfg.spawn.rigid_props.disable_gravity = False

        super().__init__(cfg, render_mode, **kwargs)

        self._arm_dof_idx, _ = self.robot.find_joints("j2n7s300_joint_[1-7]")
        self._finger_dof_idx, _ = self.robot.find_joints(".*_joint_finger.*")
        self._hand_body_idx, _ = self.robot.find_bodies(cfg.ee_body_name_expr)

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
        self.completed_ep_final_dist = torch.zeros(self.num_envs, device=self.device)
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

        # Setup Operational Space Controller.
        # NOTE: full inertial decoupling inverts (J M^-1 J^T) and torch.inverse() of a near-singular
        # 6x6 matrix readily produces NaNs that propagate into joint torques -> physics -> obs.
        # Respect the cfg flag (defaults to False) so it can be toggled without editing code.
        # gravity is enabled in __init__, so OSC must compensate for it; without
        # gravity_compensation the arm simply droops and the policy has no way
        # to drive the EE upward against gravity.
        osc_cfg = OperationalSpaceControllerCfg(
            target_types=["pose_rel"],
            impedance_mode="fixed",
            inertial_dynamics_decoupling=getattr(self.cfg, "osc_inertial_dynamics_decoupling", False),
            partial_inertial_dynamics_decoupling=False,
            gravity_compensation=True,
            motion_stiffness_task=(300.0, 300.0, 300.0, 300.0, 300.0, 300.0),
            motion_damping_ratio_task=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            motion_control_axes_task=[1, 1, 1, 1, 1, 1],
            nullspace_control="position",
        )
        self.osc = OperationalSpaceController(osc_cfg, num_envs=self.num_envs, device=self.device)

        self._debug_nan_reported = False
        self._debug_nan_step = 0

        # Velocity-violation diagnostics: counts how often each joint trips its limit
        # and tracks running peak magnitudes so we can tell which joint is the offender.
        self._debug_vel_step = 0
        self._debug_vel_print_every = 200  # print stats every N env steps
        self._debug_vel_violation_count = torch.zeros(
            len(self._arm_dof_idx), device=self.device
        )
        self._debug_vel_peak = torch.zeros(
            len(self._arm_dof_idx), device=self.device
        )
        self._debug_torque_peak = torch.zeros(
            len(self._arm_dof_idx), device=self.device
        )

        # EE motion diagnostics: average EE position/speed and correlation with the
        # commanded action. If commanded ~ 2 mm/step but observed |dEE| ~ 0.01 mm,
        # the OSC has no authority (gravity, damping, or stiffness mis-tuning).
        self._debug_ee_speed_sum = torch.zeros((), device=self.device)
        self._debug_ee_count = 0
        self._debug_cmd_norm_sum = torch.zeros((), device=self.device)
        self._debug_ee_pos_prev: torch.Tensor | None = None

        # Drift trace for env 0: log per-step |arm_vel| for the first
        # _debug_trace_max_steps steps after each reset. If j5/j7 ramp from 0
        # to ~1 rad/s and stay there it's the unconstrained-drift signature.
        self._debug_trace_env_id = 0
        self._debug_trace_max_steps = 20
        self._debug_trace_step = self._debug_trace_max_steps  # disabled until first reset
        self._debug_trace_episode = 0
        self._debug_trace_max_episodes = 3  # only print first few episodes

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

        # Null-space target: drive redundant DOFs toward the centre of joint limits.
        # Continuous joints (e.g. Kinova j_1/3/5/7) have +/-inf limits, so the naive mean is
        # NaN. Fall back to the default joint pose for those, which is finite by construction.
        soft_limits = self.robot.data.soft_joint_pos_limits[:, self._arm_dof_idx, :]
        joint_centers = torch.mean(soft_limits, dim=-1)
        finite_centers = torch.isfinite(joint_centers)
        if not finite_centers.all():
            default_arm_pos = self.robot.data.default_joint_pos[:, self._arm_dof_idx]
            joint_centers = torch.where(finite_centers, joint_centers, default_arm_pos)

        # M_full = self.robot.root_physx_view.get_generalized_mass_matrices()
        # J_full = self.robot.root_physx_view.get_jacobians()

        # print("is_fixed_base:", self.robot.is_fixed_base)
        # print("num robot dofs:", self.robot.num_joints if hasattr(self.robot, "num_joints") else "unknown")
        # print("M_full shape:", M_full.shape)
        # print("J_full shape:", J_full.shape)
        # print("arm_dof_idx:", self._arm_dof_idx)

        # M_full = self.robot.root_physx_view.get_generalized_mass_matrices()
        # M_arm = M_full[:, self._arm_dof_idx, :][:, :, self._arm_dof_idx]

        # print("M_arm shape:", M_arm.shape)
        # print("M_arm finite:", torch.isfinite(M_arm).all().item())
        # print("M_arm symmetry error:", torch.max(torch.abs(M_arm - M_arm.transpose(-1, -2))).item())

        # eigvals = torch.linalg.eigvalsh(M_arm)
        # print("M_arm min eig:", eigvals.min().item())
        # print("M_arm max eig:", eigvals.max().item())
        # print("M_arm condition approx:", (eigvals.max(dim=-1).values / eigvals.min(dim=-1).values.clamp_min(1e-8)).max().item())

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

        # Diagnose & sanitize: NaN/Inf torques destroy the simulation state and surface
        # later as NaN observations. Report once and replace bad values with zero.
        bad = ~torch.isfinite(joint_efforts)
        if bad.any():
            if not self._debug_nan_reported:
                bad_envs = bad.any(dim=-1)
                first_bad = int(bad_envs.nonzero(as_tuple=False)[0].item())
                print(
                    "[JacoReachEnv][NaN] non-finite OSC torques detected: "
                    f"count={int(bad.sum().item())} envs_affected={int(bad_envs.sum().item())} "
                    f"first_env={first_bad} torques={joint_efforts[first_bad].tolist()}"
                )
                print(
                    f"[JacoReachEnv][NaN]   joint_pos={joint_pos[first_bad].tolist()}\n"
                    f"[JacoReachEnv][NaN]   joint_vel={joint_vel[first_bad].tolist()}\n"
                    f"[JacoReachEnv][NaN]   ee_pose_b={ee_pose_b[first_bad].tolist()}\n"
                    f"[JacoReachEnv][NaN]   ee_vel_b={ee_vel_b[first_bad].tolist()}\n"
                    f"[JacoReachEnv][NaN]   action={self.actions[first_bad].tolist()}"
                )
                print(
                    "[JacoReachEnv][NaN]   mass_matrix finite="
                    f"{bool(torch.isfinite(mass_matrix[first_bad]).all().item())} "
                    f"jacobian_b finite={bool(torch.isfinite(jacobian_b[first_bad]).all().item())} "
                    f"gravity finite={bool(torch.isfinite(gravity[first_bad]).all().item())} "
                    f"joint_centers finite={bool(torch.isfinite(joint_centers[first_bad]).all().item())} "
                    f"joint_centers={joint_centers[first_bad].tolist()}"
                )
                self._debug_nan_reported = True
            joint_efforts = torch.nan_to_num(joint_efforts, nan=0.0, posinf=0.0, neginf=0.0)

        # NOTE: previously we subtracted `cfg.joint_damping * joint_vel` here.
        # That is an *explicit* damping term and is unstable when k * dt > 2 * I,
        # which the Kinova wrist (I ~ 2.5e-4) easily violates at dt = 16.7 ms,
        # producing the ringing seen in [drift-trace]. Damping now lives in the
        # implicit actuator (set in __init__), which PhysX integrates implicitly
        # and is stable at any positive damping.

        # Track per-joint peak |torque| across all envs for diagnostics; combined with the
        # velocity peaks below this tells us whether OSC is over-driving specific joints.
        finite_efforts = torch.nan_to_num(joint_efforts, nan=0.0, posinf=0.0, neginf=0.0)
        torque_max = finite_efforts.abs().amax(dim=0)
        self._debug_torque_peak = torch.maximum(self._debug_torque_peak, torque_max)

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
            obs = obs / 3.0

        if not torch.isfinite(obs).all():
            # Find which channel is bad and print the offending values once per occurrence.
            channels = {
                "ee_pos": ee_pos,
                "ee_vel": ee_vel,
                "target_pos": self.target_pos,
                "arm_joint_pos": arm_joint_pos,
                "arm_joint_vel": arm_joint_vel,
            }
            bad_envs = (~torch.isfinite(obs)).any(dim=-1)
            first_bad = int(bad_envs.nonzero(as_tuple=False)[0].item())
            offenders = {
                name: int((~torch.isfinite(t)).any(dim=-1).sum().item())
                for name, t in channels.items()
            }
            print(
                f"[JacoReachEnv][NaN-obs] step={self._debug_nan_step} "
                f"envs_with_nan={int(bad_envs.sum().item())} per_channel={offenders}"
            )
            for name, t in channels.items():
                if not torch.isfinite(t[first_bad]).all():
                    print(f"[JacoReachEnv][NaN-obs]   {name}[{first_bad}]={t[first_bad].tolist()}")
            obs = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

        self._debug_nan_step += 1
        observations = {"policy": obs}
        return observations

    def _get_rewards(self) -> torch.Tensor:
        fingertip_pos = self.robot.data.body_pos_w[:, self._hand_body_idx[0]] - self.scene.env_origins
        dist = torch.norm(fingertip_pos - self.target_pos, dim=-1)
        
        # distance reward
        rew_dist = -dist * self.cfg.rew_scale_dist
        
        # joint limit penalty (logbarrier)
        arm_pos = self.robot.data.joint_pos[:, self._arm_dof_idx]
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
        arm_vel = self.robot.data.joint_vel[:, self._arm_dof_idx]
        # print('arm_vel:', arm_vel)
        vel_limits = self.joint_velocity_limits
        # print('vel_limits:', vel_limits)
        rew_vel_limit = torch.sum(torch.clamp(-torch.log(torch.clamp(vel_limits - torch.abs(arm_vel), min=margin)), min=0.0), dim=-1) * self.cfg.rew_scale_vel_limit
        
        if self.cfg.reward_type == "control":
            # control penalty
            applied_torques = self.robot.data.applied_torque[:, self._arm_dof_idx]
            rew_ctrl = torch.sum(torch.square(applied_torques), dim=-1) * self.cfg.rew_scale_ctrl
            # total_reward = rew_dist + rew_ctrl + rew_joint_limit + rew_vel_limit
            total_reward = rew_dist + rew_ctrl
        elif self.cfg.reward_type == "energy":
            # energy reward
            energy_dict = compute_articulation_energy(self.robot)
            total_energy = energy_dict["total"]
            rew_energy = -total_energy * self.cfg.rew_scale_energy
            # total_reward = rew_dist + rew_energy + rew_joint_limit + rew_vel_limit
            total_reward = rew_dist + rew_energy
        else:
            # total_reward = rew_dist + rew_joint_limit + rew_vel_limit
            total_reward = rew_dist
        # rew_close = torch.where(dist < 0.020, 1.0, 0.0)
        # total_reward = total_reward + rew_close
        
        # Check violations
        joint_pos_violations = torch.logical_or(arm_pos < lower_limits, arm_pos > upper_limits).sum(dim=-1, dtype=torch.float)
        joint_vel_violations = (torch.abs(arm_vel) > vel_limits).sum(dim=-1, dtype=torch.float)

        # EE-motion diagnostics: average per-step |dEE| against the average
        # commanded |action|. action_scale=0.002 means a fully saturated tanh
        # asks for 2 mm/step in EE space; if |dEE| is much smaller, the OSC
        # cannot drive the arm and PPO has nothing to learn from.
        ee_pos_now = (
            self.robot.data.body_pos_w[:, self._hand_body_idx[0]]
            - self.scene.env_origins
        )
        if self._debug_ee_pos_prev is not None and self._debug_ee_pos_prev.shape == ee_pos_now.shape:
            d_ee = ee_pos_now - self._debug_ee_pos_prev
            self._debug_ee_speed_sum = self._debug_ee_speed_sum + d_ee.norm(dim=-1).mean()
            self._debug_cmd_norm_sum = (
                self._debug_cmd_norm_sum + self.actions.detach().norm(dim=-1).mean()
            )
            self._debug_ee_count += 1
        self._debug_ee_pos_prev = ee_pos_now.detach().clone()

        # Single-env post-reset velocity trace: confirms whether j5/j7 ramp up
        # and saturate (drift signature) vs. bounce around (policy-driven).
        if self._debug_trace_step < self._debug_trace_max_steps:
            tid = self._debug_trace_env_id
            v_row = arm_vel[tid].detach()
            # print(
            #     f"[JacoReachEnv][drift-trace]   ep={self._debug_trace_episode} "
            #     f"k={self._debug_trace_step:02d} "
            #     f"|v|={[round(float(x), 3) for x in v_row.abs().tolist()]} "
            #     f"v={[round(float(x), 3) for x in v_row.tolist()]}"
            # )
            self._debug_trace_step += 1

        # Per-joint velocity diagnostics: which joint is violating, by how much,
        # and the matching peak OSC torque. Aggregated across envs and printed every
        # _debug_vel_print_every env steps so the log stays readable.
        per_joint_violating = torch.abs(arm_vel) > vel_limits  # [num_envs, 7]
        self._debug_vel_violation_count += per_joint_violating.sum(dim=0).float()
        vel_peak_step = torch.abs(arm_vel).amax(dim=0)
        self._debug_vel_peak = torch.maximum(self._debug_vel_peak, vel_peak_step)

        self._debug_vel_step += 1
        if self._debug_vel_step % self._debug_vel_print_every == 0:
            total_env_steps = self._debug_vel_print_every * self.num_envs
            frac_violating = self._debug_vel_violation_count / max(total_env_steps, 1)
            ee_speed_mean = (
                (self._debug_ee_speed_sum / max(self._debug_ee_count, 1)).item()
                if self._debug_ee_count > 0
                else 0.0
            )
            cmd_norm_mean = (
                (self._debug_cmd_norm_sum / max(self._debug_ee_count, 1)).item()
                if self._debug_ee_count > 0
                else 0.0
            )
            # print(
            #     f"[JacoReachEnv][motion] step={self._debug_vel_step} "
            #     f"|dEE|/step(mean)={ee_speed_mean*1000:.3f}mm "
            #     f"|action|/step(mean)={cmd_norm_mean*1000:.3f}mm "
            #     f"frac_violate(j5,j7)=({frac_violating[4].item():.3f},{frac_violating[6].item():.3f}) "
            #     f"peak|tau|(j2,j7)=({self._debug_torque_peak[1].item():.3f},{self._debug_torque_peak[6].item():.3f})"
            # )
            self._debug_vel_violation_count.zero_()
            self._debug_vel_peak.zero_()
            self._debug_torque_peak.zero_()
            self._debug_ee_speed_sum.zero_()
            self._debug_cmd_norm_sum.zero_()
            self._debug_ee_count = 0
        
        violation_mask = torch.logical_or(joint_pos_violations > 0, joint_vel_violations > 0)
        total_reward += torch.where(
            violation_mask,
            torch.full_like(total_reward, -100.0),
            torch.zeros_like(total_reward),
        )

        
        self.episode_joint_pos_violations += joint_pos_violations
        self.episode_joint_vel_violations += joint_vel_violations
        
        self.episode_rewards += total_reward
        self.episode_lengths += 1
        
        n = self.cfg.last_n_timesteps
        step_idx = (self.episode_lengths - 1) % n
        self.last_n_distances[torch.arange(self.num_envs), step_idx.long()] = dist
        
        if hasattr(self, '_current_dones') and self._current_dones.any():
            done_indices = self._current_dones.nonzero(as_tuple=False).squeeze(-1)
            self.completed_ep_final_dist[done_indices] = dist[done_indices]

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
        }
        
        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.joint_pos = self.robot.data.joint_pos
        self.joint_vel = self.robot.data.joint_vel

        arm_pos = self.joint_pos[:, self._arm_dof_idx]
        arm_vel = self.joint_vel[:, self._arm_dof_idx]
        lower_limits = self.robot.data.soft_joint_pos_limits[:, self._arm_dof_idx, 0]
        upper_limits = self.robot.data.soft_joint_pos_limits[:, self._arm_dof_idx, 1]
        vel_limits = self.joint_velocity_limits

        pos_violation = torch.logical_or(arm_pos < lower_limits, arm_pos > upper_limits).any(dim=-1)
        vel_violation = (torch.abs(arm_vel) > vel_limits).any(dim=-1)
        has_violation = torch.logical_or(pos_violation, vel_violation)

        time_out = self.episode_length_buf >= self.max_episode_length - 1
        out_of_bounds = has_violation
        
        dones = time_out | out_of_bounds
        # dones = time_out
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
            
        return out_of_bounds, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        # Re-arm the post-reset velocity trace if env 0 was just reset.
        if (
            self._debug_trace_episode < self._debug_trace_max_episodes
            and torch.is_tensor(env_ids)
            and (env_ids == self._debug_trace_env_id).any().item()
        ):
            self._debug_trace_step = 0
            self._debug_trace_episode += 1
            # print(
            #     f"[JacoReachEnv][drift-trace] episode={self._debug_trace_episode} "
            #     f"env={self._debug_trace_env_id} reset; logging next "
            #     f"{self._debug_trace_max_steps} steps"
            # )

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
        costheta = torch.rand(num_resets, device=self.device)
        u = torch.rand(num_resets, device=self.device)
        
        theta = torch.acos(costheta)
        r = self.cfg.max_reach_length * torch.pow(u, 1/3)

        invalid = (r * torch.sin(theta) <= 0.20) | (r * torch.cos(theta) <= 0.45)
        for _ in range(100):
            if not invalid.any():
                break
            n_invalid = invalid.sum().item()
            phi[invalid] = torch.rand(n_invalid, device=self.device) * 2 * math.pi
            costheta[invalid] = torch.rand(n_invalid, device=self.device)
            u[invalid] = torch.rand(n_invalid, device=self.device)
            theta[invalid] = torch.acos(costheta[invalid])
            r[invalid] = self.cfg.max_reach_length * torch.pow(u[invalid], 1/3)
            invalid = (r * torch.sin(theta) <= 0.20) | (r * torch.cos(theta) <= 0.45)
    
        x = r * torch.sin(theta) * torch.cos(phi)
        y = r * torch.sin(theta) * torch.sin(phi)
        z = r * torch.cos(theta)
        
        self.target_pos[env_ids, 0] = x
        self.target_pos[env_ids, 1] = y
        self.target_pos[env_ids, 2] = z + 0.1
        
        target_pos_w = self.target_pos + self.scene.env_origins
        self.target_visualizer.visualize(target_pos_w)
