import math

from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG
import isaaclab.sim as sim_utils

@configclass
class FrankaReachEnvCfg(DirectRLEnvCfg):
    # env
    decimation = 2
    episode_length_s = 6.0
    # - spaces definition
    action_space = 3
    observation_space = 23
    state_space = 0  # a separate vector with extrao or privileged infor

    # simulation
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=decimation)

    # robot(s)
    robot_cfg: ArticulationCfg = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    # modify to fix base and fix gripper joints
    robot_cfg.spawn.rigid_props.disable_gravity = False
    
    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=8192, env_spacing=2.0, replicate_physics=True)

    # target point
    target_radius = 0.02
    target_color = (1.0, 0.0, 0.0)
    max_reach_length = 0.75 # Franka max reach is ~0.85m

    # custom parameters/scales
    # - controllable joint
    arm_joint_names = ["panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7"]

    # - action scale
    action_scale = 0.2 # [m]
    # action_scale = 1.0  # [N]

    joint_velocity_limits = tuple(x / 180.0 * math.pi for x in (150, 150, 150, 150, 180, 180, 180))
    
    # - reward scales
    reward_type = "control"  # "control", "energy", or "pbrs"
    rew_scale_dist = 1.0
    rew_scale_ctrl = -1e-6
    # rew_scale_joint_limit = -2/action_scale
    # rew_scale_vel_limit = -2 / action_scale
    rew_scale_joint_limit = 0
    rew_scale_vel_limit = 0
    rew_scale_energy = 1e-3

    # - PBRS (potential-based reward shaping) with kinetic energy as potential
    #   Phi(s) = -rew_scale_pbrs * kinetic_energy(s)
    #   F(s, s') = rew_pbrs_gamma * Phi(s') - Phi(s)   (added to the base reward)
    #   rew_pbrs_gamma should match the PPO discount for policy invariance.
    rew_scale_pbrs = 1e-3
    rew_pbrs_gamma = 0.99

    # - joint-constraint penalty (see franka_reach_nolimit_paper/joint_constraint.md)
    #   Adds  -lambda * phi(x)  for the joint-position, joint-velocity and
    #   joint-torque constraints, where x is the normalized constraint coordinate
    #   (|x| = 1 at the limit).
    #   penalty_type selects the form for ALL constraints; None => no penalty.
    #   One of "linear", "quadratic", "log", "softplus", or None. Overridden by the
    #   --penalty_type CLI arg in train.py.
    penalty_type = None
    # penalty turns on once a joint reaches this fraction of its (normalized) limit
    joint_limit_penalty_start = 0.95      # position
    joint_velocity_penalty_start = 0.95   # velocity
    joint_torque_penalty_start = 0.95     # torque (effort limit)
    # log barrier: clamp the normalized distance-to-limit to this margin (avoids divergence)
    penalty_barrier_margin = 1e-3
    # softplus sharpness in normalized-coordinate units (1/(1-start) spans the danger zone)
    penalty_softplus_beta = 20.0

    normalize_obs = False

    # number of final timesteps to average for the episode-end distance metric
    last_n_timesteps = 10

    # - success-rate evaluation
    success_rate = True  # evaluate policy success rate during training
    eval_env = 100  # number of episodes per evaluation
    eval_frequency = 10  # evaluate every N PPO iterations
    success_threshold = 0.05  # [m] episode-end fingertip-target distance counted as success

