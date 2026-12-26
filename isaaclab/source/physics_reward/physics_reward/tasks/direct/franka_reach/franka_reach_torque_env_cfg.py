import math

from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG
import isaaclab.sim as sim_utils

@configclass
class FrankaReachEnvCfg(DirectRLEnvCfg):
    # env
    decimation = 2
    episode_length_s = 6.0
    # - spaces definition
    action_space = 7
    observation_space = 27
    state_space = 0  # a separate vector with extrao or privileged infor

    # simulation
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=decimation)

    # robot(s)
    robot_cfg: ArticulationCfg = FRANKA_PANDA_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    # modify to fix base and fix gripper joints
    robot_cfg.spawn.rigid_props.disable_gravity = False
    
    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=2.0, replicate_physics=True)

    # target point
    target_radius = 0.02
    target_color = (1.0, 0.0, 0.0)
    max_reach_length = 0.85 # Franka max reach is ~0.85m

    # custom parameters/scales
    # - controllable joint
    arm_joint_names = ["panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7"]
    
    # # - physics parameters for max kinetic energy calculation
    # # Franka Panda approximate link masses (kg)
    # link_masses = [4.97, 0.646, 3.228, 3.587, 1.225, 1.666, 0.735, 0.73]
    # # Franka Panda joint velocity limits (rad/s)
    # joint_vel_limits = [2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61]
    # # Approximate max translational velocity (m/s) based on reach and joint limits
    # max_ee_vel = 2.0 
    
    # # Calculate a rough upper bound for max kinetic energy (Joules)
    # # Using 1/2 * m_total * v_max^2 + 1/2 * sum(I_i * omega_max^2)
    # # Simplified to just translational energy of total mass for a conservative upper bound
    # max_kinetic_energy = 0.5 * sum(link_masses) * (max_ee_vel ** 2)
    
    # - action scale
    action_scale = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)  # [N]
    # action_scale = 1.0  # [N]

    joint_velocity_limits = tuple(x / 180.0 * math.pi for x in (150, 150, 150, 150, 180, 180, 180))
    
    # - reward scales
    reward_type = "control"  # "control" or "energy"
    rew_scale_dist = 1.0
    rew_scale_ctrl = -1e-6
    rew_scale_joint_limit = 0
    rew_scale_vel_limit = 0
    rew_scale_energy = 1e-4
    
    normalize_obs = False

    # number of final timesteps to average for the episode-end distance metric
    last_n_timesteps = 10

