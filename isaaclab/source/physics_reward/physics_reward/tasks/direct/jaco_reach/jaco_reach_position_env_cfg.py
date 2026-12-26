import math

from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.kinova import KINOVA_JACO2_N7S300_CFG

@configclass
class JacoReachEnvCfg(DirectRLEnvCfg):
    # env
    decimation = 2
    episode_length_s = 6.0
    # - spaces definition
    action_space = 3
    observation_space = 23
    state_space = 0  # a separate vector with extra or privileged info

    # simulation
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=decimation)

    # robot(s) — ISAAC_NUCLEUS_DIR/Robots/Kinova/Jaco2/J2N7S300/j2n7s300_instanceable.usd
    robot_cfg: ArticulationCfg = KINOVA_JACO2_N7S300_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    # modify to fix base and fix gripper joints
    robot_cfg.spawn.rigid_props.disable_gravity = False
    
    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=8192, env_spacing=2.0, replicate_physics=True)

    # target point
    target_radius = 0.02
    target_color = (1.0, 0.0, 0.0)
    max_reach_length = 0.75

    # custom parameters/scales
    # - controllable joint
    arm_joint_names = [
        "j2n7s300_joint_1",
        "j2n7s300_joint_2",
        "j2n7s300_joint_3",
        "j2n7s300_joint_4",
        "j2n7s300_joint_5",
        "j2n7s300_joint_6",
        "j2n7s300_joint_7",
    ]

    # end-effector link (Kinova URDF naming; matches nucleus USD articulation bodies)
    ee_body_name_expr = "j2n7s300_link_7"

    # OSC: full inertial decoupling inverts (J M^-1 J^T); with a mis-sized Jacobian that yields NaNs.
    # Task-space impedance without that inverse is more tolerant (see operational_space.py compute()).
    osc_inertial_dynamics_decoupling = True

    # - action scale
    action_scale = 0.03 # [m]
    # action_scale = 1.0  # [N]

    joint_velocity_limits = (
        0.628,  # joint 1, 36 deg/s
        0.628,  # joint 2, 36 deg/s
        0.628,  # joint 3, 36 deg/s
        0.628,  # joint 4, 36 deg/s
        0.838,  # joint 5, 48 deg/s
        0.838,  # joint 6, 48 deg/s
        0.838,  # joint 7, 48 deg/s
    )

    # Viscous joint-velocity damping applied on top of OSC torques: tau -= k * qdot.
    # Needed because we zero implicit actuator damping for OSC effort control AND
    # disable gravity, which leaves continuous joints (j1/j3/j5/j7) with no
    # dissipation and lets Coriolis coupling drive them above the velocity limit.
    # Tune in [0.5, 5.0]; 0 disables the feature.
    joint_damping = 2.0
    
 
    # - reward scales
    reward_type = "pbrs"  # "control" or "energy"
    rew_scale_dist = 1.0
    rew_scale_ctrl = -1e-6
    rew_scale_joint_limit = -2/action_scale
    rew_scale_vel_limit = -2 / action_scale
    rew_scale_energy = 1e-3
    
    normalize_obs = False

    # number of final timesteps to average for the episode-end distance metric
    last_n_timesteps = 10
