import math

from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG
import isaaclab.sim as sim_utils


@configclass
class FrankaPushEnvCfg(DirectRLEnvCfg):
    # env
    decimation = 2
    episode_length_s = 6.0
    # - spaces definition
    action_space = 3
    # ee_pos(3) + ee_vel(3) + arm_joint_pos(7) + arm_joint_vel(7) + cube_pos(3) + target_pos(3)
    observation_space = 26
    state_space = 0  # a separate vector with extra or privileged info

    # simulation
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=decimation)

    # robot(s) -- identical setting to franka_reach
    robot_cfg: ArticulationCfg = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    # modify to fix base and fix gripper joints
    robot_cfg.spawn.rigid_props.disable_gravity = False

    # cube to be pushed (a free rigid body resting on the floor)
    cube_size = 0.07  # [m] side length of the cube
    cube_mass = 0.1   # [kg]
    cube_color = (0.0, 0.45, 0.85)
    cube_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(cube_size, cube_size, cube_size),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=1,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=cube_mass),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.6, dynamic_friction=0.6, restitution=0.0
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=cube_color),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.45, 0.0, cube_size / 2)),
    )

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=8192, env_spacing=2.0, replicate_physics=True)

    # target marker (red dot on the floor showing where the cube should be pushed)
    target_radius = 0.03
    target_color = (1.0, 0.0, 0.0)

    # cube / target spawn annulus on the floor, radius measured from the arm base.
    # min keeps the cube away from the base; max keeps it within the Franka's
    # end-effector reach when the hand is lowered to floor level.
    min_spawn_radius = 0.40
    max_spawn_radius = 0.55
    # ensure the cube and target are far enough apart that the cube must actually be pushed
    min_cube_target_dist = 0.15

    # custom parameters/scales
    # - controllable joint
    arm_joint_names = ["panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7"]

    # - action scale
    action_scale = 0.1  # [m] per-step pose_rel delta; small enough to keep joint motion within limits at decimation=2

    joint_velocity_limits = tuple(x / 180.0 * math.pi for x in (150, 150, 150, 150, 180, 180, 180))

    # - reward scales
    reward_type = "control"  # "control", "energy", "pbrs", or None (distance-only / "no reward")
    rew_scale_dist = 1.0
    rew_scale_ctrl = -1e-6
    # negative => penalty (same sign convention as rew_scale_ctrl). Multiplies the
    # arm's kinetic energy (J). KE during OSC motion is ~0.1-1 J, so -1e-2 yields a
    # ~1e-3..1e-2 penalty, the same order as the control penalty (~sum(tau^2)*1e-6)
    # and well below the distance reward (~0.1-1), i.e. a gentle motion regularizer.
    # Tune against the logged "arm_kinetic_energy" metric.
    rew_scale_energy = -1e-3
    # - PBRS (potential-based reward shaping) with kinetic energy as potential.
    #   Phi(s) = -rew_scale_pbrs * kinetic_energy(s)   (positive scale => lower KE is better)
    #   F(s, s') = rew_pbrs_gamma * Phi(s') - Phi(s), added to the base (dist + ee_cube) reward.
    #   rew_pbrs_gamma should match the PPO discount for policy invariance.
    rew_scale_pbrs = 1e-3
    rew_pbrs_gamma = 0.99
    # penalty applied on the step an episode terminates due to a joint-limit violation
    termination_penalty = 100.0

    # - joint-constraint penalty (see franka_reach_nolimit_paper/joint_constraint.md)
    #   Adds  -lambda * phi(x)  for joint-position and joint-velocity constraints,
    #   where x is the normalized constraint coordinate (|x| = 1 at the limit).
    #   penalty_type selects the form for BOTH constraints; None => no penalty.
    #   One of "linear", "quadratic", "log", "softplus", or None. Overridden by the
    #   --penalty_type CLI arg in train.py.
    penalty_type = None
    # penalty turns on once a joint reaches this fraction of its (normalized) limit
    joint_limit_penalty_start = 0.95      # position
    joint_velocity_penalty_start = 0.95   # velocity
    # log barrier: clamp the normalized distance-to-limit to this margin (avoids divergence)
    penalty_barrier_margin = 1e-3
    # softplus sharpness in normalized-coordinate units (1/(1-start) spans the danger zone)
    penalty_softplus_beta = 20.0

    normalize_obs = False

    # number of final timesteps to average for the episode-end distance metric
    last_n_timesteps = 10

    # - success-rate evaluation (same metric/output format as franka_reach)
    success_rate = True  # evaluate policy success rate during training
    eval_env = 100  # number of episodes per evaluation
    eval_frequency = 10  # evaluate every N PPO iterations
    success_threshold = 0.05  # [m] episode-end cube-target distance counted as success

    # debug diagnostics (A1/A2/A3 in doc/concern.md). When True, emit extra
    # TensorBoard keys under the "debug/" prefix. No effect on dynamics/rewards.
    debug = True
    n_radius_bins = 5  # bins across [min_spawn_radius, max_spawn_radius]
