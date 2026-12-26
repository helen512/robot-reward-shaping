import gymnasium as gym

from . import agents

gym.register(
    id="Template-Franka-Reach-Direct-v0",
    entry_point="physics_reward.tasks.direct.franka_reach.franka_reach_torque_env:FrankaReachEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_reach_torque_env_cfg:FrankaReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:FrankaReachPPORunnerCfg",
    },
)

gym.register(
    id="Template-Franka-Reach_TaskSpace-Direct-v0",
    entry_point="physics_reward.tasks.direct.franka_reach.franka_reach_taskspace_control_env:FrankaReachEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_reach_position_env_cfg:FrankaReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:FrankaReachPPORunnerCfg",
    },
)

gym.register(
    id="Template-Franka-Reach-OperationalSpace-Direct-v0",
    entry_point="physics_reward.tasks.direct.franka_reach.franka_reach_operational_space_control_env:FrankaReachEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_reach_position_env_cfg:FrankaReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:FrankaReachPPORunnerCfg",
    },
)