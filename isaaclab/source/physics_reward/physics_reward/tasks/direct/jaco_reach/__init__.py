import gymnasium as gym

from . import agents

gym.register(
    id="Template-Jaco-Reach-OperationalSpace-Direct-v0",
    entry_point="physics_reward.tasks.direct.jaco_reach.jaco_reach_operational_space_control_env:JacoReachEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jaco_reach_position_env_cfg:JacoReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:JacoReachPPORunnerCfg",
    },
)
