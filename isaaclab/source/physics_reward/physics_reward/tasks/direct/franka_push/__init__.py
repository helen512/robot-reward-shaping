import gymnasium as gym

from . import agents

gym.register(
    id="Template-Franka-Push-OperationalSpace-Direct-v0",
    entry_point="physics_reward.tasks.direct.franka_push.franka_push_operational_space_control_env:FrankaPushEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_push_position_env_cfg:FrankaPushEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:FrankaPushPPORunnerCfg",
    },
)
