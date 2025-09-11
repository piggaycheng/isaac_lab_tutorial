# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Velocity-based locomotion environments for robot dogs.
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Isaac-Go2-Flat-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:Go2FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:Go2FlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatPPORunnerCfg",
    },
)


gym.register(
    id="Isaac-Go2-Flat-Recurrent-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:Go2FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatRecurrentPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Recurrent-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:Go2FlatRecurrentEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatRecurrentPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Recurrent-Delay-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:Go2FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatRecurrentPPODelayRunnerCfg",
    },
)


gym.register(
    id="Isaac-Go2-Flat-Recurrent-Delay-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:Go2FlatRecurrentEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatRecurrentPPODelayRunnerCfg",
    },
)


gym.register(
    id="Isaac-Go2-Flat-Recurrent-Delay-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:Go2FlatRecurrentDelayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatRecurrentPPODelayRunnerCfg",
    },
)


gym.register(
    id="Isaac-Go2-Flat-Recurrent-Delay-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:Go2FlatRecurrentEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatRecurrentPPODelayRunnerCfg",
    },
)


# ------------------------spot env-----------------------------

gym.register(
    id="Isaac-Go2-Flat-Spot-Recurrent-Delay-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spot_flat_env_cfg:Go2FlatSpotEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatSpotRecurrentPPODelayRunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Spot-Recurrent-Delay-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spot_flat_env_cfg:Go2FlatSpotEnvCfg_Play",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatSpotRecurrentPPODelayRunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Spot-Recurrent-Delay-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spot_flat_env_cfg:Go2FlatSpotEnvCfg_v1",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatSpotRecurrentPPODelayRunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Spot-Recurrent-Delay-v1_1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spot_flat_env_cfg:Go2FlatSpotEnvCfg_v1_1",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatSpotRecurrentPPODelayRunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Spot-Recurrent-Delay-v1_2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spot_flat_env_cfg:Go2FlatSpotEnvCfg_v1_2",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatSpotRecurrentPPODelayRunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Spot-Recurrent-Delay-v1_3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spot_flat_env_cfg:Go2FlatSpotEnvCfg_v1_3",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatSpotRecurrentPPODelayRunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Spot-Recurrent-Delay-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spot_flat_env_cfg:Go2FlatSpotEnvCfg_v2",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatSpotRecurrentPPODelayRunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Spot-Recurrent-Delay-v2_1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spot_flat_env_cfg:Go2FlatSpotEnvCfg_v2_1",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatSpotRecurrentPPODelayRunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Spot-Recurrent-Delay-v3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spot_flat_env_cfg:Go2FlatSpotEnvCfg_v3",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatSpotRecurrentPPODelayRunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Spot-Recurrent-Delay-Play-v3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spot_flat_env_cfg:Go2FlatSpotEnvCfg_Play_v3",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatSpotRecurrentPPODelayRunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Spot-Delay-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spot_flat_env_cfg:Go2FlatSpotEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatSpotPPODelayRunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Spot-Delay-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spot_flat_env_cfg:Go2FlatSpotEnvCfg_Play",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatSpotPPODelayRunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Spot-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spot_flat_env_cfg:Go2FlatSpotEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatSpotPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Spot-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spot_flat_env_cfg:Go2FlatSpotEnvCfg_Play",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatSpotPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Spot-Recurrent-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spot_flat_env_cfg:Go2FlatSpotEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatSpotRecurrentPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Flat-Spot-Recurrent-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spot_flat_env_cfg:Go2FlatSpotEnvCfg_Play",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FlatSpotRecurrentPPORunnerCfg",
    },
)
