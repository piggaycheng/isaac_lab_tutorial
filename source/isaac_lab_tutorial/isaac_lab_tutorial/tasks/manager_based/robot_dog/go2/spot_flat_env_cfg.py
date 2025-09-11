import math

from isaaclab.utils import configclass
from isaaclab.envs import ViewerCfg

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.spot.flat_env_cfg import SpotFlatEnvCfg
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG
from isaaclab.managers import ObservationTermCfg as ObsTerm

from isaac_lab_tutorial.tasks.manager_based.isaac_lab_tutorial.mdp.observations import delta_time


@configclass
class Go2FlatSpotEnvCfg(SpotFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # change terrain to flat
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None

        self.events.add_base_mass.params["asset_cfg"].body_names = "base"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = "base"

        self.terminations.body_contact.params["sensor_cfg"].body_names = ["base", ".*_thigh", ".*_calf"]
        self.terminations.terrain_out_of_bounds = None

        self.rewards.joint_acc.params["asset_cfg"].joint_names = [".*_thigh_joint", ".*_calf_joint"]
        self.rewards.joint_vel.params["asset_cfg"].joint_names = [".*_thigh_joint", ".*_calf_joint"]
        self.rewards.gait.params["synced_feet_pair_names"] = (("FL_foot", "RR_foot"), ("FR_foot", "RL_foot"))

        self.curriculum.terrain_levels = None  # disable terrain curriculum for flat environment

        self.commands.base_velocity = mdp.UniformVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(10.0, 10.0),
            rel_standing_envs=0.02,
            rel_heading_envs=1.0,
            heading_command=True,
            heading_control_stiffness=0.5,
            debug_vis=True,
            ranges=mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
            ),
        )

        self.viewer = ViewerCfg(eye=(10, 10, 10), origin_type="world", env_index=0, asset_name="robot")


@configclass
class Go2FlatSpotEnvCfg_Play(Go2FlatSpotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5


@configclass
class Go2FlatSpotEnvCfg_v1(Go2FlatSpotEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.rewards.air_time_variance.weight = -5.0
        self.rewards.foot_clearance.weight = 2.0
        self.rewards.joint_pos.params["stand_still_scale"] = 15.0


@configclass
class Go2FlatSpotEnvCfg_v1_1(Go2FlatSpotEnvCfg_v1):
    def __post_init__(self):
        super().__post_init__()

        self.rewards.foot_clearance.params["target_height"] = 0.2
        self.rewards.joint_pos.params["stand_still_scale"] = 25.0


@configclass
class Go2FlatSpotEnvCfg_v1_2(Go2FlatSpotEnvCfg_v1_1):
    def __post_init__(self):
        super().__post_init__()

        self.rewards.air_time.params["mode_time"] = 0.5


@configclass
class Go2FlatSpotEnvCfg_v1_3(Go2FlatSpotEnvCfg_v1_2):
    def __post_init__(self):
        super().__post_init__()

        self.rewards.joint_pos.params["stand_still_scale"] = 15.0


@configclass
class Go2FlatSpotEnvCfg_v2(Go2FlatSpotEnvCfg_v1):
    def __post_init__(self):
        super().__post_init__()

        self.rewards.foot_clearance.weight = 3.0
        self.rewards.foot_clearance.params["tanh_mult"] = 3.0
        self.rewards.air_time.params["mode_time"] = 0.5


@configclass
class Go2FlatSpotEnvCfg_v2_1(Go2FlatSpotEnvCfg_v2):
    def __post_init__(self):
        super().__post_init__()

        self.rewards.foot_clearance.weight = 2.0
        self.rewards.foot_clearance.params["tanh_mult"] = 1.5
        self.rewards.air_time.params["mode_time"] = 0.6


@configclass
class Go2FlatSpotEnvCfg_v3(Go2FlatSpotEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.rewards.air_time_variance.weight = -5.0
        self.rewards.foot_clearance.weight = 2.0
        self.rewards.joint_pos.params["stand_still_scale"] = 15.0

        self.observations.policy.delta_time = ObsTerm(func=delta_time)


@configclass
class Go2FlatSpotEnvCfg_Play_v3(Go2FlatSpotEnvCfg_v3):
    def __post_init__(self):
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
