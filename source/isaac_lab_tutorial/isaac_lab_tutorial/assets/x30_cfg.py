# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for X30 robot based on provided URDF.

This configuration is based on the X30 quadruped robot URDF provided by the user.
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets.articulation import ArticulationCfg

##
# Configuration
##

USD_FILE_PATH = "C:/Users/yucheng/Documents/omniverse/X30/X30/X30.usd"


X30_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_FILE_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.6),  # Initial position - adjust height as needed
        joint_pos={
            # Hip X joints (abduction/adduction)
            "FL_HipX_joint": -0.1,
            "FR_HipX_joint": 0.1,
            "HL_HipX_joint": -0.1,
            "HR_HipX_joint": 0.1,
            # Hip Y joints (flexion/extension) - slight forward lean
            "FL_HipY_joint": -0.8,
            "FR_HipY_joint": -0.8,
            "HL_HipY_joint": -1.0,
            "HR_HipY_joint": -1.0,
            # Knee joints - bent to support body
            "FL_Knee_joint": 1.5,
            "FR_Knee_joint": 1.5,
            "HL_Knee_joint": 1.5,
            "HR_Knee_joint": 1.5,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hip_joints": DCMotorCfg(
            joint_names_expr=[".*_HipX_joint", ".*_HipY_joint"],
            # Hip joint specifications from URDF
            effort_limit=84.0,
            saturation_effort=84.0,
            velocity_limit=17.5,
            stiffness=120.0,
            damping=0.8,
            friction=0.03,  # From URDF dynamics
        ),
        "knee_joints": DCMotorCfg(
            joint_names_expr=[".*_Knee_joint"],
            # Knee joint specifications from URDF
            effort_limit=180.0,
            saturation_effort=180.0,
            velocity_limit=16.1,
            stiffness=120.0,  # Higher stiffness for knee joints
            damping=0.8,
            friction=0.03,  # From URDF dynamics
        ),
    },
)
"""Configuration of X30 quadruped robot using DC motor actuators.

Joint naming convention from URDF:
- FL: Front Left, FR: Front Right, HL: Hind Left, HR: Hind Right
- HipX: Hip abduction/adduction (roll)
- HipY: Hip flexion/extension (pitch)
- Knee: Knee flexion/extension
"""


# Alternative configuration with separate actuator groups for different joint types
X30_DETAILED_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_FILE_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.4),
        joint_pos={
            "FL_HipX_joint": 0.0,
            "FR_HipX_joint": 0.0,
            "HL_HipX_joint": 0.0,
            "HR_HipX_joint": 0.0,
            "FL_HipY_joint": 0.8,
            "FR_HipY_joint": 0.8,
            "HL_HipY_joint": 1.0,
            "HR_HipY_joint": 1.0,
            "FL_Knee_joint": -1.5,
            "FR_Knee_joint": -1.5,
            "HL_Knee_joint": -1.5,
            "HR_Knee_joint": -1.5,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hip_x": DCMotorCfg(
            joint_names_expr=[".*_HipX_joint"],
            effort_limit=84.0,  # From URDF
            saturation_effort=84.0,
            velocity_limit=17.5,
            stiffness=25.0,
            damping=0.5,
            friction=0.03,
        ),
        "hip_y": DCMotorCfg(
            joint_names_expr=[".*_HipY_joint"],
            effort_limit=84.0,  # From URDF
            saturation_effort=84.0,
            velocity_limit=17.5,
            stiffness=25.0,
            damping=0.5,
            friction=0.03,
        ),
        "knee": DCMotorCfg(
            joint_names_expr=[".*_Knee_joint"],
            effort_limit=180.0,  # From URDF
            saturation_effort=180.0,
            velocity_limit=16.1,  # From URDF
            stiffness=30.0,  # Higher stiffness for knee joints
            damping=0.8,
            friction=0.03,
        ),
    },
)
"""Detailed configuration of X30 with separate actuator groups for different joint types."""
