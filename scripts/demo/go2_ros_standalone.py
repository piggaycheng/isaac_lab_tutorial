# Copyright (c) 2021-2024, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import carb
import carb.input
import numpy as np
import omni.appwindow  # Contains handle to keyboard
from isaacsim.core.api import World
from isaacsim.core.utils.prims import define_prim
from isaacsim.storage.native import get_assets_root_path
from isaacsim.core.utils.extensions import enable_extension

from isaac_lab_tutorial.policies.go2 import Go2FlatTerrainPolicy

# enable ROS2 bridge extension
enable_extension("isaacsim.ros2.bridge")

simulation_app.update()

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy


class Go2_runner(object):
    def __init__(self, physics_dt, render_dt, folder_path) -> None:
        """
        creates the simulation world with preset physics_dt and render_dt and creates an Go2 robot inside the warehouse

        Argument:
        physics_dt {float} -- Physics downtime of the scene.
        render_dt {float} -- Render downtime of the scene.

        """
        self._world = World(stage_units_in_meters=1.0, physics_dt=physics_dt, rendering_dt=render_dt)

        assets_root_path = get_assets_root_path()
        if assets_root_path is None:
            carb.log_error("Could not find Isaac Sim assets folder")
            return

        # spawn ground scene
        prim = define_prim("/World/Ground", "Xform")
        asset_path = assets_root_path + "/Isaac/Environments/Grid/default_environment.usd"
        prim.GetReferences().AddReference(asset_path)

        self._go2 = Go2FlatTerrainPolicy(
            prim_path="/World/go2",
            name="go2",
            position=np.array([0, 0, 0.8]),
            folder_path=folder_path,
            action_scale=0.2
        )

        self._base_command = np.zeros(3)

        # bindings for keyboard to command
        self._input_keyboard_mapping = {
            # forward command
            "NUMPAD_8": [1.0, 0.0, 0.0],
            "UP": [1.0, 0.0, 0.0],
            # back command
            "NUMPAD_2": [-1.0, 0.0, 0.0],
            "DOWN": [-1.0, 0.0, 0.0],
            # left command
            "NUMPAD_6": [0.0, -1.0, 0.0],
            "RIGHT": [0.0, -1.0, 0.0],
            # right command
            "NUMPAD_4": [0.0, 1.0, 0.0],
            "LEFT": [0.0, 1.0, 0.0],
            # yaw command (positive)
            "NUMPAD_7": [0.0, 0.0, 1.0],
            "N": [0.0, 0.0, 1.0],
            # yaw command (negative)
            "NUMPAD_9": [0.0, 0.0, -1.0],
            "M": [0.0, 0.0, -1.0],
        }
        self.needs_reset = False
        self.first_step = True
        self.ros_node = Go2RosNode()
        self.counter = 0

    def setup(self) -> None:
        """
        Set up keyboard listener and add physics callback

        """
        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._appwindow.get_keyboard()
        self._sub_keyboard = self._input.subscribe_to_keyboard_events(self._keyboard, self._sub_keyboard_event)
        self._world.add_physics_callback("go2_forward", callback_fn=self.on_physics_step)

    def on_physics_step(self, step_size) -> None:
        """
        Physics call back, initialize robot (first frame) and call controller forward function to compute and apply joint torque

        """
        if self.first_step:
            self._go2.initialize()
            self.first_step = False
        elif self.needs_reset:
            self._world.reset(True)
            self.needs_reset = False
            self.first_step = True
            self.ros_node.action = None
        else:
            rclpy.spin_once(self.ros_node, timeout_sec=0)
            self._go2.forward(step_size, self._base_command, self.ros_node.action)
            self.ros_node.publish_obs(self._go2.obs)

    def run(self) -> None:
        """
        Step simulation based on rendering downtime

        """
        # change to sim running
        while simulation_app.is_running():
            self._world.step(render=True)
            self.counter += 1
            if self._world.is_stopped():
                self.needs_reset = True
        return

    def _sub_keyboard_event(self, event, *args, **kwargs) -> bool:
        """
        Keyboard subscriber callback to when kit is updated.

        """

        # when a key is pressed for released  the command is adjusted w.r.t the key-mapping
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            # on pressing, the command is incremented
            if event.input.name in self._input_keyboard_mapping:
                self._base_command += np.array(self._input_keyboard_mapping[event.input.name])

        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            # on release, the command is decremented
            if event.input.name in self._input_keyboard_mapping:
                self._base_command -= np.array(self._input_keyboard_mapping[event.input.name])
        return True

    @property
    def go2(self):
        """
        Getter for the go2 robot

        Returns:
        Go2FlatTerrainPolicy -- The go2 robot policy object.

        """
        return self._go2


class Go2RosNode(Node):
    def __init__(self):
        super().__init__("go2_ros_node")
        self.publisher = self.create_publisher(
            Float64MultiArray,
            "/robot_dog/observation",
            QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                durability=DurabilityPolicy.VOLATILE,
            ))
        self.action_subscriber = self.create_subscription(
            Float64MultiArray,
            "/robot_dog/action",
            self._action_callback,
            QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                durability=DurabilityPolicy.VOLATILE,
            )
        )
        self._action = None

    def publish_obs(self, obs=None):
        """
        Publish the observation to the ROS topic

        """
        msg = Float64MultiArray()
        msg.data = obs.tolist() if obs is not None else []
        self.publisher.publish(msg)

    def _action_callback(self, msg):
        """
        Callback for the action subscriber, updates the robot's action based on the received message

        Argument:
        msg (Float64MultiArray) -- The action message containing the action data

        """
        self._action = np.array(msg.data, dtype=np.float64)

    @property
    def action(self):
        return self._action

    @action.setter
    def action(self, value):
        """
        Setter for the action property, updates the action if it is not None

        Argument:
        value (np.ndarray) -- The action to set

        """
        if value is not None:
            self._action = np.array(value, dtype=np.float64)
        else:
            self._action = None


def main():
    """
    Parse arguments and instantiate the Go2 runner

    """
    import argparse

    parser = argparse.ArgumentParser(description="Go2 Standalone Demo")
    parser.add_argument("--training_folder", type=str, default=None, help="Path to folder contains exported and params")
    args = parser.parse_args()

    if args.training_folder is None:
        raise ValueError("The argument --training_folder must be provided and cannot be None.")

    rclpy.init()

    physics_dt = 1 / 500.0
    render_dt = 1 / 50.0
    runner = Go2_runner(physics_dt=physics_dt, render_dt=render_dt, folder_path=args.training_folder)

    simulation_app.update()
    runner._world.reset()
    simulation_app.update()
    runner.setup()
    simulation_app.update()
    runner.run()
    simulation_app.close()


if __name__ == "__main__":
    main()
