# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#

from typing import Optional

import numpy as np
import omni
import omni.kit.commands
from isaacsim.core.utils.rotations import quat_to_rot_matrix
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.policy.examples.controllers import PolicyController
from isaacsim.storage.native import get_assets_root_path
from isaacsim.sensors.physics import IMUSensor
import torch


def normalize_np(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Normalizes a given input numpy array to unit length."""
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    norm = np.clip(norm, eps, None)
    return x / norm


class Go2FlatTerrainPolicy(PolicyController):
    """The GO2 quadruped"""

    def __init__(
        self,
        prim_path: str,
        root_path: Optional[str] = None,
        name: str = "go2",
        usd_path: Optional[str] = None,
        position: Optional[np.ndarray] = None,
        orientation: Optional[np.ndarray] = None,
        folder_path: Optional[str] = None,
    ) -> None:
        """
        Initialize robot and load RL policy.

        Args:
            prim_path (str) -- prim path of the robot on the stage
            root_path (Optional[str]): The path to the articulation root of the robot
            name (str) -- name of the quadruped
            usd_path (str) -- robot usd filepath in the directory
            position (np.ndarray) -- position of the robot
            orientation (np.ndarray) -- orientation of the robot

        """

        assets_root_path = get_assets_root_path()
        if usd_path is None:
            usd_path = assets_root_path + "/Isaac/Robots/Unitree/Go2/go2.usd"

        super().__init__(name, prim_path, root_path, usd_path, position, orientation)

        self.load_policy(
            f"{folder_path}/exported/policy.pt",
            f"{folder_path}/params/env.yaml",
        )
        self._action_scale = 0.2
        self._previous_action = np.zeros(12)
        self._policy_counter = 0
        self.imu_sensor = IMUSensor(
            prim_path="/World/go2/base/Imu",
            name="imu",
            frequency=60,
            translation=np.array([0, 0, 0]),
            orientation=np.array([1, 0, 0, 0]),
            linear_acceleration_filter_size=10,
            angular_velocity_filter_size=10,
            orientation_filter_size=10,
        )
        self._obs = None
        self._rnn_state = None

    def _compute_observation(self, command):
        """
        Compute the observation vector for the policy

        Argument:
        command (np.ndarray) -- the robot command (v_x, v_y, w_z)

        Returns:
        np.ndarray -- The observation vector.

        """
        imu_value = self.imu_sensor.get_current_frame()

        lin_vel_I = self.robot.get_linear_velocity()
        ang_vel_I = self.robot.get_angular_velocity()
        pos_IB, q_IB = self.robot.get_world_pose()

        R_IB = quat_to_rot_matrix(q_IB)
        R_BI = R_IB.transpose()
        lin_vel_b = np.matmul(R_BI, lin_vel_I)
        ang_vel_b = np.matmul(R_BI, ang_vel_I)
        gravity_b = np.matmul(R_BI, np.array([0.0, 0.0, -1.0]))

        obs = np.zeros(48)
        # Base lin vel
        obs[:3] = lin_vel_b
        # Base ang vel
        obs[3:6] = imu_value.get('ang_vel')
        # Gravity
        obs[6:9] = imu_value.get('lin_acc', [0, 0, 9.8])
        # Command
        obs[9:12] = command
        # Joint states
        current_joint_pos = self.robot.get_joint_positions()
        current_joint_vel = self.robot.get_joint_velocities()
        obs[12:24] = current_joint_pos - self.default_pos
        obs[24:36] = current_joint_vel
        # Previous Action
        obs[36:48] = self._previous_action

        return obs

    def forward(self, dt, command, action=None):
        """
        Compute the desired torques and apply them to the articulation

        Argument:
        dt (float) -- Timestep update in the world.
        command (np.ndarray) -- the robot command (v_x, v_y, w_z)

        """
        if self._policy_counter % self._decimation == 0:
            obs = self._compute_observation(command)
            self._obs = obs
            if action is not None:
                self.action = action
            else:
                self.action = self._compute_action_rnn(obs)
            self._previous_action = self.action.copy()

        action = ArticulationAction(joint_positions=self.default_pos + (self.action * self._action_scale))
        self.robot.apply_action(action)

        self._policy_counter += 1

    @property
    def obs(self):
        return self._obs

    def _init_gru_state(self, batch_size: int = 1):
        """
        Initialize zero GRU hidden state h on the same device as the policy.
        Tries to infer sizes from the policy; falls back to (num_layers=1, hidden_size=256).
        """
        device = next(self.policy.parameters()).device if hasattr(self.policy, "parameters") else torch.device("cpu")
        hidden_size = getattr(self.policy, "rnn_hidden_dim", 128)
        num_layers = getattr(self.policy, "rnn_num_layers", 1)
        h = torch.zeros(num_layers, batch_size, hidden_size, device=device)
        return h

    def _compute_action_rnn(self, obs: np.ndarray):
        """
        GRU 版本：輸入 obs, 直接儲存 hidden_state 到 self._rnn_state, 僅回傳 action。
        優化為使用GPU並保持tensor在GPU上。
        """
        with torch.no_grad():
            # 確保使用GPU（如果可用）
            device = next(self.policy.parameters()).device if hasattr(self.policy, "parameters") else torch.device("cuda" if torch.cuda.is_available() else "cpu")

            # 直接在GPU上創建tensor，避免CPU->GPU傳輸
            obs_t = torch.from_numpy(obs).float().unsqueeze(0).to(device, non_blocking=True)

            # 初始化/轉換 hidden state，保持在GPU上
            if self._rnn_state is None:
                h_t = self._init_gru_state(batch_size=1)
            else:
                # 如果_rnn_state是numpy array，轉換為GPU tensor
                if isinstance(self._rnn_state, np.ndarray):
                    h_t = torch.from_numpy(self._rnn_state).float().to(device, non_blocking=True)
                else:
                    # 如果已經是tensor，確保在正確設備上
                    h_t = self._rnn_state.to(device, non_blocking=True)

            # 嘗試常見介面
            try:
                # 介面1：policy(obs, h) -> (action, next_h)
                action_t, next_h_t = self.policy(obs_t, h_t)
            except TypeError:
                # 介面2（RL-Games 風格）：policy.act(dict) -> dict
                out = self.policy.act({"obs": obs_t, "rnn_states": h_t})
                action_t = out["actions"]
                next_h_t = out.get("rnn_states", h_t)
            except Exception:
                # 介面3：沒有 RNN 參數，僅回傳 action
                action_t = self.policy(obs_t)
                next_h_t = h_t  # 沒更新就沿用

            # 直接儲存 hidden_state 到實例變數
            self._rnn_state = next_h_t  # 保持為GPU tensor

            # 只在需要返回時才移到CPU
            action = action_t.squeeze(0).cpu().numpy()

        return action
