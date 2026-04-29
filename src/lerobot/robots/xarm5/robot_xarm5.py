# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
xArm5 robot implementation backed by a ROS2 interface.

Prerequisites:
    source /opt/ros/jazzy/setup.bash
    source ~/xarm_ros2/install/setup.bash
    pip install -e ".[smolvla]"

Usage:
    config = XArm5ROS2Config(has_gripper=True, skip_joint_index=2)
    with XArm5ROS2(config) as robot:
        obs = robot.get_observation()
        # obs keys match config.state_names + camera names, e.g.:
        #   {"joint1": 0.1, ..., "joint6": 0.0, "gripper": 0.02, "gripper_mimic": 0.02,
        #    "hand_image": array, "image2": array, "image": array}
        action = {name: 0.0 for name in config.action_names}
        robot.send_action(action)
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

from lerobot.types import RobotAction, RobotObservation

from ..robot import Robot
from .configuration_xarm5 import XArm5ROS2Config

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import GripperCommand
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

try:
    import rerun as rr

    _rerun_available = True
except ImportError:
    _rerun_available = False


class XArm5ROS2(Robot):
    """
    xArm5 robot controlled via ROS2 JointTrajectory commands.

    Observations (flat {name: scalar} dict, assembled into dataset features by hw_to_dataset_features):
        observation.images.hand_image  — RGB (H, W, 3); preprocessor resizes/transposes to [3, 224, 224]
        observation.images.image2      — same
        observation.images.image       — same
        observation.state              — shape [8]: 5 arm joints + 1 skip placeholder + gripper × 2

    Actions (flat {name: scalar} dict produced by make_robot_action):
        action  — shape [7]: 6 joint slots (skip index logged then dropped) + 1 gripper
    """

    config_class = XArm5ROS2Config
    name = "xarm5_ros2"

    def __init__(self, config: XArm5ROS2Config):
        super().__init__(config)
        self.config = config

        self._lock = threading.Lock()
        self._latest_images: dict[str, np.ndarray | None] = {name: None for name in config.camera_topics}
        self._latest_joints: np.ndarray | None = None  # [num_joints], radians
        self._latest_gripper: float = 0.0               # last known gripper position (radians); 0.0 = open until first message arrives

        self._node: Node | None = None
        self._spin_thread: threading.Thread | None = None
        self._cmd_pub = None
        self._gripper_client = None
        self._connected = False

    # ---------------------------------------------------------------------- #
    # Abstract property implementations
    # ---------------------------------------------------------------------- #

    @property
    def observation_features(self) -> dict:
        # One float entry per state dimension (hw_to_dataset_features merges these into
        # observation.state), plus one tuple entry per camera (treated as image/video).
        features: dict = {name: float for name in self.config.state_names}
        features.update(
            {cam_name: (self.config.camera_height, self.config.camera_width, 3)
             for cam_name in self.config.camera_topics}
        )
        return features

    @property
    def action_features(self) -> dict:
        # One float entry per action dimension — hw_to_dataset_features merges these into
        # a single "action" feature with shape (len(action_names),) and the correct names list.
        return {name: float for name in self.config.action_names}

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True  # xArm handles its own homing via xarm_ros2

    # ---------------------------------------------------------------------- #
    # Connect / disconnect
    # ---------------------------------------------------------------------- #

    def connect(self, calibrate: bool = True) -> None:
        if self._connected:
            return

        if not rclpy.ok():
            rclpy.init()

        self._node = rclpy.create_node("lerobot_xarm5_ros2")

        self._node.create_subscription(
            Image, self.config.camera_topics["hand_image"], self._hand_image_cb, 10
        )
        self._node.create_subscription(
            Image, self.config.camera_topics["image"], self._image_cb, 10
        )
        self._node.create_subscription(
            Image, self.config.camera_topics["image2"], self._image2_cb, 10
        )
        self._node.create_subscription(
            JointState,
            self.config.joint_state_topic,
            self._joint_cb,
            10,
        )
        self._cmd_pub = self._node.create_publisher(
            JointTrajectory,
            self.config.command_topic,
            10,
        )

        # Spin the node in a background thread so get_observation/send_action stay non-blocking
        self._spin_thread = threading.Thread(target=rclpy.spin, args=(self._node,), daemon=True)
        self._spin_thread.start()

        if self.config.has_gripper:
            self._gripper_client = ActionClient(self._node, GripperCommand, self.config.gripper_action_topic)
            if not self._gripper_client.wait_for_server(timeout_sec=5.0):
                self.disconnect()
                raise TimeoutError(
                    f"Gripper action server not available on '{self.config.gripper_action_topic}' within 5 s. "
                    "Is the gripper driver running?"
                )

        # Wait until joints and all camera frames have arrived at least once
        deadline = time.time() + 10.0
        while time.time() < deadline:
            with self._lock:
                joints_ready = self._latest_joints is not None
                missing_cams = [n for n, img in self._latest_images.items() if img is None]
            if joints_ready and not missing_cams:
                break
            time.sleep(0.05)
        else:
            self.disconnect()
            missing = []
            if not joints_ready:
                missing.append(self.config.joint_state_topic)
            missing.extend(self.config.camera_topics[n] for n in missing_cams)
            raise TimeoutError(
                f"No data received within 10 s on: {', '.join(missing)}. "
                "Is xarm_ros2 running and are all cameras publishing?"
            )

        self._connected = True

    def disconnect(self) -> None:
        if self._gripper_client is not None:
            self._gripper_client.destroy()
            self._gripper_client = None
        if self._node is not None:
            self._node.destroy_node()
            self._node = None
        self._spin_thread = None
        self._cmd_pub = None
        self._connected = False

    # ---------------------------------------------------------------------- #
    # No-op overrides (xArm manages its own configuration)
    # ---------------------------------------------------------------------- #

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    # ---------------------------------------------------------------------- #
    # Observation / action
    # ---------------------------------------------------------------------- #

    def get_observation(self) -> RobotObservation:
        if not self._connected:
            raise RuntimeError("Robot is not connected. Call connect() first.")

        with self._lock:
            images = {name: img for name, img in self._latest_images.items()}
            joints = self._latest_joints
            gripper = self._latest_gripper

        if joints is None:
            raise RuntimeError("Sensor data not yet available. Is xarm_ros2 publishing?")
        missing = [name for name, img in images.items() if img is None]
        if missing:
            raise RuntimeError(f"No frames received yet for cameras: {missing}")

        # Build the full state vector in the same order as config.state_names
        state_vals = joints.copy()
        if self.config.skip_joint_index is not None:
            state_vals = np.insert(state_vals, self.config.skip_joint_index, 0.0)
        if self.config.has_gripper:
            state_vals = np.append(state_vals, [gripper, gripper])

        # Return flat dict: one scalar per state dimension + one array per camera.
        # This matches the {name: float} / {name: tuple} convention expected by
        # hw_to_dataset_features and build_dataset_frame.
        obs: dict = {name: float(val) for name, val in zip(self.config.state_names, state_vals)}
        obs.update(images)
        logger.debug("state  | %s", "  ".join(f"{k}={obs[k]:.4f}" for k in self.config.state_names))
        return obs

    def send_action(self, action: RobotAction) -> RobotAction:
        if not self._connected:
            raise RuntimeError("Robot is not connected. Call connect() first.")

        # Reconstruct joint position array from the flat {name: float} action dict.
        # action_names = [joint_names... (+ skip slot), gripper?]
        num_joint_slots = len(self.config.joint_names) + (
            1 if self.config.skip_joint_index is not None else 0
        )
        joint_names_in_action = self.config.action_names[:num_joint_slots]
        joint_positions = np.array(
            [float(action[n]) for n in joint_names_in_action], dtype=np.float64
        )

        # Log the skipped slot to Rerun before dropping it.
        if self.config.skip_joint_index is not None:
            skipped_val = joint_positions[self.config.skip_joint_index]
            if _rerun_available:
                skip_name = joint_names_in_action[self.config.skip_joint_index]
                rr.log(f"action/{skip_name}_ignored", rr.Scalars(float(skipped_val)))
            joint_positions = np.delete(joint_positions, self.config.skip_joint_index)

        # Safety clamp: limit maximum delta per step
        if self.config.max_relative_target is not None:
            with self._lock:
                current = self._latest_joints
            if current is not None:
                delta = joint_positions - current[: len(joint_positions)]
                delta = np.clip(delta, -self.config.max_relative_target, self.config.max_relative_target)
                joint_positions = current[: len(joint_positions)] + delta

        msg = JointTrajectory()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.joint_names = self.config.joint_names

        point = JointTrajectoryPoint()
        point.positions = joint_positions.tolist()
        sec = int(self.config.command_duration_sec)
        nanosec = int((self.config.command_duration_sec - sec) * 1e9)
        point.time_from_start = Duration(sec=sec, nanosec=nanosec)
        msg.points = [point]

        logger.debug(
            "model  | %s",
            "  ".join(f"{n}={float(action[n]):.4f}" for n in self.config.action_names if n in action),
        )
        self._cmd_pub.publish(msg)

        # Build the sent-action dict (flat, matching action_names).
        sent_joint_names = [
            n for i, n in enumerate(joint_names_in_action)
            if i != self.config.skip_joint_index
        ]
        sent: RobotAction = {n: float(v) for n, v in zip(sent_joint_names, joint_positions)}

        if self.config.has_gripper:
            gripper_name = self.config.action_names[-1]
            gripper_val = float(action[gripper_name])
            goal = GripperCommand.Goal()
            goal.command.position = gripper_val
            goal.command.max_effort = self.config.gripper_max_effort
            self._gripper_client.send_goal_async(goal)
            sent[gripper_name] = gripper_val

        logger.debug("robot  | %s", "  ".join(f"{k}={v:.4f}" for k, v in sent.items()))
        return sent

    # ---------------------------------------------------------------------- #
    # ROS2 callbacks (run in spin thread)
    # ---------------------------------------------------------------------- #

    def _decode_image(self, msg: Any) -> np.ndarray:
        h, w = msg.height, msg.width
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, -1)
        if msg.encoding == "bgr8":
            return img[:, :, ::-1].copy()
        return img[:, :, :3].copy()

    def _hand_image_cb(self, msg: Any) -> None:
        img = self._decode_image(msg)
        print("inside hand image")
        with self._lock:
            self._latest_images["hand_image"] = img

    def _image_cb(self, msg: Any) -> None:
        img = self._decode_image(msg)
        print("inside image image")
        with self._lock:
            self._latest_images["image"] = img

    def _image2_cb(self, msg: Any) -> None:
        img = self._decode_image(msg)
        print("inside iamge2 image")
        with self._lock:
            self._latest_images["image2"] = img

    def _joint_cb(self, msg: Any) -> None:
        name_to_pos = dict(zip(msg.name, msg.position))
        joints = np.array(
            [name_to_pos.get(n, 0.0) for n in self.config.joint_names],
            dtype=np.float32,
        )
        gripper = name_to_pos.get(self.config.gripper_joint_name) if self.config.has_gripper else None
        with self._lock:
            self._latest_joints = joints
            if gripper is not None:
                self._latest_gripper = float(gripper)
