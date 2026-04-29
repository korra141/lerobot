#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
xArm5 LeRobot ROS2 Inference Node.

Prerequisites:
    source /opt/ros/humble/setup.bash
    source ~/xarm_ros2/install/setup.bash

Run:
    python -m lerobot.scripts.lerobot_infer
"""

import time
from copy import copy

import numpy as np
import rclpy
import torch
from builtin_interfaces.msg import Duration
from control_msgs.action import GripperCommand
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
from lerobot.robots.xarm5.configuration_xarm5 import XArm5ROS2Config


class XArm5InferenceNode(Node):
    def __init__(self) -> None:
        super().__init__("xarm5_lerobot_inference_node")

        # --------------------
        # Parameters
        # --------------------
        self.declare_parameter("repo_id", "mvnagakishan/smolvla_Bxarm")
        self.declare_parameter("task", "Pick up the cube.")
        self.declare_parameter("fps", 10.0)
        self.declare_parameter("max_age_s", 0.5)

        self.repo_id   = self.get_parameter("repo_id").value
        self.task      = self.get_parameter("task").value
        self.fps       = float(self.get_parameter("fps").value)
        self.max_age_s = float(self.get_parameter("max_age_s").value)

        if self.fps <= 0:
            self.get_logger().warn(f"Invalid fps={self.fps}; forcing 10.0")
            self.fps = 10.0

        # --------------------
        # Robot config (single source of truth for topics / joint names)
        # --------------------
        self.cfg = XArm5ROS2Config()

        # --------------------
        # Policy
        # --------------------
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.get_logger().info(f"Using device: {self.device}")
        self.get_logger().info(f"Loading policy from: {self.repo_id}")

        self.policy = SmolVLAPolicy.from_pretrained(self.repo_id).to(self.device)
        self.policy.eval()
        self.policy.reset()

        self.policy.config.device = str(self.device)
        self.preprocessor, self.postprocessor = make_smolvla_pre_post_processors(
            config=self.policy.config,
        )

        # --------------------
        # Runtime state
        # --------------------
        self._hand_img: np.ndarray | None = None
        self._img: np.ndarray | None = None
        self._img2: np.ndarray | None = None
        self._joints: np.ndarray | None = None   # (n_joints,) float32, ordered by cfg.joint_names
        self._gripper: float = 0.0

        self._rx_hand  = None
        self._rx_img   = None
        self._rx_img2  = None
        self._rx_joints = None

        # --------------------
        # Subscriptions
        # --------------------
        qos = qos_profile_sensor_data
        cam = self.cfg.camera_topics
        self.create_subscription(Image, cam["hand_image"], self._on_hand_image,  qos)
        self.create_subscription(Image, cam["image"],      self._on_image,       qos)
        self.create_subscription(Image, cam["image2"],     self._on_image2,      qos)
        self.create_subscription(JointState, self.cfg.joint_state_topic, self._on_joints, qos)

        # --------------------
        # Publishers / action clients
        # --------------------
        self._cmd_pub = self.create_publisher(JointTrajectory, self.cfg.command_topic, 10)

        self._gripper_client = None
        if self.cfg.has_gripper:
            self._gripper_client = ActionClient(self, GripperCommand, self.cfg.gripper_action_topic)

        # --------------------
        # Inference timer
        # --------------------
        self._inference_count = 0
        self._chunk_count = 0
        self.create_timer(1.0 / self.fps, self._inference_loop)

        self.get_logger().info("XArm5InferenceNode ready")
        self.get_logger().info(f"  cameras:    {list(cam.values())}")
        self.get_logger().info(f"  joints:     {self.cfg.joint_state_topic}")
        self.get_logger().info(f"  command:    {self.cfg.command_topic}")
        self.get_logger().info(f"  fps:        {self.fps}")
        self.get_logger().info(f"  task:       {self.task}")

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _decode_image(self, msg: Image) -> np.ndarray:
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        if msg.encoding == "bgr8":
            return img[:, :, ::-1].copy()
        return img[:, :, :3].copy()

    def _on_hand_image(self, msg: Image) -> None:
        self._hand_img = self._decode_image(msg)
        self._rx_hand = self.get_clock().now()

    def _on_image(self, msg: Image) -> None:
        self._img = self._decode_image(msg)
        self._rx_img = self.get_clock().now()

    def _on_image2(self, msg: Image) -> None:
        self._img2 = self._decode_image(msg)
        self._rx_img2 = self.get_clock().now()

    def _on_joints(self, msg: JointState) -> None:
        name_to_pos = dict(zip(msg.name, msg.position))
        self._joints = np.array(
            [name_to_pos.get(n, 0.0) for n in self.cfg.joint_names], dtype=np.float32
        )
        if self.cfg.has_gripper:
            self._gripper = float(name_to_pos.get(self.cfg.gripper_joint_name, 0.0))
        self._rx_joints = self.get_clock().now()

    # ------------------------------------------------------------------
    # Data checks
    # ------------------------------------------------------------------

    def _data_ready(self) -> bool:
        return all(x is not None for x in (
            self._hand_img, self._img, self._img2, self._joints,
            self._rx_hand, self._rx_img, self._rx_img2, self._rx_joints,
        ))

    def _data_fresh(self) -> bool:
        now = self.get_clock().now()
        def age(t): return (now - t).nanoseconds * 1e-9
        return (
            age(self._rx_hand)   <= self.max_age_s
            and age(self._rx_img)    <= self.max_age_s
            and age(self._rx_img2)   <= self.max_age_s
            and age(self._rx_joints) <= self.max_age_s
        )

    # ------------------------------------------------------------------
    # Observation builder
    # ------------------------------------------------------------------

    def _build_observation(self) -> dict:
        state = self._joints.copy()
        if self.cfg.skip_joint_index is not None:
            state = np.insert(state, self.cfg.skip_joint_index, 0.0)
        if self.cfg.has_gripper:
            state = np.append(state, [self._gripper, self._gripper])

        return {
            "observation.state": state,
            "observation.images.hand_image": self._hand_img,
            "observation.images.image":      self._img,
            "observation.images.image2":     self._img2,
            "task": self.task,
        }

    # ------------------------------------------------------------------
    # Action publisher
    # ------------------------------------------------------------------

    def _publish_action(self, action: np.ndarray) -> None:
        # action shape: (len(cfg.action_names),) — joints [+ skip slot] + gripper
        num_joint_slots = len(self.cfg.joint_names) + (
            1 if self.cfg.skip_joint_index is not None else 0
        )
        joint_positions = action[:num_joint_slots].copy()

        if self.cfg.skip_joint_index is not None:
            joint_positions = np.delete(joint_positions, self.cfg.skip_joint_index)

        # Safety clamp
        if self.cfg.max_relative_target is not None and self._joints is not None:
            delta = np.clip(
                joint_positions - self._joints[: len(joint_positions)],
                -self.cfg.max_relative_target,
                self.cfg.max_relative_target,
            )
            joint_positions = self._joints[: len(joint_positions)] + delta

        msg = JointTrajectory()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = self.cfg.joint_names
        point = JointTrajectoryPoint()
        point.positions = joint_positions.tolist()
        sec = int(self.cfg.command_duration_sec)
        nanosec = int((self.cfg.command_duration_sec - sec) * 1e9)
        point.time_from_start = Duration(sec=sec, nanosec=nanosec)
        msg.points = [point]
        self._cmd_pub.publish(msg)

        if self.cfg.has_gripper and self._gripper_client is not None:
            gripper_val = float(action[-1])
            goal = GripperCommand.Goal()
            goal.command.position = gripper_val
            goal.command.max_effort = self.cfg.gripper_max_effort
            self._gripper_client.send_goal_async(goal)

    # ------------------------------------------------------------------
    # Inference loop
    # ------------------------------------------------------------------

    def _inference_loop(self) -> None:
        if not self._data_ready() or not self._data_fresh():
            return

        t0 = time.perf_counter()

        obs = self._build_observation()

        with torch.inference_mode():
            obs = copy(obs)
            for key in obs:
                if isinstance(obs[key], np.ndarray):
                    obs[key] = torch.from_numpy(obs[key])
                if "image" in key:
                    obs[key] = obs[key].float() / 255.0
                    obs[key] = obs[key].permute(2, 0, 1).contiguous()

            obs = self.preprocessor(obs)
            action = self.policy.select_action(obs)
            action = self.postprocessor(action)

        action_np = action.squeeze(0).cpu().numpy()
        self._publish_action(action_np)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._inference_count += 1

        n = self.policy.config.n_action_steps
        if self._inference_count % n == 1 or n == 1:
            self._chunk_count += 1
            self._chunk_fwd_ms = elapsed_ms
            self._chunk_start = time.perf_counter()
        elif self._inference_count % n == 0:
            wall_ms = (time.perf_counter() - self._chunk_start) * 1000
            self.get_logger().info(
                f"chunk #{self._chunk_count} | forward={self._chunk_fwd_ms:.1f}ms | "
                f"{n} actions in {wall_ms:.1f}ms"
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = XArm5InferenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
