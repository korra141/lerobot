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
Integration test / manual script for XArm5ROS2.

Prerequisites:
    source /opt/ros/jazzy/setup.bash
    source ~/xarm_ros2/install/setup.bash
    ros2 launch xarm_moveit_config ...  # or equivalent driver launch

Run as a script:
    python tests/robots/test_xarm.py

Run with pytest:
    pytest tests/robots/test_xarm.py -v -s
"""

import time

import numpy as np
import pytest

import rclpy

# try:
#     import rclpy

#     _rclpy_available = True
# except ImportError:
#     _rclpy_available = False

# if not _rclpy_available:
#     pytest.skip("rclpy not available — source your ROS2 workspace first", allow_module_level=True)

from lerobot.robots.xarm5.configuration_xarm5 import XArm5ROS2Config
from lerobot.robots.xarm5.robot_xarm5 import XArm5ROS2

# ---------------------------------------------------------------------------
# Default config — matches the live xarm_ros2 driver defaults
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = XArm5ROS2Config(
    joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
    has_gripper=False,
    skip_joint_index=None,
    camera_topics={
        "hand_image": "/camera/color/image_raw",
        "image": "/cam1/image_raw",
        "image2": "/cam2/image_raw",
    },
    state_names=["joint1", "joint2", "joint3", "joint4", "joint5","joint6"],
    action_names=["joint1", "joint2", "joint3", "joint4", "joint5","joint6"],
    max_relative_target=0.05,
    command_duration_sec=0.1,
)


@pytest.fixture(scope="module")
def robot():
    """Connect once for the whole test module, disconnect on teardown."""
    r = XArm5ROS2(DEFAULT_CONFIG)
    r.connect()
    yield r
    r.disconnect()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_is_connected(robot):
    assert robot.is_connected


def test_get_observation_keys(robot):
    obs = robot.get_observation()
    expected_state_keys = set(DEFAULT_CONFIG.state_names)
    expected_image_keys = set(DEFAULT_CONFIG.camera_topics.keys())
    assert expected_state_keys.issubset(obs.keys()), f"Missing state keys: {expected_state_keys - obs.keys()}"
    assert expected_image_keys.issubset(obs.keys()), f"Missing image keys: {expected_image_keys - obs.keys()}"


def test_get_observation_state_types(robot):
    obs = robot.get_observation()
    for name in DEFAULT_CONFIG.state_names:
        assert isinstance(obs[name], float), f"{name} should be float, got {type(obs[name])}"


def test_get_observation_images(robot):
    obs = robot.get_observation()
    h, w = DEFAULT_CONFIG.camera_height, DEFAULT_CONFIG.camera_width
    for cam_name in DEFAULT_CONFIG.camera_topics:
        img = obs[cam_name]
        assert isinstance(img, np.ndarray), f"{cam_name} should be ndarray"
        assert img.shape == (h, w, 3), f"{cam_name} shape {img.shape} != ({h}, {w}, 3)"
        assert img.dtype == np.uint8, f"{cam_name} dtype {img.dtype} != uint8"


def test_send_action_hold_position(robot):
    """Send the current joint positions back as the action (no-op hold)."""
    obs = robot.get_observation()
    action = {name: obs[name] for name in DEFAULT_CONFIG.action_names}
    sent = robot.send_action(action)
    assert set(sent.keys()) == set(DEFAULT_CONFIG.action_names)


def test_send_action_returns_clipped_values(robot):
    """Sending a large delta should be clipped to max_relative_target."""
    obs = robot.get_observation()
    # Request +1.0 rad on every joint — well beyond max_relative_target=0.05
    action = {name: obs[name] + 1.0 for name in DEFAULT_CONFIG.action_names if name != "gripper"}
    action["gripper"] = obs["gripper"]

    sent = robot.send_action(action)

    limit = DEFAULT_CONFIG.max_relative_target
    for name in DEFAULT_CONFIG.action_names:
        if name == "gripper":
            continue
        delta = abs(sent[name] - obs[name])
        assert delta <= limit + 1e-6, f"{name} delta {delta:.4f} exceeds limit {limit}"


def test_observation_loop(robot):
    """Read observations at ~10 Hz for 0.5 s and confirm they stay valid."""
    for _ in range(5):
        obs = robot.get_observation()
        assert all(isinstance(obs[n], float) for n in DEFAULT_CONFIG.state_names)
        time.sleep(0.1)


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------


def _print_obs(obs: dict) -> None:
    print("\n--- Observation ---")
    for name in DEFAULT_CONFIG.state_names:
        print(f"  {name}: {obs[name]:.4f}")
    for cam_name in DEFAULT_CONFIG.camera_topics:
        img = obs[cam_name]
        print(f"  {cam_name}: shape={img.shape} dtype={img.dtype}")


if __name__ == "__main__":
    print("Connecting to xArm5...")
    robot = XArm5ROS2(DEFAULT_CONFIG)
    robot.connect()
    print("Connected.\n")

    try:
        # Print one observation
        obs = robot.get_observation()
        _print_obs(obs)

        # Send a hold-position action and report what was actually sent
        # action = {name: obs[name] for name in DEFAULT_CONFIG.action_names}
        action = {"joint1":-0.0001, "joint2":-0.0001, "joint3":-0.0000,"joint4":-0.0001,"joint5":0,"joint6":1.57 }
        # print("\n--- Sending hold-position action ---")
        sent = robot.send_action(action)
        for name, val in sent.items():
            print(f"  {name}: {val:.4f}")

        # Small observation loop
        print("\n--- Running 5-step observation loop (0.1 s steps) ---")
        for step in range(5):
            obs = robot.get_observation()
            joint_vals = [f"{obs[n]:.3f}" for n in DEFAULT_CONFIG.action_names ]
            print(f"  step {step}: joints={joint_vals}")
            time.sleep(0.1)

    finally:
        robot.disconnect()
        print("\nDisconnected.")
