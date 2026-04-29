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

from dataclasses import dataclass, field

from ..config import RobotConfig


@RobotConfig.register_subclass("xarm5_ros2")
@dataclass
class XArm5ROS2Config(RobotConfig):
    # Joint names as published on /joint_states by xarm_ros2
    joint_names: list[str] = field(
        default_factory=lambda: ["joint1", "joint2", "joint3", "joint4", "joint5"]
    )

    # Set to True if the xArm has a gripper attached
    has_gripper: bool = True

    # Name of the gripper joint as published in /joint_states (all mimic joints share the same
    # value — we just read this one and duplicate it in the state vector).
    gripper_joint_name: str = "drive-joint"

    # ROS2 action server for gripper commands (control_msgs/action/GripperCommand)
    gripper_action_topic: str = "/gripper_action"

    # Maximum effort sent with every gripper goal (Newtons)
    gripper_max_effort: float = 10.0

    # Cameras: mapping from observation key name to ROS2 topic.
    # Each entry becomes observation.images.<name> in the observation dict.
    # Named camera_topics (not cameras) to avoid RobotConfig.__post_init__ validation
    # which expects CameraConfig objects with .width/.height/.fps attributes.
    camera_topics: dict[str, str] = field(
        default_factory=lambda: {
            "hand_image": "/camera/hand/color/image_raw",
            "image2": "/camera2/color/image_raw",
            "image": "/camera/color/image_raw",
        }
    )

    # Raw image dimensions published by the cameras (before any model-side resize)
    camera_width: int = 640
    camera_height: int = 480

    # ROS2 topic names
    joint_state_topic: str = "/joint_states"
    command_topic: str = "/xarm/joint_commands"

    # Safety: maximum allowed joint delta per step (radians). None = no limit.
    max_relative_target: float | None = 0.1

    # Time to reach each commanded position (seconds), sent in JointTrajectoryPoint
    command_duration_sec: float = 0.1

    # If set, a zero is inserted at this index in the observation state (to match a model that
    # expects one extra joint), and the same index is dropped from the action before sending to ROS2.
    # None disables this behaviour entirely.
    skip_joint_index: int | None = None

    # Ordered names for every action dimension (must match training dataset action names exactly).
    # Length = len(joint_names) + (1 if skip_joint_index is not None else 0) + (1 if has_gripper else 0).
    # The entry at position skip_joint_index is logged to Rerun but never sent to hardware.
    # The last entry is the gripper when has_gripper=True.
    action_names: list[str] = field(
        default_factory=lambda: [
            "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"
        ]
    )

    # Ordered names for every state dimension (must match training dataset state names exactly).
    # Length = len(joint_names) + (1 if skip_joint_index is not None else 0) + (2 if has_gripper else 0).
    # The last two entries are gripper + gripper_mimic when has_gripper=True.
    state_names: list[str] = field(
        default_factory=lambda: [
            "joint1", "joint2", "joint3", "joint4", "joint5", "joint6",
            "gripper", "gripper_mimic",
        ]
    )
