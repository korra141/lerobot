"""
Cross-embodiment kinematic retargeting demo.

Franka (7 DOF) <-> xArm5 (5 DOF) via shared end-effector pose.

    Franka joints  →  FK  →  4x4 pose  →  xArm5 IK  →  xArm5 joints
    xArm5 joints   →  FK  →  4x4 pose  →  Franka IK  →  Franka joints

Usage:
    python src/lerobot/model/retargeting_demo.py \
        --franka-urdf src/lerobot/robots/franka/franka_panda.urdf \
        --xarm-urdf src/lerobot/robots/xarm5/xarm5.urdf
"""

import argparse

import numpy as np

from lerobot.model.kinematics import RobotKinematics

# Franka Panda: 7 revolute joints, verified from franka_panda.urdf
FRANKA_JOINT_NAMES = [
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
]
FRANKA_EEF_FRAME = "panda_hand_tcp"  # Tool Center Point frame

# xArm5: 5 revolute joints — update joint/frame names to match your URDF
XARM5_JOINT_NAMES = [
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
]
XARM5_EEF_FRAME = "link_eef"  # update if your URDF uses a different name

# Neutral/home poses in degrees
FRANKA_HOME_DEG = np.array([0.0, -30.0, 0.0, -90.0, 0.0, 60.0, 45.0])
XARM5_HOME_DEG = np.array([0.0, 0.0, 0.0, 0.0, 0.0])


def franka_to_xarm(franka: RobotKinematics, xarm: RobotKinematics, franka_joints_deg: np.ndarray) -> np.ndarray:
    """Convert Franka joint angles to xArm5 joint angles via shared EEF pose."""
    ee_pose = franka.forward_kinematics(franka_joints_deg)
    print(f"  Franka EEF position (xyz): {ee_pose[:3, 3].round(4)}")
    xarm_joints = xarm.inverse_kinematics(
        current_joint_pos=XARM5_HOME_DEG,
        desired_ee_pose=ee_pose,
        position_weight=1.0,
        orientation_weight=0.01,  # low — xArm5 has fewer DOF, prioritise position
    )
    return xarm_joints


def xarm_to_franka(xarm: RobotKinematics, franka: RobotKinematics, xarm_joints_deg: np.ndarray) -> np.ndarray:
    """Convert xArm5 joint angles to Franka joint angles via shared EEF pose."""
    ee_pose = xarm.forward_kinematics(xarm_joints_deg)
    print(f"  xArm5 EEF position (xyz): {ee_pose[:3, 3].round(4)}")
    franka_joints = franka.inverse_kinematics(
        current_joint_pos=FRANKA_HOME_DEG,
        desired_ee_pose=ee_pose,
        position_weight=1.0,
        orientation_weight=0.01,
    )
    return franka_joints


def main(franka_urdf: str, xarm_urdf: str) -> None:
    print("Loading Franka kinematics...")
    franka = RobotKinematics(
        urdf_path=franka_urdf,
        target_frame_name=FRANKA_EEF_FRAME,
        joint_names=FRANKA_JOINT_NAMES,
    )

    print("Loading xArm5 kinematics...")
    xarm = RobotKinematics(
        urdf_path=xarm_urdf,
        target_frame_name=XARM5_EEF_FRAME,
        joint_names=XARM5_JOINT_NAMES,
    )

    # --- Franka → xArm5 ---
    print("\n== Franka → xArm5 ==")
    franka_input = FRANKA_HOME_DEG.copy()
    franka_input[0] = 30.0  # rotate base joint 30 degrees
    print(f"  Franka input joints (deg): {franka_input}")

    xarm_output = franka_to_xarm(franka, xarm, franka_input)
    print(f"  xArm5 output joints (deg): {xarm_output.round(4)}")

    # --- xArm5 → Franka ---
    print("\n== xArm5 → Franka ==")
    xarm_input = XARM5_HOME_DEG.copy()
    xarm_input[1] = 20.0  # tilt shoulder 20 degrees
    print(f"  xArm5 input joints (deg): {xarm_input}")

    franka_output = xarm_to_franka(xarm, franka, xarm_input)
    print(f"  Franka output joints (deg): {franka_output.round(4)}")

    # --- Round-trip check: Franka → xArm5 → Franka ---
    print("\n== Round-trip: Franka → xArm5 → Franka ==")
    rt_xarm = franka_to_xarm(franka, xarm, FRANKA_HOME_DEG)
    rt_franka = xarm_to_franka(xarm, franka, rt_xarm)
    pos_error = np.linalg.norm(
        franka.forward_kinematics(FRANKA_HOME_DEG)[:3, 3]
        - franka.forward_kinematics(rt_franka)[:3, 3]
    )
    print(f"  EEF position round-trip error (m): {pos_error:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--franka-urdf",
        default="src/lerobot/robots/franka/franka_panda.urdf",
        help="Path to Franka Panda URDF",
    )
    parser.add_argument(
        "--xarm-urdf",
        default="src/lerobot/robots/xarm5/xarm5.urdf",
        help="Path to xArm5 URDF",
    )
    args = parser.parse_args()
    main(franka_urdf=args.franka_urdf, xarm_urdf=args.xarm_urdf)
