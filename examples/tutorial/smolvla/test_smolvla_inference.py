"""
Quick inference test for SmolVLA using a LeRobotDataset episode.

No gated HuggingFace access required — unlike pi0/pi05.

Usage:
    python examples/tutorial/smolvla/test_smolvla_inference.py
    python examples/tutorial/smolvla/test_smolvla_inference.py \
        --model lerobot/smolvla_base \
        --dataset lerobot/libero \
        --episode 0 \
        --num-joints 5 \
        --has-gripper
"""

import argparse

import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def extract_robot_actions(
    pred_action: torch.Tensor,
    num_joints: int,
    has_gripper: bool,
) -> dict[str, torch.Tensor]:
    """Slice the padded model output into named robot commands.

    Args:
        pred_action:  [chunk_size, action_dim] — postprocessed model output
        num_joints:   number of revolute joints (e.g. 5 for xArm5)
        has_gripper:  whether to include a gripper channel

    Returns:
        joint_positions: [chunk_size, num_joints]
        gripper:         [chunk_size, 1]  (only when has_gripper=True)
    """
    action_dim = num_joints + (1 if has_gripper else 0)
    robot_action = pred_action[..., :action_dim]
    result = {"joint_positions": robot_action[..., :num_joints]}
    if has_gripper:
        result["gripper"] = robot_action[..., num_joints : num_joints + 1]
    return result


def main(
    model_id: str,
    dataset_repo_id: str,
    episode_index: int,
    num_joints: int,
    has_gripper: bool,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print(f"Loading policy from: {model_id}")
    policy = SmolVLAPolicy.from_pretrained(model_id).to(device).eval()

    action_dim = num_joints + (1 if has_gripper else 0)
    print(f"Robot config: {num_joints} joints + gripper={has_gripper}  =>  {action_dim} DOF")

    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        model_id,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )

    print(f"Loading dataset: {dataset_repo_id}")
    dataset = LeRobotDataset(dataset_repo_id)

    from_idx = dataset.meta.episodes["dataset_from_index"][episode_index]
    to_idx = dataset.meta.episodes["dataset_to_index"][episode_index]
    print(f"Episode {episode_index}: frames {from_idx}–{to_idx - 1} ({to_idx - from_idx} frames)")

    frame = dict(dataset[from_idx])
    print(f"Frame keys: {list(frame.keys())}")

    # Remap dataset image keys to the names the model config expects.
    # E.g. "observation.images.image" -> first key in policy.config.image_features
    model_img_keys = list(policy.config.image_features.keys())
    dataset_img_keys = [k for k in frame if k.startswith("observation.images.")]
    for dataset_key, model_key in zip(dataset_img_keys, model_img_keys):
        if dataset_key not in model_img_keys:
            print(f"  Remapping {dataset_key!r} -> {model_key!r}")
            frame[model_key] = frame.pop(dataset_key)

    batch = preprocess(frame)

    with torch.inference_mode():
        pred_action = policy.select_action(batch)
        pred_action = postprocess(pred_action)

    print(f"\nRaw model output shape: {pred_action.shape}")

    robot_cmds = extract_robot_actions(pred_action, num_joints=num_joints, has_gripper=has_gripper)

    print(f"\n--- Robot commands (first step of {pred_action.shape[0]}-step chunk) ---")
    print(f"  joint_positions : {robot_cmds['joint_positions'][0].tolist()}")
    if has_gripper:
        print(f"  gripper         : {robot_cmds['gripper'][0].item():.4f}  (0=open, 1=closed)")

    print(f"\nFull chunk shapes:")
    print(f"  joint_positions : {robot_cmds['joint_positions'].shape}")
    if has_gripper:
        print(f"  gripper         : {robot_cmds['gripper'].shape}")

    print("Inference complete.")
    return robot_cmds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SmolVLA inference test.")
    parser.add_argument("--model", default="lerobot/smolvla_base", help="HuggingFace model ID or local path")
    parser.add_argument("--dataset", default="lerobot/libero", help="HuggingFace dataset repo ID")
    parser.add_argument("--episode", type=int, default=0, help="Episode index")
    parser.add_argument("--num-joints", type=int, default=5, help="Number of robot joints (default: 5)")
    parser.add_argument("--has-gripper", action="store_true", default=True, help="Include gripper channel")
    parser.add_argument("--no-gripper", dest="has_gripper", action="store_false", help="Disable gripper")
    args = parser.parse_args()

    main(
        model_id=args.model,
        dataset_repo_id=args.dataset,
        episode_index=args.episode,
        num_joints=args.num_joints,
        has_gripper=args.has_gripper,
    )
