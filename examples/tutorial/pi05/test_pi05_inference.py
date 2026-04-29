"""
Quick inference test for PI0.5 using a LeRobotDataset episode.

Usage:
    HF_TOKEN=your_token python examples/tutorial/pi05/test_pi05_inference.py
    python examples/tutorial/pi05/test_pi05_inference.py --hf-token your_token
    python examples/tutorial/pi05/test_pi05_inference.py --model lerobot/pi05_base --dataset lerobot/libero --episode 0

A Hugging Face token is required for gated model access.
Request access at: https://huggingface.co/google/paligemma-3b-pt-224
"""

import argparse
import os
import sys

import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05 import PI05Policy

_GATED_MODEL = "google/paligemma-3b-pt-224"
_TOKEN_HELP = (
    f"\nA Hugging Face token with access to '{_GATED_MODEL}' is required.\n"
    "  1. Request access at https://huggingface.co/google/paligemma-3b-pt-224\n"
    "  2. Generate a token at https://huggingface.co/settings/tokens\n"
    "  3. Pass it via --hf-token <token>  OR  set HF_TOKEN=<token> in your environment."
)


def resolve_hf_token(cli_token: str | None) -> str:
    token = cli_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        print(f"ERROR: No Hugging Face token found.{_TOKEN_HELP}", file=sys.stderr)
        sys.exit(1)
    return token


def main(model_id: str, dataset_repo_id: str, episode_index: int, hf_token: str) -> None:
    # Login so the HF Hub client can access gated repos (paligemma-3b-pt-224)
    from huggingface_hub import login

    login(token=hf_token, add_to_git_credential=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load policy
    print(f"Loading policy from: {model_id}")
    policy = PI05Policy.from_pretrained(model_id).to(device).eval()

    # Build pre/post processors (handles normalization, tokenization, etc.)
    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        model_id,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )

    # Load dataset
    print(f"Loading dataset: {dataset_repo_id}")
    dataset = LeRobotDataset(dataset_repo_id)

    # Resolve absolute frame indices for the requested episode
    from_idx = dataset.meta.episodes["dataset_from_index"][episode_index]
    to_idx = dataset.meta.episodes["dataset_to_index"][episode_index]
    num_frames = to_idx - from_idx
    print(f"Episode {episode_index}: frames {from_idx}–{to_idx - 1} ({num_frames} frames)")

    # Run inference on the first frame of the episode
    frame_index = from_idx
    frame = dict(dataset[frame_index])

    print(f"Frame keys: {list(frame.keys())}")

    # Remap dataset image keys to the names the model config expects.
    # E.g. "observation.images.image" -> "observation.images.base_0_rgb"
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

    print(f"Predicted action: {pred_action}")
    print(f"Action shape: {pred_action.shape}")
    print("Inference complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PI0.5 inference test. Requires HF token for gated paligemma-3b-pt-224 access."
    )
    parser.add_argument("--model", default="lerobot/pi05_base", help="HuggingFace model ID or local path")
    parser.add_argument("--dataset", default="lerobot/libero", help="HuggingFace dataset repo ID")
    parser.add_argument("--episode", type=int, default=0, help="Episode index to test")
    parser.add_argument(
        "--hf-token",
        default=None,
        help="Hugging Face token for gated model access (google/paligemma-3b-pt-224). "
        "Falls back to HF_TOKEN or HUGGING_FACE_HUB_TOKEN env vars.",
    )
    args = parser.parse_args()

    token = resolve_hf_token(args.hf_token)
    main(model_id=args.model, dataset_repo_id=args.dataset, episode_index=args.episode, hf_token=token)
