#!/usr/bin/env python3
"""
Load a Hugging Face dataset (e.g. YOUR_HF_USERNAME/SpeechEQ_4k), validate that all
audio in each row can be loaded, drop rows with unloadable audio, and
re-upload the dataset to the same repo.
"""

import argparse
import os

from datasets import load_dataset
from tqdm import tqdm

# Try to load .env for HF_TOKEN
try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass


def _non_empty_audio(audio_value) -> bool:
    """Return True if audio is present and non-empty (no decoding)."""
    if audio_value is None:
        return False
    if isinstance(audio_value, bytes):
        return audio_value != b""
    if isinstance(audio_value, dict):
        arr = audio_value.get("array")
        return arr is not None and len(arr) > 0
    return False


def validate_row(example: dict) -> bool:
    """
    Return True if audio_high is non-empty for every turn, and audio_low is non-empty for turns 4 and 6.
    """
    conversation = example.get("conversation") or []
    for idx, conv in enumerate(conversation):
        if not _non_empty_audio(conv.get("audio_high")):
            return False
        if idx in (3, 5) and not _non_empty_audio(conv.get("audio_low")):
            return False
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Validate audio in HF dataset, drop bad rows, re-upload."
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="YOUR_HF_USERNAME/SpeechEQ_4k",
        help="Hugging Face dataset repo ID (default: YOUR_HF_USERNAME/SpeechEQ_4k)",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Hugging Face token (default: HF_TOKEN / HUGGINGFACE_TOKEN from env)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only validate and report; do not push to hub.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        default=True,
        help="Upload as private dataset (default: True).",
    )
    parser.add_argument(
        "--no-private",
        action="store_false",
        dest="private",
        help="Upload as public dataset.",
    )
    args = parser.parse_args()

    token = args.token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not args.dry_run and not token:
        print("Error: HF token required for upload. Set HF_TOKEN or pass --token.")
        return 1


    print("=" * 70)
    print("Loading dataset from Hugging Face Hub")
    print("=" * 70)
    print(f"Repo: {args.repo_id}")
    print(token)

    try:
        ds_dict = load_dataset(args.repo_id, token=token, trust_remote_code=True)
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        if not token and "private" in str(e).lower():
            print("Hint: If the repo is private, set HF_TOKEN or pass --token")
        return 1

    if isinstance(ds_dict, dict):
        # Use first split (e.g. "test")
        split_name = list(ds_dict.keys())[0]
        dataset = ds_dict[split_name]
        print(f"Using split: {split_name}")
    else:
        dataset = ds_dict
        split_name = "train"

    total = len(dataset)
    print(f"Total rows: {total}")

    print("\nValidating audio in each row...")
    valid_indices = []
    bad_indices = []
    for i in tqdm(range(total), desc="Validating"):
        if validate_row(dataset[i]):
            valid_indices.append(i)
        else:
            bad_indices.append(i)

    n_valid = len(valid_indices)
    n_bad = len(bad_indices)
    print(f"\nValid rows:   {n_valid}")
    print(f"Invalid rows: {n_bad} (will be dropped)")

    if n_bad > 0:
        print(f"\nFirst 20 invalid row indices: {bad_indices[:20]}")
        if n_valid == 0:
            print("No valid rows left. Exiting without uploading.")
            return 1

    filtered = dataset.select(valid_indices)
    print(f"\nFiltered dataset size: {len(filtered)}")

    if args.dry_run:
        print("\nDry run: not uploading.")
        return 0

    print("\n" + "=" * 70)
    print("Uploading filtered dataset to Hugging Face Hub")
    print("=" * 70)

    from datasets import DatasetDict
    dataset_dict = DatasetDict({split_name: filtered})

    upload_kwargs = {
        "repo_id": args.repo_id,
        "private": args.private,
    }
    if token:
        upload_kwargs["token"] = token

    try:
        dataset_dict.push_to_hub(**upload_kwargs)
        print(f"\nSuccessfully re-uploaded {args.repo_id} with {len(filtered)} rows.")
    except Exception as e:
        print(f"\nUpload failed: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
