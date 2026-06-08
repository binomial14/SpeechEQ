#!/usr/bin/env python3
"""
Convert SpeechEQ generated data to Hugging Face Dataset format.

Usage:
    # Convert all datasets and save locally
    python main_convert_to_hf.py --data-dir ./data --output-dir ./hf_dataset

    # Convert and upload to Hugging Face Hub
    python main_convert_to_hf.py --data-dir ./data --upload --repo-id username/speeq-dataset

    # Convert with audio loaded as arrays (for GPU training)
    python main_convert_to_hf.py --data-dir ./data --load-audio --audio-format array
"""

import argparse
import os
from pathlib import Path
from src.utils.dataset_converter import (
    convert_datasets_to_hf,
    save_hf_dataset,
    upload_to_hub
)

# Try to load .env file if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv(override=True)  # Override system env vars with .env file
except ImportError:
    # If dotenv is not installed, try to manually load .env file
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        with open(env_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ[key.strip()] = value.strip()  # This will override existing values


def main():
    parser = argparse.ArgumentParser(
        description="Convert SpeechEQ generated data to Hugging Face Dataset format"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="Root directory containing generated datasets (default: ./data)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./hf_dataset",
        help="Output directory for saved dataset (default: ./hf_dataset)"
    )
    parser.add_argument(
        "--load-audio",
        action="store_true",
        help="Load audio files into dataset (default: False, keep as paths)"
    )
    parser.add_argument(
        "--audio-format",
        type=str,
        choices=["array", "bytes", "path"],
        default="path",
        help="Audio format: array (numpy arrays), bytes (raw bytes for HF Hub upload), or path (file paths only, default). Note: For HF Hub upload, use 'bytes' to include audio files."
    )
    parser.add_argument(
        "--split-by-subscale",
        action="store_true",
        help="Split dataset by EQ subscale (default: False)"
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload dataset to Hugging Face Hub"
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Hugging Face repository ID (e.g., 'username/dataset-name')"
    )
    parser.add_argument(
        "--private",
        action="store_true",
        default=True,
        help="Make uploaded dataset private (default: True)"
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Hugging Face token (if not provided, uses HF_TOKEN from .env, environment, or ~/.huggingface/token)"
    )
    
    args = parser.parse_args()
    
    # Get token from .env file if not provided via command line
    if args.token is None:
        args.token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    
    # Validate arguments
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Error: Data directory does not exist: {data_dir}")
        return 1
    
    if args.upload and not args.repo_id:
        print("Error: --repo-id is required when --upload is specified")
        return 1
    
    # Convert datasets
    print("="*70)
    print("Converting SpeechEQ datasets to Hugging Face format")
    print("="*70)
    
    # Determine if we should load audio based on format
    # If format is "path", we don't load audio arrays/bytes
    # If format is "array" or "bytes", we load audio
    # IMPORTANT: For Hugging Face Hub upload, we MUST load audio as bytes
    # Otherwise only paths will be uploaded, and audio files won't be available
    load_audio = args.load_audio or (args.audio_format != "path")
    
    # If uploading to hub and using path format, warn and switch to bytes
    if args.upload and args.audio_format == "path":
        print("\n⚠ WARNING: Uploading to Hugging Face Hub with audio_format='path'")
        print("  Audio files will NOT be uploaded (only paths will be included)")
        print("  Switching to 'bytes' format to include audio files...")
        args.audio_format = "bytes"
        load_audio = True
    
    print(f"Audio format: {args.audio_format}")
    print(f"Load audio: {load_audio}")
    if args.upload:
        print("⚠ Upload mode: Audio files will be included in the dataset")
    
    dataset = convert_datasets_to_hf(
        data_dir=str(data_dir),
        load_audio=load_audio,
        audio_format=args.audio_format
    )
    
    if dataset is None:
        print("No datasets to convert!")
        return 1
    
    # Print dataset info
    print("\n" + "="*70)
    print("Dataset Information")
    print("="*70)
    print(f"Total examples: {len(dataset)}")
    print(f"Features: {list(dataset.features.keys())}")
    
    # Show sample
    print("\nSample example:")
    sample = dataset[0]
    print(f"  Dataset ID: {sample['dataset_id']}")
    print(f"  EQ Scale: {sample['eq_scale']}")
    print(f"  Scenario: {sample['scenario_title']}")
    print(f"  Conversation sentences: {len(sample['conversation'])}")
    
    # Save locally
    print("\n" + "="*70)
    print("Saving dataset...")
    print("="*70)
    save_hf_dataset(
        dataset,
        output_path=args.output_dir,
        split_by_subscale=args.split_by_subscale
    )
    
    # Upload to hub if requested
    if args.upload:
        print("\n" + "="*70)
        print("Uploading to Hugging Face Hub...")
        print("="*70)
        upload_to_hub(
            dataset,
            repo_id=args.repo_id,
            private=args.private,
            token=args.token
        )
    
    print("\n" + "="*70)
    print("Conversion complete!")
    print("="*70)
    print(f"\nTo load the dataset on another server:")
    print(f"  from datasets import load_from_disk")
    print(f"  dataset = load_from_disk('{args.output_dir}')")
    if args.upload:
        print(f"\nOr from Hugging Face Hub:")
        print(f"  from datasets import load_dataset")
        print(f"  dataset = load_dataset('{args.repo_id}')")
    
    return 0


if __name__ == "__main__":
    exit(main())

