"""
Convert SpeechEQ generated data to Hugging Face Dataset format.

This module provides functionality to:
1. Load generated datasets from the data directory
2. Convert to Hugging Face Dataset format
3. Upload to Hugging Face Hub (optional)
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
import soundfile as sf
import numpy as np
from datasets import Dataset, DatasetDict, Audio, Features, Value, Sequence
from tqdm import tqdm


def _ensure_str(val: Any) -> str:
    """Ensure a value is a string for HF text columns (persona, title, etc.). Coerce dict/list to JSON string."""
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, (dict, list)):
        return json.dumps(val, ensure_ascii=False)
    return str(val)


def load_audio_bytes(audio_path: str) -> bytes:
    """Load audio file as bytes."""
    with open(audio_path, 'rb') as f:
        return f.read()


def load_audio_array(audio_path: str) -> Dict[str, Any]:
    """Load audio file and return array with sample rate."""
    try:
        data, sample_rate = sf.read(audio_path)
        return {
            "array": data.astype(np.float32),
            "sampling_rate": sample_rate
        }
    except Exception as e:
        print(f"Warning: Could not load audio {audio_path}: {e}")
        return {
            "array": np.array([], dtype=np.float32),
            "sampling_rate": 16000
        }


def find_all_datasets(data_dir: str = "./data") -> List[Path]:
    """
    Find all generated datasets by scanning for metadata.json files.
    
    Expected structure: data/<eq_subscale_slug>/<dataset_id>/metadata.json
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        return []
    
    metadata_files = []
    for metadata_file in data_path.rglob("metadata.json"):
        # Skip batch statistics files
        if "batch_statistics" in str(metadata_file):
            continue
        metadata_files.append(metadata_file)
    
    return sorted(metadata_files)


def load_dataset_metadata(metadata_path: Path) -> Optional[Dict[str, Any]]:
    """Load and validate a single dataset metadata file."""
    try:
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        # Validate required fields
        required_keys = ["scenario", "conversation", "eq_scale", "audio_files", "generation_metadata"]
        for key in required_keys:
            if key not in metadata:
                print(f"Warning: Missing key '{key}' in {metadata_path}")
                return None
        
        return metadata
    except Exception as e:
        print(f"Error loading {metadata_path}: {e}")
        return None


def convert_to_hf_format(metadata: Dict[str, Any], base_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Convert a single dataset metadata to Hugging Face dataset row format.
    
    Args:
        metadata: The loaded metadata.json content
        base_path: Base path to resolve relative audio paths (if None, uses metadata's output_path)
    
    Returns:
        Dictionary ready for Hugging Face Dataset
    """
    gen_meta = metadata.get("generation_metadata", {})
    output_path = gen_meta.get("output_path", "")
    
    if base_path:
        dataset_base = base_path
    else:
        dataset_base = Path(output_path) if output_path else Path(".")
    
    # Resolve audio files
    audio_dir = dataset_base / "audio"
    
    # Build audio file mapping: sentence_number -> {high: path, low: path}
    # Also map by audio file number (01-08.mp3) for easier lookup
    audio_mapping = {}
    audio_file_mapping = {}  # Map by filename (01-08.mp3)
    for audio_file in metadata.get("audio_files", []):
        sentence_num = audio_file["sentence_number"]
        eq_level = audio_file["eq_level"]
        audio_path = audio_file.get("audio_path", "")
        
        # Resolve path
        if Path(audio_path).is_absolute():
            resolved_path = Path(audio_path)
        else:
            # Try relative to dataset_base first
            resolved_path = dataset_base / audio_path
            if not resolved_path.exists():
                # Try relative to current working directory
                resolved_path = Path(audio_path)
        
        if sentence_num not in audio_mapping:
            audio_mapping[sentence_num] = {}
        audio_mapping[sentence_num][eq_level] = {
            "path": str(resolved_path),
            "text": audio_file["text"],
            "speaker": audio_file["speaker"],
            "tone_description": audio_file.get("tone_description", "")
        }
        
        # Also map by filename for sentences 1-3, 5 (which don't have high/low)
        filename = resolved_path.name
        if filename:
            audio_file_mapping[filename] = {
                "path": str(resolved_path),
                "sentence_num": sentence_num,
                "eq_level": eq_level
            }
    
    # Build conversation with audio references
    # For sentences 1-3, 5: use single audio file (01-03.mp3, 05.mp3)
    # For sentences 4, 6: use high/low options (04.mp3/05.mp3, 07.mp3/08.mp3)
    conversation_with_audio = []
    for sent in metadata.get("conversation", []):
        sentence_num = sent["sentence_number"]
        audio_info = audio_mapping.get(sentence_num, {})
        
        # Get audio paths - use absolute paths for better portability
        audio_high_path = audio_info.get("high", {}).get("path", "")
        audio_low_path = audio_info.get("low", {}).get("path", "")
        
        # For sentences without high/low (1-3, 5), the "high" path is the single audio file
        # Convert to absolute paths if they exist
        if audio_high_path:
            audio_high_path = str(Path(audio_high_path).resolve())
        if audio_low_path:
            audio_low_path = str(Path(audio_low_path).resolve())
        
        # Get tone descriptions from audio mapping
        tone_high = audio_info.get("high", {}).get("tone_description", "")
        tone_low = audio_info.get("low", {}).get("tone_description", "")
        
        conv_item = {
            "sentence_number": sentence_num,
            "speaker": sent["speaker"],
            "text": sent["text"],
            "audio_high": audio_high_path,  # Will be replaced with actual data if load_audio=True
            "audio_low": audio_low_path if audio_low_path else "",  # Empty string if no low option
            "tone_high": tone_high if tone_high else "",  # Tone description for high EQ option
            "tone_low": tone_low if tone_low else "",  # Tone description for low EQ option
            "has_high_low_options": "low" in audio_info
        }
        conversation_with_audio.append(conv_item)
    
    # Extract scenario info
    scenario = metadata.get("scenario", {})
    
    # Build HF dataset row
    hf_row = {
        # Dataset identification
        "dataset_id": gen_meta.get("dataset_id", ""),
        "eq_scale": metadata.get("eq_scale", ""),
        "timestamp": gen_meta.get("timestamp", ""),
        
        # Scenario (ensure all text fields are strings; some metadata may have dict/list)
        "scenario_title": _ensure_str(scenario.get("title", "")),
        "scenario_context": _ensure_str(scenario.get("context", "")),
        "scenario_description": _ensure_str(scenario.get("description", "")),
        
        # Speaker 1 info
        "speaker1_name": _ensure_str(scenario.get("speaker1_name", "")),
        "speaker1_role": _ensure_str(scenario.get("speaker1_role", "")),
        "speaker1_gender": _ensure_str(scenario.get("speaker1_gender", "")),
        "speaker1_persona": _ensure_str(scenario.get("speaker1_persona", "")),
        "speaker1_voice": _ensure_str(scenario.get("speaker1_voice", "")),
        
        # Speaker 2 info
        "speaker2_name": _ensure_str(scenario.get("speaker2_name", "")),
        "speaker2_role": _ensure_str(scenario.get("speaker2_role", "")),
        "speaker2_gender": _ensure_str(scenario.get("speaker2_gender", "")),
        "speaker2_persona_high": _ensure_str(scenario.get("speaker2_persona_high", "")),
        "speaker2_persona_low": _ensure_str(scenario.get("speaker2_persona_low", "")),
        "speaker2_voice": _ensure_str(scenario.get("speaker2_voice", "")),
        
        # Conversation (as list of dicts)
        "conversation": conversation_with_audio,
        
        # Audio file paths (for reference)
        "audio_files": [af.get("audio_path", "") for af in metadata.get("audio_files", [])],
        
        # Full metadata (for completeness)
        "full_metadata": json.dumps(metadata)
    }
    
    return hf_row


def convert_datasets_to_hf(
    data_dir: str = "./data",
    load_audio: bool = False,
    audio_format: str = "path"
) -> Dataset:
    """
    Convert all generated datasets to Hugging Face Dataset format.
    
    Args:
        data_dir: Root directory containing generated datasets
        load_audio: If True, load audio as arrays. If False, keep as file paths.
        audio_format: "array" to load audio arrays, "bytes" for raw bytes, "path" for paths only
    
    Returns:
        Hugging Face Dataset
    """
    print(f"Scanning for datasets in: {data_dir}")
    metadata_files = find_all_datasets(data_dir)
    
    if not metadata_files:
        print("No datasets found!")
        return None
    
    print(f"Found {len(metadata_files)} datasets")
    
    # Load and convert all datasets
    hf_rows = []
    failed = 0
    
    for metadata_path in tqdm(metadata_files, desc="Converting datasets"):
        metadata = load_dataset_metadata(metadata_path)
        if not metadata:
            print(f"  ⚠ Skipping {metadata_path}: Failed to load or validate metadata")
            failed += 1
            continue
        
        # Get base path for resolving audio files
        dataset_base = metadata_path.parent
        
        try:
            hf_row = convert_to_hf_format(metadata, dataset_base)
            
            # Load audio if requested
            # For Hugging Face Hub upload, we need to include audio files as bytes
            if load_audio and audio_format != "path":
                # Load audio for ALL sentences
                for conv_item in hf_row["conversation"]:
                    # Load high EQ audio (exists for all sentences)
                    if conv_item.get("audio_high") and Path(conv_item["audio_high"]).exists():
                        audio_path = Path(conv_item["audio_high"])
                        if audio_format == "array":
                            audio_data = load_audio_array(str(audio_path))
                            # Replace path with actual audio data
                            conv_item["audio_high"] = {
                                "array": audio_data["array"],
                                "sampling_rate": audio_data["sampling_rate"]
                            }
                        elif audio_format == "bytes":
                            # Replace path with actual audio bytes
                            conv_item["audio_high"] = load_audio_bytes(str(audio_path))
                    elif audio_format == "array":
                        # Provide empty arrays if file doesn't exist
                        conv_item["audio_high"] = {
                            "array": np.array([], dtype=np.float32),
                            "sampling_rate": 16000
                        }
                    elif audio_format == "bytes":
                        # Provide empty bytes if file doesn't exist
                        conv_item["audio_high"] = b""
                    
                    # Load low EQ audio (only for sentences 4 and 6)
                    if conv_item.get("has_high_low_options") and conv_item.get("audio_low"):
                        if Path(conv_item["audio_low"]).exists():
                            audio_path = Path(conv_item["audio_low"])
                            if audio_format == "array":
                                audio_data = load_audio_array(str(audio_path))
                                # Replace path with actual audio data
                                conv_item["audio_low"] = {
                                    "array": audio_data["array"],
                                    "sampling_rate": audio_data["sampling_rate"]
                                }
                            elif audio_format == "bytes":
                                # Replace path with actual audio bytes
                                conv_item["audio_low"] = load_audio_bytes(str(audio_path))
                        elif audio_format == "array":
                            # Provide empty arrays if file doesn't exist
                            conv_item["audio_low"] = {
                                "array": np.array([], dtype=np.float32),
                                "sampling_rate": 16000
                            }
                        elif audio_format == "bytes":
                            # Provide empty bytes if file doesn't exist
                            conv_item["audio_low"] = b""
            
            hf_rows.append(hf_row)
        except Exception as e:
            print(f"  ⚠ Error converting {metadata_path}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
            continue
    
    if failed > 0:
        print(f"\n⚠ Warning: {failed} datasets failed to convert")
        print(f"  Total found: {len(metadata_files)}")
        print(f"  Successfully converted: {len(hf_rows)}")
        print(f"  Failed: {failed}")
    
    if not hf_rows:
        print("No datasets successfully converted!")
        return None
    
    print(f"\n✓ Successfully converted {len(hf_rows)} datasets")
    if len(metadata_files) != len(hf_rows):
        print(f"  Note: Found {len(metadata_files)} metadata files, converted {len(hf_rows)}")
        print(f"  {len(metadata_files) - len(hf_rows)} files were skipped due to errors")
    
    # Create dataset - let Hugging Face infer the features
    # This works better for nested structures like conversation
    # Note: Dataset.from_list() doesn't exist in datasets 2.4.0+, use from_dict instead
    if not hf_rows:
        return None
    
    # Convert list of dicts to dict of lists format (columnar format)
    dataset_dict = {k: [row[k] for row in hf_rows] for k in hf_rows[0].keys()}
    
    # If Dataset.from_dict fails with "Expected bytes, got dict", identify which column/row/item
    import pyarrow as pa
    try:
        dataset = Dataset.from_dict(dataset_dict)
    except pa.ArrowTypeError as e:
        if "bytes" in str(e) and "dict" in str(e):
            print(f"\n❌ ArrowTypeError: {e}")
            print("   Identifying which column and which row/item have dict instead of bytes...")
            for col_name, col_data in dataset_dict.items():
                try:
                    pa.Table.from_pydict({col_name: col_data})
                except pa.ArrowTypeError:
                    print(f"\n   Failing column: '{col_name}'")
                    if col_name == "conversation":
                        for row_idx, cell in enumerate(col_data):
                            if isinstance(cell, list):
                                for item_idx, item in enumerate(cell):
                                    if isinstance(item, dict):
                                        ah, al = item.get("audio_high"), item.get("audio_low")
                                        if isinstance(ah, dict):
                                            print(f"   Row {row_idx}, conversation[{item_idx}].audio_high is dict (dataset_id={hf_rows[row_idx].get('dataset_id', '?')})")
                                            print(f"      value: {ah}")
                                        if isinstance(al, dict):
                                            print(f"   Row {row_idx}, conversation[{item_idx}].audio_low is dict (dataset_id={hf_rows[row_idx].get('dataset_id', '?')})")
                                            print(f"      value: {al}")
                    else:
                        for row_idx, cell in enumerate(col_data):
                            if isinstance(cell, dict):
                                print(f"   Row {row_idx} has dict (dataset_id={hf_rows[row_idx].get('dataset_id', '?')})")
                                print(f"      value: {cell}")
                    break
        raise
    
    # Verify audio format for Hub upload
    if audio_format == "bytes":
        print("\n✓ Audio format: bytes (ready for Hugging Face Hub upload)")
        print("  All audio files are embedded in the dataset")
    elif audio_format == "array":
        print("\n✓ Audio format: array (numpy arrays with sampling rate)")
        print("  Suitable for training/processing")
    else:
        print("\n⚠ Audio format: path (file paths only)")
        print("  Dataset will only work on the original machine")
        print("  Use --audio-format bytes for Hub upload")
    
    return dataset


def save_hf_dataset(
    dataset: Dataset,
    output_path: str = "./hf_dataset",
    split_by_subscale: bool = False
) -> None:
    """
    Save Hugging Face dataset to disk.
    
    Args:
        dataset: The Hugging Face Dataset
        output_path: Directory to save the dataset
        split_by_subscale: If True, split dataset by EQ subscale
    """
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Always create a "test" split
    dataset_dict = DatasetDict({"test": dataset})
    dataset_dict.save_to_disk(str(output_dir))
    print(f"Saved dataset with 'test' split to: {output_dir}")


def upload_to_hub(
    dataset: Dataset,
    repo_id: str,
    private: bool = True,
    token: Optional[str] = None
) -> None:
    """
    Upload dataset to Hugging Face Hub.
    
    Args:
        dataset: The Hugging Face Dataset
        repo_id: Repository ID (e.g., "username/dataset-name")
        private: Whether the dataset should be private
        token: Hugging Face token (if None, uses environment variable HF_TOKEN or ~/.huggingface/token)
    """
    try:
        print(f"\nUploading dataset to Hugging Face Hub...")
        print(f"  Repository: {repo_id}")
        print(f"  Private: {private}")
        print(f"  Examples: {len(dataset)}")
        print(f"  Features: {list(dataset.features.keys())[:10]}...")  # Show first 10 features
        
        # Estimate dataset size
        try:
            import sys
            dataset_size_mb = sys.getsizeof(dataset) / (1024 * 1024)
            if dataset_size_mb > 100:
                print(f"  ⚠ Large dataset detected (~{dataset_size_mb:.1f} MB)")
                print(f"    Upload may take several minutes. Please be patient.")
                print(f"    If upload fails, try again - it will resume from where it stopped.")
        except:
            pass
        
        # Check if audio is embedded (bytes format)
        sample = dataset[0]
        conv_sample = sample["conversation"][0] if sample.get("conversation") else {}
        audio_high = conv_sample.get("audio_high", "")
        if isinstance(audio_high, bytes):
            print(f"  ✓ Audio format: bytes (embedded in dataset)")
        elif isinstance(audio_high, dict) and "array" in audio_high:
            print(f"  ✓ Audio format: array (numpy arrays)")
        else:
            print(f"  ⚠ Audio format: paths (audio files NOT embedded)")
            print(f"    Warning: Audio files may not be available on other devices!")
        
        # Verify token permissions if token is provided
        if token:
            try:
                from huggingface_hub import HfApi
                import os
                # Save original token if exists
                original_token = os.environ.get("HF_TOKEN")
                # Set token in environment for HfApi
                os.environ["HF_TOKEN"] = token
                try:
                    api = HfApi()
                    # Try to get user info to verify token works
                    user_info = api.whoami()
                    print(f"  ✓ Token verified - logged in as: {user_info.get('name', 'unknown')}")
                finally:
                    # Restore original token
                    if original_token:
                        os.environ["HF_TOKEN"] = original_token
                    elif "HF_TOKEN" in os.environ:
                        del os.environ["HF_TOKEN"]
            except Exception as e:
                print(f"  ⚠ Warning: Could not verify token: {e}")
                print(f"    Proceeding anyway, but upload may fail if token is invalid")
        
        # Wrap dataset in DatasetDict with "test" split to ensure correct split name
        # If we push a Dataset directly, it defaults to "train" split
        dataset_dict = DatasetDict({"test": dataset})
        print(f"  Split name: test")
        print(f"  Starting upload...")
        print(f"  ⚠ IMPORTANT: For large datasets (800MB+), upload can take 20-60+ minutes")
        print(f"  The upload process may appear stuck but is actually working in the background")
        print(f"  You can monitor progress by checking the repository on Hugging Face Hub")
        print(f"  URL: https://huggingface.co/datasets/{repo_id}")
        print(f"")
        
        # Use push_to_hub with explicit parameters
        upload_kwargs = {
            "repo_id": repo_id,
            "private": private,
        }
        if token:
            upload_kwargs["token"] = token
        
        # Enable verbose logging to see progress
        import logging
        logging.basicConfig(level=logging.INFO)
        
        print(f"  Upload started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  This may take a while - please be patient...")
        print(f"")
        
        try:
            dataset_dict.push_to_hub(**upload_kwargs)
        except KeyboardInterrupt:
            print(f"\n  ⚠ Upload interrupted by user")
            print(f"  You can resume the upload by running the command again")
            raise
        except Exception as upload_error:
            print(f"\n  ✗ Upload error: {upload_error}")
            print(f"  The upload may have partially completed")
            print(f"  Check the repository to see what was uploaded: https://huggingface.co/datasets/{repo_id}")
            raise
        
        print(f"  Upload completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        print(f"\n✓ Successfully uploaded dataset to: {repo_id}")
        print(f"\nTo download on another device:")
        print(f"  from datasets import load_dataset")
        print(f"  dataset = load_dataset('{repo_id}')")
        print(f"\nExample usage:")
        print(f"  example = dataset[0]")
        print(f"  # Access audio bytes:")
        print(f"  audio_bytes = example['conversation'][0]['audio_high']")
        print(f"  # Save to file:")
        print(f"  with open('audio.mp3', 'wb') as f:")
        print(f"      f.write(audio_bytes)")
        
    except Exception as e:
        error_msg = str(e)
        print(f"\n✗ Error uploading to hub: {error_msg}")
        
        # Check for specific error types
        if "410" in error_msg or "Gone" in error_msg:
            print("\n⚠ 410 Gone Error - This usually means:")
            print("  - Upload URL expired (large files take time to upload)")
            print("  - Network interruption during upload")
            print("  - Repository state changed during upload")
            print("\n  Solutions:")
            print("  1. Try uploading again (the upload will resume)")
            print("  2. Check your internet connection stability")
            print("  3. For very large datasets (>1GB), consider splitting or compressing")
        
        if "401" in error_msg or "403" in error_msg or "Invalid token" in error_msg:
            print("\n⚠ Authentication Error - This usually means:")
            print("  - Token is invalid or expired")
            print("  - Token doesn't have 'write' permissions")
            print("\n  Solutions:")
            print("  1. Generate a new token with 'write' role at:")
            print("     https://huggingface.co/settings/tokens")
            print("  2. Update your .env file with: HF_TOKEN=your_new_token")
            print("  3. Or use: huggingface-cli login")
        
        if "413" in error_msg or "Request Entity Too Large" in error_msg:
            print("\n⚠ File Too Large Error:")
            print("  - Hugging Face Hub has file size limits")
            print("  - Consider splitting the dataset or using compression")
        
        print("\nGeneral Troubleshooting:")
        print("  1. Make sure you're logged in: huggingface-cli login")
        print("  2. Check that the repo_id is correct (username/dataset-name)")
        print("  3. Verify you have write access to the repository")
        print("  4. Check your internet connection")
        print("  5. For large datasets, try uploading during off-peak hours")
        
        raise

