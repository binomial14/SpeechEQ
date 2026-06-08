"""Utility helper functions."""
import json
import os
from pathlib import Path
from typing import Dict, Any, Optional, List, Union, Tuple, Set


def get_audio_provider_config(
    config: Optional[Dict[str, Any]],
    provider_name: str,
) -> Dict[str, Any]:
    """Merge audio model provider settings from config.yaml.

    Provider blocks live under ``models.audio_models.providers`` in config.yaml.
    ``evaluate.py`` may also write CLI overrides under top-level ``audio_models``;
    those take precedence.
    """
    config = config or {}
    from_yaml = (
        config.get("models", {})
        .get("audio_models", {})
        .get("providers", {})
        .get(provider_name, {})
    )
    overrides = (
        config.get("audio_models", {})
        .get("providers", {})
        .get(provider_name, {})
    )
    if not from_yaml and not overrides:
        return {}
    merged = dict(from_yaml)
    merged.update(overrides)
    return merged


def load_json(file_path: str) -> Dict[str, Any]:
    """Load JSON file."""
    with open(file_path, "r") as f:
        return json.load(f)


def save_json(data: Dict[str, Any], file_path: str, indent: int = 2):
    """Save data to JSON file."""
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w") as f:
        json.dump(data, f, indent=indent)
        f.flush()  # Ensure data is written immediately
        os.fsync(f.fileno())  # Force write to disk


def extract_json_from_response(response: Optional[str]) -> Optional[Dict[str, Any]]:
    """Extract JSON from LLM response (handles markdown code blocks)."""
    if not response:
        return None
    
    try:
        # Remove markdown code blocks if present
        if "```json" in response:
            response = response.split("```json")[1].split("```")[0].strip()
        elif "```" in response:
            response = response.split("```")[1].split("```")[0].strip()
        return json.loads(response)
    except (json.JSONDecodeError, AttributeError, TypeError):
        return None


def validate_dataset_structure(dataset: Dict[str, Any]) -> tuple:
    """Validate that dataset has required structure."""
    errors = []
    
    required_keys = ["scenario", "conversation", "eq_scale", "audio_files"]
    for key in required_keys:
        if key not in dataset:
            errors.append(f"Missing required key: {key}")
    
    if "conversation" in dataset:
        if not isinstance(dataset["conversation"], list):
            errors.append("Conversation must be a list")
        else:
            for i, item in enumerate(dataset["conversation"]):
                if not isinstance(item, dict):
                    errors.append(f"Conversation item {i} must be a dict")
                else:
                    required_conv_keys = ["speaker", "sentence_number", "text"]
                    for key in required_conv_keys:
                        if key not in item:
                            errors.append(f"Conversation item {i} missing key: {key}")
    
    if "audio_files" in dataset:
        if not isinstance(dataset["audio_files"], list):
            errors.append("Audio files must be a list")
        else:
            for i, item in enumerate(dataset["audio_files"]):
                if not isinstance(item, dict):
                    errors.append(f"Audio file {i} must be a dict")
                else:
                    required_audio_keys = ["sentence_number", "speaker", "text", "audio_path"]
                    for key in required_audio_keys:
                        if key not in item:
                            errors.append(f"Audio file {i} missing key: {key}")
    
    return len(errors) == 0, errors


def scan_examples_for_subscale(subscale_name: str, main_scale_name: str, 
                               eq_scale_full_name: str, data_dir: Path,
                               batch_date: Optional[str] = None) -> List[Dict[str, Any]]:
    """Scan data directory for all examples matching a subscale.
    
    Args:
        subscale_name: Name of the subscale (e.g., "Self-Regard")
        main_scale_name: Name of the main scale (e.g., "Self-Perception")
        eq_scale_full_name: Full EQ scale name to match (e.g., "Self-Perception - Self-Regard")
        data_dir: Base directory to scan
        batch_date: Optional batch date (YYYYMMDD) to filter by timestamp
    
    Returns:
        List of example info dictionaries with example_number, output_path, scenario_title, timestamp
    """
    # Generate possible slugs
    possible_slugs = [
        subscale_name.lower().replace(" ", "_"),
        f"{main_scale_name.lower().replace(' ', '_')}_{subscale_name.lower().replace(' ', '_')}"
    ]
    
    actual_examples = []
    
    # Scan data_dir for subscale directories
    for slug in possible_slugs:
        subscale_dir = data_dir / slug
        if subscale_dir.exists() and subscale_dir.is_dir():
            # Scan all example directories
            for example_dir in subscale_dir.iterdir():
                if example_dir.is_dir() and not example_dir.name.startswith('batch_'):
                    metadata_path = example_dir / "metadata.json"
                    if metadata_path.exists():
                        try:
                            with open(metadata_path, 'r') as f:
                                metadata = json.load(f)
                            
                            # Check if this example matches the subscale
                            eq_scale = metadata.get("eq_scale", "")
                            example_timestamp = metadata.get("generation_metadata", {}).get("timestamp", "")
                            output_path = metadata.get("generation_metadata", {}).get("output_path", "")
                            
                            # Include if EQ scale matches
                            if eq_scale == eq_scale_full_name:
                                # Optionally filter by batch date
                                if batch_date and not example_timestamp.startswith(batch_date):
                                    continue
                                
                                # Get relative path
                                if output_path.startswith('data/'):
                                    output_path_str = output_path
                                else:
                                    # Construct relative path
                                    rel_path = example_dir.relative_to(data_dir.parent) if data_dir.parent in example_dir.parents else example_dir.relative_to(data_dir)
                                    output_path_str = f"data/{rel_path}" if not str(rel_path).startswith('data/') else str(rel_path)
                                
                                actual_examples.append({
                                    "example_number": len(actual_examples) + 1,
                                    "output_path": output_path_str,
                                    "scenario_title": metadata.get("scenario", {}).get("title", "N/A"),
                                    "timestamp": example_timestamp
                                })
                        except Exception as e:
                            continue
            
            # If we found examples, break (found the right directory)
            if actual_examples:
                break
    
    # Sort examples by timestamp and renumber
    actual_examples.sort(key=lambda x: x.get("timestamp", ""))
    for i, ex in enumerate(actual_examples, 1):
        ex["example_number"] = i
    
    return actual_examples


def save_results_incremental(
    all_results_list: List[Dict[str, Any]],
    results_path: Union[Path, str],
    dataset_name: str,
    model_name: str,
    use_api: bool,
    evaluator: Optional[str] = None,
    evaluator_config: Optional[Dict[str, Any]] = None,
) -> None:
    """
        For evaluate.py, we need to save the results incrementally to a file.
        Save current results to file, recalculating statistics.

        Args:
            evaluator: Optional evaluator name (e.g., "mcq", "persona", "multiturn-factor")
            evaluator_config: Optional evaluator-specific metadata (s6_context_mode, identity_preset, etc.)
    """
    # Calculate overall statistics
    total_examples = len(all_results_list)
    successful_examples = [r for r in all_results_list if r.get("overall", {}).get("total", 0) > 0]
    total_accuracy = sum(r["overall"]["accuracy"] for r in successful_examples) / len(successful_examples) if successful_examples else 0
    total_correct = sum(r["overall"]["correct"] for r in successful_examples)
    total_questions = sum(r["overall"]["total"] for r in successful_examples)

    # Sentence-level and sample-level majority-vote statistics
    # Sentence 4
    s4_valid = [r for r in successful_examples if r.get("sentence_4", {}).get("correct") is not None]
    s4_total = len(s4_valid)
    s4_correct = sum(1 for r in s4_valid if r["sentence_4"]["correct"] is True)
    s4_accuracy = (s4_correct / s4_total) if s4_total > 0 else 0.0

    # Sentence 6
    s6_valid = [r for r in successful_examples if r.get("sentence_6", {}).get("correct") is not None]
    s6_total = len(s6_valid)
    s6_correct = sum(1 for r in s6_valid if r["sentence_6"]["correct"] is True)
    s6_accuracy = (s6_correct / s6_total) if s6_total > 0 else 0.0

    # Sample-level (scenario-level) - only (T, T) counts as True
    sample_valid = [r for r in successful_examples if "sample_level" in r and r["sample_level"].get("correct") is not None]
    sample_total = len(sample_valid)
    sample_correct = sum(1 for r in sample_valid if r["sample_level"]["correct"] is True)
    sample_accuracy = (sample_correct / sample_total) if sample_total > 0 else 0.0

    # Calculate statistics per subscale
    subscale_stats = {}
    for result in all_results_list:
        eq_scale = result.get("eq_scale", "Unknown")
        if eq_scale not in subscale_stats:
            subscale_stats[eq_scale] = {
                "total_examples": 0,
                "successful_evaluations": 0,
                "failed_evaluations": 0,
                "total_correct": 0,
                "total_questions": 0,
                "accuracy": 0.0
            }

        subscale_stats[eq_scale]["total_examples"] += 1
        if result.get("overall", {}).get("total", 0) > 0:
            subscale_stats[eq_scale]["successful_evaluations"] += 1
            subscale_stats[eq_scale]["total_correct"] += result["overall"]["correct"]
            subscale_stats[eq_scale]["total_questions"] += result["overall"]["total"]
        else:
            subscale_stats[eq_scale]["failed_evaluations"] += 1

    # Calculate accuracy for each subscale
    for subscale, stats in subscale_stats.items():
        if stats["total_questions"] > 0:
            stats["accuracy"] = stats["total_correct"] / stats["total_questions"]

    # Build results summary
    results_summary = {
        "dataset_name": dataset_name,
        "model": model_name,
        "evaluation_type": "api" if use_api else "on_device",
        "total_examples": total_examples,
        "successful_evaluations": len(successful_examples),
        "failed_evaluations": total_examples - len(successful_examples),
        "overall_accuracy": total_accuracy,
        "total_correct_answers": total_correct,
        "total_questions": total_questions,
        # Majority-vote accuracies
        "sentence_4_stats": {
            "total_examples": s4_total,
            "correct": s4_correct,
            "accuracy": s4_accuracy,
        },
        "sentence_6_stats": {
            "total_examples": s6_total,
            "correct": s6_correct,
            "accuracy": s6_accuracy,
        },
        "sample_level_stats": {
            "total_examples": sample_total,
            "correct": sample_correct,
            "accuracy": sample_accuracy,
        },
        "subscale_statistics": subscale_stats,
        "results": all_results_list
    }

    # Add evaluator metadata when present
    if evaluator is not None:
        results_summary["evaluator"] = evaluator
    if evaluator_config:
        results_summary["evaluator_config"] = evaluator_config

    # Save to file
    save_json(results_summary, str(results_path))
    print(f"  💾 Results saved to: {results_path}")


def upsert_evaluation_result(
    all_results: List[Dict[str, Any]],
    result: Dict[str, Any],
) -> None:
    """Replace an existing result for the same dataset_id, or append if new."""
    dataset_id = result.get("dataset_id")
    if not dataset_id:
        all_results.append(result)
        return
    for i, existing in enumerate(all_results):
        if existing.get("dataset_id") == dataset_id:
            all_results[i] = result
            return
    all_results.append(result)


def load_gemini_resume_state(
    results_path: Union[Path, str],
) -> Tuple[List[Dict[str, Any]], Set[str]]:
    """
    Load prior Gemini API results for resume.

    Returns (all prior per-example results, dataset_ids with successful evaluations).
    Examples with overall.total > 0 are treated as complete and skipped on resume.
    """
    path = Path(results_path)
    if not path.exists():
        return [], set()
    data = load_json(str(path))
    results = list(data.get("results") or [])
    completed_ids = {
        r["dataset_id"]
        for r in results
        if r.get("dataset_id") and r.get("overall", {}).get("total", 0) > 0
    }
    return results, completed_ids

