#!/usr/bin/env python3
"""
Tone Evaluation Script

This script evaluates the model's ability to match audio clips to tone descriptions.
For each example, it loads sentence 4 and sentence 6 with their high/low EQ tone texts and audio files,
and asks the model to match the audio to the correct tone description.

Uses vLLM batching similar to evaluate.py, with 3 runs per example and majority vote.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
from datasets import load_from_disk, load_dataset
from dotenv import load_dotenv
from src.evaluation.mcq_evaluator import MCQEvaluator
from src.utils.helpers import save_json
from src.evaluation.batch_processor import BatchRequest
import tempfile
import soundfile as sf
import random
import re


# Load environment variables
load_dotenv(override=True)

def load_filtered_ids(filter_file: str = "filtered_ids.txt") -> set:
    """Load dataset IDs from filtered_ids.txt file.
    
    Args:
        filter_file: Path to the file containing filtered dataset IDs (one per line)
    
    Returns:
        Set of dataset IDs to filter
    """
    filter_path = Path(filter_file)
    if not filter_path.exists():
        raise FileNotFoundError(f"Filter file not found: {filter_file}")
    
    filtered_ids = set()
    with open(filter_path, 'r', encoding='utf-8') as f:
        for line in f:
            dataset_id = line.strip()
            if dataset_id:  # Skip empty lines
                filtered_ids.add(dataset_id)
    
    return filtered_ids


def determine_option_order(example_id: str, sentence_num: int, run_idx: int, num_runs: int = 3) -> bool:
    """Determine option order for a given example, sentence, and run.
    
    This function ensures that:
    - Run 0 and Run 1 always have different orders
    - Run 2+ are independently determined for maximum diversity
    - Same example + same run_idx = same order (deterministic)
    
    Args:
        example_id: Unique identifier for the example
        sentence_num: Sentence number (4 or 6)
        run_idx: Index of the run (0-based)
        num_runs: Total number of runs (default 3)
    
    Returns:
        True if high option should be first (option1), False if low option should be first (option2)
    """
    base_hash = hash(f"{example_id}_s{sentence_num}") % 2
    if run_idx == 0:
        # Run 0: use base_hash
        return (base_hash == 0)
    elif run_idx == 1:
        # Run 1: always opposite of run 0
        return (base_hash != 0)
    else:
        # Run 2+: use independent hash for maximum diversity
        run_hash = hash(f"{example_id}_s{sentence_num}_run{run_idx}") % 2
        return (run_hash == 0)


def convert_hf_to_tone_eval_format(hf_example: dict) -> dict:
    """Convert Hugging Face dataset example to tone evaluation format.
    
    Extracts sentence 4 and sentence 6 with their tone descriptions and audio files.
    """
    tone_data = {}  # {sentence_num: {"high": {"tone": str, "audio_path": str}, "low": {...}}}
    
    for conv_item in hf_example["conversation"]:
        sentence_num = conv_item["sentence_number"]
        
        # Only process sentences 4 and 6
        if sentence_num not in [4, 6]:
            continue
        
        # Get tone descriptions
        tone_high = conv_item.get("tone_high", "")
        tone_low = conv_item.get("tone_low", "")
        
        # Handle audio_high
        audio_high = conv_item.get("audio_high")
        audio_high_path = None
        if audio_high:
            if isinstance(audio_high, bytes):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                    tmp.write(audio_high)
                    audio_high_path = tmp.name
            elif isinstance(audio_high, dict) and "array" in audio_high:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    sf.write(tmp.name, audio_high["array"], audio_high.get("sampling_rate", 16000))
                    audio_high_path = tmp.name
            else:
                audio_high_path = str(audio_high)
        
        # Handle audio_low
        audio_low = conv_item.get("audio_low")
        audio_low_path = None
        if audio_low:
            if isinstance(audio_low, bytes):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                    tmp.write(audio_low)
                    audio_low_path = tmp.name
            elif isinstance(audio_low, dict) and "array" in audio_low:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    sf.write(tmp.name, audio_low["array"], audio_low.get("sampling_rate", 16000))
                    audio_low_path = tmp.name
            else:
                audio_low_path = str(audio_low)
        
        tone_data[sentence_num] = {
            "high": {"tone": tone_high, "audio_path": audio_high_path},
            "low": {"tone": tone_low, "audio_path": audio_low_path},
        }
    
    return {
        "scenario": {
            "title": hf_example.get("scenario_title", ""),
            "context": hf_example.get("scenario_context", ""),
            "description": hf_example.get("scenario_description", ""),
        },
        "tone_data": tone_data,
        "eq_scale": hf_example.get("eq_scale", ""),
        "dataset_id": hf_example.get("dataset_id", "")
    }


def parse_tone_response(response: str) -> Dict[str, Any]:
    """Parse model response for tone evaluation with improved robustness.
    
    Expected format (new prompt uses Audio [A/B] and Tone [X/Y]):
    {
      "matching": {
        "Audio_A": "Tone [X]" or "Tone [Y]",
        "Audio_B": "Tone [X]" or "Tone [Y]"
      }
    }
    
    Maps back to:
    - Audio A -> audio1, Audio B -> audio2
    - Tone X -> tone1, Tone Y -> tone2
    """
    import json
    
    # Try to find JSON in response using balanced brace matching
    json_objects = []
    brace_count = 0
    start_idx = -1
    
    for i, char in enumerate(response):
        if char == '{':
            if brace_count == 0:
                start_idx = i
            brace_count += 1
        elif char == '}':
            brace_count -= 1
            if brace_count == 0 and start_idx >= 0:
                json_str = response[start_idx:i+1]
                try:
                    json_obj = json.loads(json_str)
                    json_objects.append(json_obj)
                except json.JSONDecodeError:
                    pass
                start_idx = -1
    
    # If no balanced JSON found, try regex fallback
    if not json_objects:
        json_patterns = [
            r'\{[^{}]*(?:"matching"|"Audio_A"|"Audio_B"|"audio_A"|"audio_B")[^{}]*\}',
            r'\{[^{}]*"matching"[^{}]*\{[^{}]*"Audio_[AB]"[^{}]*"Audio_[AB]"[^{}]*\}[^{}]*\}',
        ]
        for pattern in json_patterns:
            matches = re.finditer(pattern, response, re.DOTALL)
            for match in matches:
                try:
                    json_obj = json.loads(match.group())
                    json_objects.append(json_obj)
                except json.JSONDecodeError:
                    continue
    
    # Process JSON objects (from last to first, most recent first)
    for json_obj in reversed(json_objects):
        audio1_matches = None  # Maps to Audio A
        audio2_matches = None  # Maps to Audio B
        reasoning = json_obj.get("logical_justification", json_obj.get("reasoning", ""))
        
        # Try matching structure (new format: {"matching": {"Audio_A": "Tone [X]", "Audio_B": "Tone [Y]"}})
        matching = json_obj.get("matching", {})
        if isinstance(matching, dict):
            # Handle various key formats: "Audio_A", "audio_A", "Audio A", "A"
            for key in matching:
                key_lower = key.lower().strip()
                value = str(matching[key]).strip()
                
                # Check if this is Audio A
                if "audio_a" in key_lower or key_lower == "a" or (key_lower.startswith("audio") and "a" in key_lower and "b" not in key_lower):
                    audio1_matches = value
                # Check if this is Audio B
                elif "audio_b" in key_lower or key_lower == "b" or (key_lower.startswith("audio") and "b" in key_lower):
                    audio2_matches = value
        
        # Try direct fields (backward compatibility)
        if audio1_matches is None:
            if "audio1_matches" in json_obj:
                audio1_matches = json_obj["audio1_matches"]
            elif "audio_A" in json_obj:
                audio1_matches = json_obj["audio_A"]
            elif "audio_a" in json_obj:
                audio1_matches = json_obj["audio_a"]
        
        if audio2_matches is None:
            if "audio2_matches" in json_obj:
                audio2_matches = json_obj["audio2_matches"]
            elif "Audio_B" in json_obj:
                audio2_matches = json_obj["Audio_B"]
            elif "audio_b" in json_obj:
                audio2_matches = json_obj["audio_b"]
        
        # Try old matching_results structure (backward compatibility)
        if audio1_matches is None or audio2_matches is None:
            matching_results = json_obj.get("matching_results", {})
            if isinstance(matching_results, dict):
                if audio1_matches is None and "audio1" in matching_results:
                    audio1_matches = matching_results["audio1"]
                if audio2_matches is None and "audio2" in matching_results:
                    audio2_matches = matching_results["audio2"]
        
        # Normalize tone references: Tone [X] or Tone X -> tone1, Tone [Y] or Tone Y -> tone2
        audio1_tone = None
        audio2_tone = None
        
        def normalize_tone(tone_str: str) -> Optional[str]:
            """Convert Tone [X]/Tone X -> tone1, Tone [Y]/Tone Y -> tone2"""
            if not tone_str:
                return None
            tone_lower = str(tone_str).lower().strip()
            # Remove brackets and whitespace
            tone_lower = re.sub(r'[\[\]]', '', tone_lower).strip()
            
            # Check for X (tone1)
            if "x" in tone_lower or ("tone" in tone_lower and "x" in tone_lower):
                return "tone1"
            # Check for Y (tone2)
            elif "y" in tone_lower or ("tone" in tone_lower and "y" in tone_lower):
                return "tone2"
            # Backward compatibility: check for 1/2
            elif "tone1" in tone_lower or "description1" in tone_lower or ("1" in tone_lower and "tone" in tone_lower):
                return "tone1"
            elif "tone2" in tone_lower or "description2" in tone_lower or ("2" in tone_lower and "tone" in tone_lower):
                return "tone2"
            return None
        
        if audio1_matches:
            audio1_tone = normalize_tone(audio1_matches)
        if audio2_matches:
            audio2_tone = normalize_tone(audio2_matches)
        
        if audio1_tone and audio2_tone:
            return {
                "audio1_matches": audio1_tone,
                "audio2_matches": audio2_tone,
                "reasoning": reasoning,
                "raw_response": response
            }
    
    # Fallback: try to extract from reasoning text
    reasoning_text = response.lower()
    
    # Patterns for Audio A/B and Tone X/Y
    audio_a_patterns = [
        r'audio\s*[\[\(]?a[\]\)]?.*?(?:matches|is|corresponds?|belongs?|assigned?)\s*(?:to|with)?\s*(?:tone|description)\s*[\[\(]?([xy])[\]\)]?',
        r'audio\s*[\[\(]?a[\]\)]?.*?tone\s*[\[\(]?([xy])[\]\)]?',
        r'[\[\(]?a[\]\)]?\s*(?:matches|is|corresponds?|belongs?)\s*(?:to|with)?\s*tone\s*[\[\(]?([xy])[\]\)]?',
    ]
    audio_b_patterns = [
        r'audio\s*[\[\(]?b[\]\)]?.*?(?:matches|is|corresponds?|belongs?|assigned?)\s*(?:to|with)?\s*(?:tone|description)\s*[\[\(]?([xy])[\]\)]?',
        r'audio\s*[\[\(]?b[\]\)]?.*?tone\s*[\[\(]?([xy])[\]\)]?',
        r'[\[\(]?b[\]\)]?\s*(?:matches|is|corresponds?|belongs?)\s*(?:to|with)?\s*tone\s*[\[\(]?([xy])[\]\)]?',
    ]
    
    # Also try backward compatibility patterns (audio 1/2, tone 1/2)
    audio_a_patterns.extend([
        r'audio\s*1.*?(?:matches|is|corresponds?|belongs?)\s*(?:to|with)?\s*(?:tone|description)\s*([12])',
        r'audio\s*1.*?(?:tone|description)\s*([12])',
    ])
    audio_b_patterns.extend([
        r'audio\s*2.*?(?:matches|is|corresponds?|belongs?)\s*(?:to|with)?\s*(?:tone|description)\s*([12])',
        r'audio\s*2.*?(?:tone|description)\s*([12])',
    ])
    
    audio1_tone = None
    audio2_tone = None
    
    for pattern in audio_a_patterns:
        match = re.search(pattern, reasoning_text, re.IGNORECASE)
        if match:
            tone_label = match.group(1).lower()
            # Map X -> tone1, Y -> tone2, or 1 -> tone1, 2 -> tone2
            if tone_label == "x" or tone_label == "1":
                audio1_tone = "tone1"
            elif tone_label == "y" or tone_label == "2":
                audio1_tone = "tone2"
            break
    
    for pattern in audio_b_patterns:
        match = re.search(pattern, reasoning_text, re.IGNORECASE)
        if match:
            tone_label = match.group(1).lower()
            # Map X -> tone1, Y -> tone2, or 1 -> tone1, 2 -> tone2
            if tone_label == "x" or tone_label == "1":
                audio2_tone = "tone1"
            elif tone_label == "y" or tone_label == "2":
                audio2_tone = "tone2"
            break
    
    if audio1_tone and audio2_tone:
        return {
            "audio1_matches": audio1_tone,
            "audio2_matches": audio2_tone,
            "reasoning": response,
            "raw_response": response
        }
    
    # If parsing fails, return error
    return {
        "audio1_matches": None,
        "audio2_matches": None,
        "reasoning": response,
        "raw_response": response,
        "error": "Could not parse response"
    }


def prepare_tone_batch_requests(evaluator, eval_datasets, example_ids, sentence_num: int, num_runs: int = 3, prompt_name: str = "base"):
    """Prepare batch requests for tone evaluation.
    
    Args:
        evaluator: MCQEvaluator instance
        eval_datasets: List of eval_dataset dicts (one per example)
        example_ids: List of example IDs
        sentence_num: Sentence number (4 or 6)
        num_runs: Number of runs per example (default 3)
        prompt_name: Prompt name to use
    
    Returns:
        List of BatchRequest objects (len(eval_datasets) × num_runs requests)
    """
    from src.prompts.tone_prompts import get_prompt, get_system_message
    
    batch_requests = []
    
    for example_idx, (eval_dataset, example_id) in enumerate(zip(eval_datasets, example_ids)):
        tone_data = eval_dataset.get("tone_data", {})
        if sentence_num not in tone_data:
            # Create error requests for missing data
            for run_idx in range(num_runs):
                request_id = f"{example_id}_run{run_idx}_s{sentence_num}_tone"
                batch_requests.append(BatchRequest(
                    request_id=request_id,
                    example_id=example_id,
                    run_idx=run_idx,
                    sentence_num=sentence_num,
                    prompt="",
                    audio_paths=[],
                    high_eq_option="option1"
                ))
            continue
        
        sentence_tone_data = tone_data[sentence_num]
        high_data = sentence_tone_data.get("high")
        low_data = sentence_tone_data.get("low")
        
        if not high_data or not low_data:
            # Create error requests for missing data
            for run_idx in range(num_runs):
                request_id = f"{example_id}_run{run_idx}_s{sentence_num}_tone"
                batch_requests.append(BatchRequest(
                    request_id=request_id,
                    example_id=example_id,
                    run_idx=run_idx,
                    sentence_num=sentence_num,
                    prompt="",
                    audio_paths=[],
                    high_eq_option="option1"
                ))
            continue
        
        tone_high = high_data["tone"]
        tone_low = low_data["tone"]
        audio_high_path = high_data["audio_path"]
        audio_low_path = low_data["audio_path"]
        
        # Create requests for each run (randomize order each time)
        for run_idx in range(num_runs):
            # Randomize order to prevent position bias using reusable function
            use_high_first = determine_option_order(example_id, sentence_num, run_idx, num_runs)
            
            if use_high_first:
                # Audio 1 = high, Audio 2 = low
                audio1_path = audio_high_path
                audio2_path = audio_low_path
                audio1_expected = "tone1"  # tone1 = high EQ
                audio2_expected = "tone2"  # tone2 = low EQ
            else:
                # Audio 1 = low, Audio 2 = high
                audio1_path = audio_low_path
                audio2_path = audio_high_path
                audio1_expected = "tone2"  # tone2 = low EQ
                audio2_expected = "tone1"  # tone1 = high EQ
            
            # Get prompt (for select_audio, only pass tone_high)
            if prompt_name == "select_audio":
                prompt = get_prompt(prompt_name, sentence_num, tone_high, tone_low="")
                # For select_audio, we're looking for the high EQ tone
                # expected_audio is which audio (audio1 or audio2) should match the tone
                if audio1_expected == "tone1":  # tone1 = high EQ
                    expected_audio = "audio1"
                else:  # audio2 is high EQ
                    expected_audio = "audio2"
            else:
                prompt = get_prompt(prompt_name, sentence_num, tone_high, tone_low)
                expected_audio = None  # Not used for base prompt
            
            # Create batch request
            request_id = f"{example_id}_run{run_idx}_s{sentence_num}_tone"
            request = BatchRequest(
                request_id=request_id,
                example_id=example_id,
                run_idx=run_idx,
                sentence_num=sentence_num,
                prompt=prompt,
                audio_paths=[audio1_path, audio2_path],  # Only 2 audio files for tone evaluation
                high_eq_option="option1"  # Not used for tone evaluation, but required by BatchRequest
            )
            # Store expected tones for later validation (for base prompt)
            request.audio1_expected_tone = audio1_expected
            request.audio2_expected_tone = audio2_expected
            # Store expected audio for select_audio prompt
            if prompt_name == "select_audio":
                request.expected_audio = expected_audio
            batch_requests.append(request)
    
    return batch_requests


def parse_select_audio_response(response: str) -> Dict[str, Any]:
    """Parse model response for select_audio tone evaluation.
    
    Expected format:
    {
      "selected_audio": "Audio [A]" or "Audio [B]"
    }
    
    Maps back to:
    - Audio [A] -> audio1
    - Audio [B] -> audio2
    
    Returns:
        Dict with "selected_audio" field ("audio1" or "audio2") or error
    """
    import json
    
    # Try to find JSON in response using balanced brace matching
    json_objects = []
    brace_count = 0
    start_idx = -1
    
    for i, char in enumerate(response):
        if char == '{':
            if brace_count == 0:
                start_idx = i
            brace_count += 1
        elif char == '}':
            brace_count -= 1
            if brace_count == 0 and start_idx >= 0:
                json_str = response[start_idx:i+1]
                try:
                    json_obj = json.loads(json_str)
                    json_objects.append(json_obj)
                except json.JSONDecodeError:
                    pass
                start_idx = -1
    
    # If no balanced JSON found, try regex fallback
    if not json_objects:
        json_patterns = [
            r'\{[^{}]*(?:"selected_audio"|"selected")[^{}]*\}',
        ]
        for pattern in json_patterns:
            matches = re.finditer(pattern, response, re.DOTALL)
            for match in matches:
                try:
                    json_obj = json.loads(match.group())
                    json_objects.append(json_obj)
                except json.JSONDecodeError:
                    continue
    
    # Process JSON objects (from last to first, most recent first)
    for json_obj in reversed(json_objects):
        selected_audio = None
        reasoning = json_obj.get("reasoning", "")
        
        # Try "selected_audio" field
        if "selected_audio" in json_obj:
            selected_audio = str(json_obj["selected_audio"]).strip()
        elif "selected" in json_obj:
            selected_audio = str(json_obj["selected"]).strip()
        
        # Normalize: Audio [A] or Audio A -> audio1, Audio [B] or Audio B -> audio2
        if selected_audio:
            selected_lower = selected_audio.lower().strip()
            # Remove brackets and whitespace
            selected_lower = re.sub(r'[\[\]]', '', selected_lower).strip()
            
            # Check for A (audio1)
            if "a" in selected_lower and "b" not in selected_lower:
                return {
                    "selected_audio": "audio1",
                    "reasoning": reasoning,
                    "raw_response": response
                }
            # Check for B (audio2)
            elif "b" in selected_lower:
                return {
                    "selected_audio": "audio2",
                    "reasoning": reasoning,
                    "raw_response": response
                }
    
    # Fallback: try to extract from reasoning text
    reasoning_text = response.lower()
    audio_patterns = [
        r'(?:audio|select|choose|pick)\s*[\[\(]?([ab])[\]\)]?',
        r'[\[\(]?([ab])[\]\)]?\s*(?:matches|is|corresponds?|belongs?|selected)',
    ]
    
    for pattern in audio_patterns:
        match = re.search(pattern, reasoning_text, re.IGNORECASE)
        if match:
            audio_label = match.group(1).lower()
            if audio_label == "a":
                return {
                    "selected_audio": "audio1",
                    "reasoning": response,
                    "raw_response": response
                }
            elif audio_label == "b":
                return {
                    "selected_audio": "audio2",
                    "reasoning": response,
                    "raw_response": response
                }
    
    # If parsing fails, return error
    return {
        "selected_audio": None,
        "reasoning": response,
        "raw_response": response,
        "error": "Could not parse response - no valid audio selection found"
    }


def process_select_audio_results(run_results: List[Dict[str, Any]], expected_audio: str) -> Dict[str, Any]:
    """Process select_audio evaluation results from multiple runs and determine majority vote.
    
    Args:
        run_results: List of results from 3 runs
        expected_audio: Expected audio that matches the tone ("audio1" or "audio2")
    
    Returns:
        Aggregated result with majority vote
    """
    # Count correct matches per run
    correct_counts = []
    individual_results = []
    
    for run_result in run_results:
        if run_result is None or "error" in run_result:
            individual_results.append({
                "correct": False,
                "error": run_result.get("error", "No result") if run_result else "Missing result",
                "raw_response": run_result.get("raw_response", "") if run_result else ""
            })
            correct_counts.append(False)
            continue
        
        selected_audio = run_result.get("selected_audio")
        is_correct = (selected_audio == expected_audio)
        
        individual_results.append({
            "selected_audio": selected_audio,
            "expected_audio": expected_audio,
            "correct": is_correct,
            "reasoning": run_result.get("reasoning", ""),
            "raw_response": run_result.get("raw_response", "")
        })
        correct_counts.append(is_correct)
    
    # Majority vote: if 2 or more runs are correct, final answer is correct
    correct_votes = sum(correct_counts)
    final_correct = correct_votes >= 2
    
    return {
        "correct": final_correct,
        "correct_votes": correct_votes,
        "total_runs": len(run_results),
        "individual_results": individual_results
    }


def process_select_audio_results_with_per_run_expected(run_results: List[Dict[str, Any]], expected_audios: List[str]) -> Dict[str, Any]:
    """Process select_audio evaluation results from multiple runs with per-run expected_audio.
    
    This version handles cases where expected_audio can differ across runs (due to randomization).
    
    Args:
        run_results: List of parsed results from each run
        expected_audios: List of expected audio for each run ("audio1" or "audio2")
    
    Returns:
        Dictionary with aggregated results including majority vote decision
    """
    if not run_results:
        return {
            "correct": False,
            "selected_audio": None,
            "expected_audio": expected_audios[0] if expected_audios else None,
            "correct_votes": 0,
            "total_runs": 0,
            "individual_results": []
        }
    
    # Count correct matches per run (each run has its own expected_audio)
    correct_counts = []
    individual_results = []
    
    for run_idx, run_result in enumerate(run_results):
        expected_audio = expected_audios[run_idx] if run_idx < len(expected_audios) else expected_audios[0]
        
        if run_result is None or "error" in run_result:
            individual_results.append({
                "run_idx": run_idx,
                "correct": False,
                "expected_audio": expected_audio,
                "error": run_result.get("error", "No result") if run_result else "Missing result",
                "raw_response": run_result.get("raw_response", "") if run_result else ""
            })
            correct_counts.append(False)
            continue
        
        selected_audio = run_result.get("selected_audio")
        is_correct = (selected_audio == expected_audio)
        
        individual_results.append({
            "run_idx": run_idx,
            "selected_audio": selected_audio,
            "expected_audio": expected_audio,
            "correct": is_correct,
            "reasoning": run_result.get("reasoning", ""),
            "raw_response": run_result.get("raw_response", "")
        })
        correct_counts.append(is_correct)
    
    # Majority vote: if 2 or more runs are correct, final answer is correct
    correct_votes = sum(correct_counts)
    final_correct = correct_votes >= 2
    
    return {
        "correct": final_correct,
        "correct_votes": correct_votes,
        "total_runs": len(run_results),
        "expected_audio": expected_audios,  # Store all expected_audios for debugging
        "individual_results": individual_results
    }


def process_tone_results(run_results: List[Dict[str, Any]], audio1_expected: str, audio2_expected: str) -> Dict[str, Any]:
    """Process tone evaluation results from multiple runs and determine majority vote.
    
    Args:
        run_results: List of results from 3 runs
        audio1_expected: Expected tone for audio1 ("tone1" or "tone2")
        audio2_expected: Expected tone for audio2 ("tone1" or "tone2")
    
    Returns:
        Aggregated result with majority vote
    """
    # Count correct matches per run
    correct_counts = []
    individual_results = []
    
    for run_result in run_results:
        if run_result is None or "error" in run_result:
            individual_results.append({
                "correct": False,
                "error": run_result.get("error", "No result") if run_result else "Missing result",
                "raw_response": run_result.get("raw_response", "") if run_result else ""
            })
            correct_counts.append(False)
            continue
        
        audio1_matched = run_result.get("audio1_matches")
        audio2_matched = run_result.get("audio2_matches")
        
        audio1_correct = (audio1_matched == audio1_expected)
        audio2_correct = (audio2_matched == audio2_expected)
        both_correct = audio1_correct and audio2_correct
        
        individual_results.append({
            "audio1_matches": audio1_matched,
            "audio2_matches": audio2_matched,
            "audio1_correct": audio1_correct,
            "audio2_correct": audio2_correct,
            "both_correct": both_correct,
            "reasoning": run_result.get("reasoning", ""),
            "raw_response": run_result.get("raw_response", "")
        })
        correct_counts.append(both_correct)
    
    # Majority vote: if 2 or more runs are correct, final answer is correct
    correct_votes = sum(correct_counts)
    final_correct = correct_votes >= 2
    
    return {
        "correct": final_correct,
        "correct_votes": correct_votes,
        "total_runs": len(run_results),
        "individual_results": individual_results
    }


def save_results_incremental(all_results_list: List[Dict], results_path: Path, dataset_name: str, model_name: str, prompt_name: str):
    """Save current results to file, recalculating statistics.
    
    Results are accumulated: each example contributes 2 results (sentence 4 and 6).
    Statistics count total correct out of total evaluated (not requiring both correct).
    """
    # Filter out errors
    valid_results = [r for r in all_results_list if "error" not in r and r.get("correct") is not None]
    
    # Count total evaluated and correct
    total_evaluated = len(valid_results)  # Each result is one sentence evaluation
    total_correct = sum(1 for r in valid_results if r.get("correct") is True)
    
    # Calculate accuracy
    accuracy = total_correct / total_evaluated if total_evaluated > 0 else 0.0
    
    # Count unique examples (each example has 2 results: sentence 4 and 6)
    unique_examples = len(set(r.get("dataset_id") for r in valid_results))
    
    results_summary = {
        "dataset_name": dataset_name,
        "model_name": model_name,
        "prompt_name": prompt_name,
        "total_examples": unique_examples,
        "total_evaluated": total_evaluated,  # Total sentence evaluations (2 per example)
        "total_correct": total_correct,
        "accuracy": accuracy,
        "results": all_results_list
    }
    
    save_json(results_summary, str(results_path))
    print(f"  💾 Results saved to: {results_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Qwen model for tone matching.")
    parser.add_argument(
        "--dataset-path",
        type=str,
        required=True,
        help="Path to Hugging Face dataset (local directory or Hub repo ID)"
    )
    parser.add_argument(
        "--from-hub",
        action="store_true",
        help="Load dataset from Hugging Face Hub (use repo ID in --dataset-path)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./evaluation_results",
        help="Output directory for evaluation results"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwen",
        help="Model to use for evaluation (e.g., 'qwen'). Only QwenAudioProvider is supported."
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="Qwen/Qwen2.5-Omni-3B",
        help="Specific model name/version to use (e.g., 'Qwen/Qwen2.5-Omni-3B')."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Maximum number of examples to evaluate (for testing)"
    )
    parser.add_argument(
        "--use-vllm",
        action="store_true",
        help="Use vLLM for inference (faster with batching)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=40,
        help="Number of examples per batch when using vLLM (default: 40)"
    )
    parser.add_argument(
        "--prompt-name",
        type=str,
        default="base",
        help="Name of the prompt to use from the prompt library (default: 'base')"
    )
    parser.add_argument(
        "--list-prompts",
        action="store_true",
        help="List all available prompts and exit"
    )
    parser.add_argument(
        "--filter-data",
        action="store_true",
        help="Filter dataset to only include examples with dataset_id in filtered_ids.txt"
    )
    parser.add_argument(
        "--filter-file",
        type=str,
        default="filtered_ids.txt",
        help="Path to file containing filtered dataset IDs (default: filtered_ids.txt)"
    )
    
    args = parser.parse_args()
    
    # Handle --list-prompts
    if args.list_prompts:
        from src.prompts.tone_prompts import list_available_prompts
        prompts = list_available_prompts()
        print("Available prompts:")
        for prompt in prompts:
            print(f"  - {prompt}")
        return
    
    # Load configuration
    import yaml
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    # Load dataset
    print("="*70)
    print("Loading Dataset")
    print("="*70)
    
    if args.from_hub:
        print(f"Loading from Hugging Face Hub: {args.dataset_path}")
        dataset = load_dataset(args.dataset_path)
        if hasattr(dataset, 'keys'):
            dataset = dataset[list(dataset.keys())[0]]
    else:
        print(f"Loading from local disk: {args.dataset_path}")
        dataset = load_from_disk(args.dataset_path)
    
    print(f"Dataset loaded: {len(dataset)} examples")
    
    # Filter dataset if --filter-data flag is set
    if args.filter_data:
        print(f"\nFiltering dataset using IDs from: {args.filter_file}")
        filtered_ids = load_filtered_ids(args.filter_file)
        print(f"Loaded {len(filtered_ids)} filtered dataset IDs")
        
        # Filter dataset to only include examples with dataset_id in filtered_ids
        original_size = len(dataset)
        dataset = dataset.filter(lambda example: example.get("dataset_id", "") in filtered_ids)
        filtered_size = len(dataset)
        
        print(f"Filtered dataset: {filtered_size}/{original_size} examples match filtered IDs")
        
        if filtered_size == 0:
            print("⚠ Warning: No examples match the filtered IDs. Exiting.")
            return
    
    # Initialize evaluator
    print(f"\nInitializing Evaluator with model: {args.model}")
    
    if args.model_name:
        if "audio_models" not in config:
            config["audio_models"] = {}
        if "providers" not in config["audio_models"]:
            config["audio_models"]["providers"] = {}
        if args.model not in config["audio_models"]["providers"]:
            config["audio_models"]["providers"][args.model] = {}
        config["audio_models"]["providers"][args.model]["model_name"] = args.model_name
        print(f"Using model name: {args.model_name}")
    
    if args.use_vllm:
        if "audio_models" not in config:
            config["audio_models"] = {}
        if "providers" not in config["audio_models"]:
            config["audio_models"]["providers"] = {}
        if args.model not in config["audio_models"]["providers"]:
            config["audio_models"]["providers"][args.model] = {}
        config["audio_models"]["providers"][args.model]["use_vllm"] = True
        config["audio_models"]["providers"][args.model]["require_vllm"] = True
        config["audio_models"]["providers"][args.model]["prompt_name"] = args.prompt_name
        print(f"Using vLLM for {args.model} inference")
    
    evaluator = MCQEvaluator(audio_model_provider=args.model, config=config)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine dataset name and model name for results file
    if args.from_hub:
        dataset_name = args.dataset_path.replace("/", "_").replace("-", "_")
    else:
        dataset_name = Path(args.dataset_path).name
    
    model_name = args.model_name if args.model_name else args.model
    if "/" in model_name:
        model_name_for_file = model_name.split("/")[-1].lower()
    else:
        model_name_for_file = model_name.lower()
    
    # Get prompt name for filename
    prompt_name_for_file = args.prompt_name
    
    # Create results filename
    results_filename = f"{dataset_name}_{model_name_for_file}_{prompt_name_for_file}_tone.json"
    results_path = output_dir / results_filename
    
    # Run evaluation
    print("\n" + "="*70)
    print("Running Tone Evaluation")
    print("="*70)
    
    max_examples = args.max_examples or len(dataset)
    all_results = []
    num_runs = 3
    batch_size = args.batch_size
    
    if args.use_vllm:
        # Process examples in batches with vLLM
        print(f"Processing examples in batches of {batch_size} with vLLM ({batch_size} examples × {num_runs} runs = {batch_size * num_runs} requests per batch)")
        
        # Group examples into batches
        example_batches = []
        current_batch = []
        for i in range(min(max_examples, len(dataset))):
            example = dataset[i]
            current_batch.append((i, example))
            if len(current_batch) >= batch_size:
                example_batches.append(current_batch)
                current_batch = []
        if current_batch:
            example_batches.append(current_batch)
        
        # Process each batch
        for batch_idx, example_batch in enumerate(example_batches):
            print(f"\n{'='*70}")
            print(f"Processing batch {batch_idx + 1}/{len(example_batches)} ({len(example_batch)} examples)")
            print(f"{'='*70}")
            
            batch_start_time = time.time()
            
            # Step 1: Convert all examples in batch
            eval_datasets = []
            example_ids = []
            examples_info = []
            
            for i, example in example_batch:
                if not isinstance(example, dict):
                    print(f"  ⚠ Skipping example {i+1}: not a dictionary")
                    continue
                
                example_id = example.get('dataset_id', f'example_{i+1}')
                example_ids.append(example_id)
                examples_info.append({
                    'index': i,
                    'example': example,
                    'example_id': example_id
                })
                print(f"  [{i+1}/{max_examples}] {example_id}: {example.get('eq_scale', 'N/A')} - {example.get('scenario_title', 'N/A')}")
                
                # Convert HF format to evaluation format
                eval_dataset = convert_hf_to_tone_eval_format(example)
                eval_datasets.append(eval_dataset)
            
            if not eval_datasets:
                print("  ⚠ No valid examples in this batch, skipping...")
                continue
            
            # Step 2: Prepare all sentence 4 requests
            print(f"\n  Preparing {len(eval_datasets) * num_runs} sentence 4 requests...")
            sentence_4_requests = prepare_tone_batch_requests(
                evaluator, eval_datasets, example_ids, sentence_num=4, num_runs=num_runs, prompt_name=args.prompt_name
            )
            
            # Step 3: Process all sentence 4 requests in one batch
            print(f"  Processing {len(sentence_4_requests)} sentence 4 requests with vLLM...")
            prompt_file = output_dir / "example_tone.txt"
            sentence_4_results = evaluator.audio_model.evaluate_tone_batch(
                sentence_4_requests,
                save_prompt_file=str(prompt_file),
                batch_info={"batch_idx": batch_idx + 1, "sentence_num": 4}
            )
            
            # Step 4: Parse sentence 4 results and organize by example
            print(f"  Parsing sentence 4 results...")
            example_run_results_4 = {}  # {example_id: [result_run0, result_run1, result_run2]}
            
            # Choose parser based on prompt type
            if args.prompt_name == "select_audio":
                parse_func = parse_select_audio_response
            else:
                parse_func = parse_tone_response
            
            for request, result in zip(sentence_4_requests, sentence_4_results):
                example_id = request.example_id
                run_idx = request.run_idx
                
                if example_id not in example_run_results_4:
                    example_run_results_4[example_id] = [None] * num_runs
                
                try:
                    parsed_result = parse_func(result.get("raw_response", ""))
                    example_run_results_4[example_id][run_idx] = parsed_result
                except Exception as e:
                    print(f"    ⚠ Error parsing sentence 4 result for {example_id} run {run_idx + 1}: {e}")
                    example_run_results_4[example_id][run_idx] = {"error": str(e)}
            
            # Step 5: Prepare all sentence 6 requests
            print(f"\n  Preparing {len(eval_datasets) * num_runs} sentence 6 requests...")
            sentence_6_requests = prepare_tone_batch_requests(
                evaluator, eval_datasets, example_ids, sentence_num=6, num_runs=num_runs, prompt_name=args.prompt_name
            )
            
            # Step 6: Process all sentence 6 requests in one batch
            print(f"  Processing {len(sentence_6_requests)} sentence 6 requests with vLLM...")
            sentence_6_results = evaluator.audio_model.evaluate_tone_batch(
                sentence_6_requests,
                save_prompt_file=str(prompt_file),
                batch_info={"batch_idx": batch_idx + 1, "sentence_num": 6}
            )
            
            # Step 7: Parse sentence 6 results and organize by example
            print(f"  Parsing sentence 6 results...")
            example_run_results_6 = {}  # {example_id: [result_run0, result_run1, result_run2]}
            
            for request, result in zip(sentence_6_requests, sentence_6_results):
                example_id = request.example_id
                run_idx = request.run_idx
                
                if example_id not in example_run_results_6:
                    example_run_results_6[example_id] = [None] * num_runs
                
                try:
                    parsed_result = parse_func(result.get("raw_response", ""))
                    example_run_results_6[example_id][run_idx] = parsed_result
                except Exception as e:
                    print(f"    ⚠ Error parsing sentence 6 result for {example_id} run {run_idx + 1}: {e}")
                    example_run_results_6[example_id][run_idx] = {"error": str(e)}
            
            # Step 8: Process results for each example in the batch (with majority vote)
            # Accumulate sentence 4 and 6 results together (not separated)
            print(f"\n  Processing results for {len(example_batch)} examples (majority vote from {num_runs} runs)...")
            for info in examples_info:
                example_id = info['example_id']
                example = info['example']
                
                run_results_4 = example_run_results_4.get(example_id, [None] * num_runs)
                run_results_6 = example_run_results_6.get(example_id, [None] * num_runs)
                
                # Process with majority vote (different functions for different prompt types)
                if args.prompt_name == "select_audio":
                    # For select_audio, get expected_audio from each run's request
                    # Since expected_audio can differ across runs, we need to get it from each run
                    expected_audios_s4 = []
                    expected_audios_s6 = []
                    for run_idx in range(num_runs):
                        s4_request = next((r for r in sentence_4_requests if r.example_id == example_id and r.run_idx == run_idx), None)
                        s6_request = next((r for r in sentence_6_requests if r.example_id == example_id and r.run_idx == run_idx), None)
                        
                        if s4_request and hasattr(s4_request, 'expected_audio'):
                            expected_audios_s4.append(s4_request.expected_audio)
                        else:
                            expected_audios_s4.append("audio1")  # Default fallback
                        
                        if s6_request and hasattr(s6_request, 'expected_audio'):
                            expected_audios_s6.append(s6_request.expected_audio)
                        else:
                            expected_audios_s6.append("audio1")  # Default fallback
                    
                    # Process with per-run expected_audio
                    result_4 = process_select_audio_results_with_per_run_expected(run_results_4, expected_audios_s4)
                    result_6 = process_select_audio_results_with_per_run_expected(run_results_6, expected_audios_s6)
                else:
                    # For base prompt, get expected tones from first request (they're the same for all runs)
                    s4_request = next((r for r in sentence_4_requests if r.example_id == example_id), None)
                    s6_request = next((r for r in sentence_6_requests if r.example_id == example_id), None)
                    
                    if s4_request and hasattr(s4_request, 'audio1_expected_tone'):
                        audio1_expected_s4 = s4_request.audio1_expected_tone
                        audio2_expected_s4 = s4_request.audio2_expected_tone
                    else:
                        audio1_expected_s4 = "tone1"
                        audio2_expected_s4 = "tone2"
                    
                    if s6_request and hasattr(s6_request, 'audio1_expected_tone'):
                        audio1_expected_s6 = s6_request.audio1_expected_tone
                        audio2_expected_s6 = s6_request.audio2_expected_tone
                    else:
                        audio1_expected_s6 = "tone1"
                        audio2_expected_s6 = "tone2"
                    
                    result_4 = process_tone_results(run_results_4, audio1_expected_s4, audio2_expected_s4)
                    result_6 = process_tone_results(run_results_6, audio1_expected_s6, audio2_expected_s6)
                
                # Store results with sentence number for accumulation
                # Add both sentence 4 and 6 results to the list
                all_results.append({
                    "dataset_id": example_id,
                    "eq_scale": example.get('eq_scale', 'N/A'),
                    "scenario_title": example.get('scenario_title', 'N/A'),
                    "sentence_number": 4,
                    "correct": result_4.get("correct", False),
                    "individual_results": result_4.get("individual_results", [])
                })
                
                all_results.append({
                    "dataset_id": example_id,
                    "eq_scale": example.get('eq_scale', 'N/A'),
                    "scenario_title": example.get('scenario_title', 'N/A'),
                    "sentence_number": 6,
                    "correct": result_6.get("correct", False),
                    "individual_results": result_6.get("individual_results", [])
                })
                
                # Print result
                s4_status = "✓" if result_4.get("correct") else "✗"
                s6_status = "✓" if result_6.get("correct") else "✗"
                print(f"  {example_id}: S4={s4_status}, S6={s6_status}")
            
            batch_end_time = time.time()
            batch_time = batch_end_time - batch_start_time
            print(f"\n  ✓ Batch {batch_idx + 1} completed in {batch_time:.2f} seconds")
            
            # Save results incrementally
            save_results_incremental(all_results, results_path, dataset_name, model_name, args.prompt_name)
    
    else:
        # Non-vLLM processing (one by one with threading) - not implemented yet
        print("Non-vLLM processing not yet implemented. Please use --use-vllm")
        return
    
    # Print final summary
    print("\n" + "="*70)
    print("EVALUATION SUMMARY")
    print("="*70)
    print(f"Dataset: {dataset_name}")
    print(f"Model: {model_name}")
    print(f"Prompt: {args.prompt_name}")
    
    # Filter valid results (each example contributes 2 results: sentence 4 and 6)
    valid_results = [r for r in all_results if "error" not in r and r.get("correct") is not None]
    unique_examples = len(set(r.get("dataset_id") for r in valid_results))
    
    total_evaluated = len(valid_results)  # Total sentence evaluations (2 per example)
    total_correct = sum(1 for r in valid_results if r.get("correct") is True)
    accuracy = total_correct / total_evaluated if total_evaluated > 0 else 0.0
    
    print(f"Total examples: {unique_examples}")
    print(f"Total evaluated: {total_evaluated} (sentence evaluations: 2 per example)")
    print(f"Total correct: {total_correct}")
    print(f"Accuracy: {accuracy*100:.1f}% ({total_correct}/{total_evaluated})")
    
    print(f"\nResults saved to: {results_path}")
    print("="*70)


if __name__ == "__main__":
    main()
