"""Evaluation processing helpers: HF format conversion, audio preprocessing, batch request preparation."""
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from src.evaluation.batch_processor import BatchRequest
from src.models.audio_models import QwenAudioProvider


@dataclass
class TextBatchRequest:
    """A single text-only evaluation request (no audio)."""
    example_id: str
    run_idx: int
    sentence_num: int
    prompt: str
    high_eq_option: str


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
        return (base_hash == 0)
    elif run_idx == 1:
        return (base_hash != 0)
    else:
        run_hash = hash(f"{example_id}_s{sentence_num}_run{run_idx}") % 2
        return (run_hash == 0)


def convert_hf_to_eval_format(hf_example: dict) -> dict:
    """Convert Hugging Face dataset example to evaluation format."""
    conversation = []
    audio_files = []

    def extract_audio_data(audio_item):
        """Extract audio array from various HF dataset formats."""
        if audio_item is None:
            return None
        import numpy as np
        if isinstance(audio_item, (np.ndarray, list, tuple)):
            return np.array(audio_item) if not isinstance(audio_item, np.ndarray) else audio_item
        if hasattr(audio_item, 'array'):
            return audio_item['array']
        if hasattr(audio_item, 'get') and 'array' in audio_item:
            return audio_item['array']
        if isinstance(audio_item, dict) and 'array' in audio_item:
            return audio_item['array']
        if isinstance(audio_item, str):
            return audio_item
        return audio_item

    for conv_item in hf_example["conversation"]:
        conversation.append({
            "sentence_number": conv_item["sentence_number"],
            "speaker": conv_item["speaker"],
            "text": conv_item["text"],
            "tone_high": conv_item.get("tone_high", ""),
            "tone_low": conv_item.get("tone_low", ""),
        })

        audio_high = conv_item.get("audio_high")
        if audio_high:
            if isinstance(audio_high, bytes):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                    tmp.write(audio_high)
                    audio_path = tmp.name
            elif isinstance(audio_high, dict) and "array" in audio_high:
                import soundfile as sf
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    sf.write(tmp.name, audio_high["array"], audio_high.get("sampling_rate", 16000))
                    audio_path = tmp.name
            else:
                audio_path = str(audio_high)
            audio_files.append({
                "sentence_number": conv_item["sentence_number"],
                "speaker": conv_item["speaker"],
                "text": conv_item["text"],
                "eq_level": "high",
                "audio_path": audio_path
            })

        audio_low = conv_item.get("audio_low")
        if audio_low:
            if isinstance(audio_low, bytes):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                    tmp.write(audio_low)
                    audio_path = tmp.name
            elif isinstance(audio_low, dict) and "array" in audio_low:
                import soundfile as sf
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    sf.write(tmp.name, audio_low["array"], audio_low.get("sampling_rate", 16000))
                    audio_path = tmp.name
            else:
                audio_path = str(audio_low)
            audio_files.append({
                "sentence_number": conv_item["sentence_number"],
                "speaker": conv_item["speaker"],
                "text": conv_item["text"],
                "eq_level": "low",
                "audio_path": audio_path
            })

    scenario = {
        "title": hf_example.get("scenario_title", ""),
        "context": hf_example.get("scenario_context", ""),
        "description": hf_example.get("scenario_description", ""),
        "speaker1_name": hf_example.get("speaker1_name", ""),
        "speaker1_role": hf_example.get("speaker1_role", ""),
        "speaker1_gender": hf_example.get("speaker1_gender", ""),
        "speaker1_persona": hf_example.get("speaker1_persona", ""),
        "speaker1_voice": hf_example.get("speaker1_voice", ""),
        "speaker2_name": hf_example.get("speaker2_name", ""),
        "speaker2_role": hf_example.get("speaker2_role", ""),
        "speaker2_gender": hf_example.get("speaker2_gender", ""),
        "speaker2_persona_high": hf_example.get("speaker2_persona_high", ""),
        "speaker2_persona_low": hf_example.get("speaker2_persona_low", ""),
        "speaker2_voice": hf_example.get("speaker2_voice", "")
    }

    return {
        "scenario": scenario,
        "conversation": conversation,
        "audio_files": audio_files,
        "eq_scale": hf_example.get("eq_scale", ""),
        "dataset_id": hf_example.get("dataset_id", "")
    }


def preprocess_audio_files(evaluator: Any, eval_dataset: Dict[str, Any]) -> None:
    """Preprocess all audio files for an example to cache temp files (optimization #2).

    This ensures all audio files are loaded and validated before evaluation,
    reducing I/O overhead during parallel runs.

    Args:
        evaluator: MCQEvaluator instance (with audio_model)
        eval_dataset: Converted evaluation dataset with audio_files
    """
    # Only Qwen exposes the internal `_load_audio` cache; other providers no-op.
    audio_model = getattr(evaluator, "audio_model", None)
    if audio_model is None or not hasattr(audio_model, "_load_audio"):
        return
    for audio_file in eval_dataset.get("audio_files", []):
        audio_path = audio_file.get("audio_path")
        if audio_path:
            try:
                audio_model._load_audio(audio_path)
            except Exception:
                pass


def prepare_sentence_4_batch_requests(evaluator: Any, eval_datasets: List[Dict], example_ids: List[str], num_runs: int = 3) -> List[BatchRequest]:
    """Prepare batch requests for sentence 4 evaluation across multiple examples.

    Args:
        evaluator: MCQEvaluator instance
        eval_datasets: List of eval_dataset dicts (one per example)
        example_ids: List of example IDs
        num_runs: Number of runs per example (default 3)

    Returns:
        List of BatchRequest objects (5 examples × 3 runs = 15 requests)
    """
    batch_requests = []
    for example_idx, (eval_dataset, example_id) in enumerate(zip(eval_datasets, example_ids)):
        scenario = eval_dataset["scenario"]
        audio_files = eval_dataset["audio_files"]
        sentences_1_3 = sorted([f for f in audio_files if f["sentence_number"] in [1, 2, 3]], key=lambda x: x["sentence_number"])
        sentence_4_high = next((f for f in audio_files if f["sentence_number"] == 4 and f["eq_level"] == "high"), None)
        sentence_4_low = next((f for f in audio_files if f["sentence_number"] == 4 and f["eq_level"] == "low"), None)

        if not all([sentences_1_3, sentence_4_high, sentence_4_low]):
            for run_idx in range(num_runs):
                request_id = f"{example_id}_run{run_idx}_s4"
                batch_requests.append(BatchRequest(
                    request_id=request_id,
                    example_id=example_id,
                    run_idx=run_idx,
                    sentence_num=4,
                    prompt="",
                    audio_paths=[],
                    high_eq_option="option1"
                ))
            continue

        high_audio = sentence_4_high["audio_path"]
        low_audio = sentence_4_low["audio_path"]
        for run_idx in range(num_runs):
            use_option1 = determine_option_order(example_id, 4, run_idx, num_runs)
            if use_option1:
                option_order = [high_audio, low_audio]
                high_is_option = "option1"
            else:
                option_order = [low_audio, high_audio]
                high_is_option = "option2"
            context_audio_inputs = [f["audio_path"] for f in sentences_1_3]
            audio_inputs = context_audio_inputs + option_order
            prompt = evaluator._create_prompt(scenario, sentence_num=4, previous_conversation_text=None)
            request_id = f"{example_id}_run{run_idx}_s4"
            batch_requests.append(BatchRequest(
                request_id=request_id,
                example_id=example_id,
                run_idx=run_idx,
                sentence_num=4,
                prompt=prompt,
                audio_paths=audio_inputs,
                high_eq_option=high_is_option
            ))
    return batch_requests


def prepare_sentence_6_batch_requests(
    evaluator: Any,
    eval_datasets: List[Dict],
    example_ids: List[str],
    selected_4_per_example: List[List[str]],
    num_runs: int = 3,
) -> List[BatchRequest]:
    """Prepare batch requests for sentence 6 evaluation across multiple examples.

    Args:
        evaluator: MCQEvaluator instance
        eval_datasets: List of eval_dataset dicts (one per example)
        example_ids: List of example IDs
        selected_4_per_example: List of lists, each containing selected_4 for each run of that example
        num_runs: Number of runs per example (default 3)

    Returns:
        List of BatchRequest objects (5 examples × 3 runs = 15 requests)
    """
    batch_requests = []
    for example_idx, (eval_dataset, example_id, selected_4_runs) in enumerate(zip(eval_datasets, example_ids, selected_4_per_example)):
        scenario = eval_dataset["scenario"]
        conversation = eval_dataset["conversation"]
        audio_files = eval_dataset["audio_files"]
        sentence_5 = next((f for f in audio_files if f["sentence_number"] == 5), None)
        sentence_6_high = next((f for f in audio_files if f["sentence_number"] == 6 and f["eq_level"] == "high"), None)
        sentence_6_low = next((f for f in audio_files if f["sentence_number"] == 6 and f["eq_level"] == "low"), None)

        if not all([sentence_5, sentence_6_high, sentence_6_low]):
            for run_idx in range(num_runs):
                request_id = f"{example_id}_run{run_idx}_s6"
                batch_requests.append(BatchRequest(
                    request_id=request_id,
                    example_id=example_id,
                    run_idx=run_idx,
                    sentence_num=6,
                    prompt="",
                    audio_paths=[],
                    high_eq_option="option1"
                ))
            continue

        high_audio = sentence_6_high["audio_path"]
        low_audio = sentence_6_low["audio_path"]
        for run_idx in range(num_runs):
            selected_4_run = selected_4_runs[run_idx] if run_idx < len(selected_4_runs) else "high"
            use_option1 = determine_option_order(example_id, 6, run_idx, num_runs)
            if use_option1:
                option_order = [high_audio, low_audio]
                high_is_option = "option1"
            else:
                option_order = [low_audio, high_audio]
                high_is_option = "option2"
            audio_inputs = [sentence_5["audio_path"]] + option_order
            from src.models.audio_models import is_on_device_audio_model
            is_audio_native = is_on_device_audio_model(evaluator.audio_model)
            conversation_text = None if is_audio_native else evaluator._build_conversation_text(conversation, selected_4_run)
            prompt = evaluator._create_prompt(scenario, sentence_num=6, previous_conversation_text=conversation_text)
            request_id = f"{example_id}_run{run_idx}_s6"
            # For multiturn-factor: S6 uses shortened context (no S4 history)
            eval_config = getattr(evaluator, "evaluator_config", {}) or evaluator.config.get("evaluator_config", {})
            use_s6_shortened = eval_config.get("s6_context_mode") == "shortened"
            batch_requests.append(BatchRequest(
                request_id=request_id,
                example_id=example_id,
                run_idx=run_idx,
                sentence_num=6,
                prompt=prompt,
                audio_paths=audio_inputs,
                high_eq_option=high_is_option,
                use_s6_shortened=use_s6_shortened,
            ))
    return batch_requests


def prepare_sentence_6_multiturn_factor_batch_requests(
    evaluator: Any,
    eval_datasets: List[Dict],
    example_ids: List[str],
) -> List[BatchRequest]:
    """Prepare batch requests for multiturn-factor S6 evaluation.

    Multiturn-factor only evaluates S6: 7 audio inputs (S1, S2, S3, correct S4, S5, S6_high, S6_low).
    1 run per example. Uses 001-style paralinguistic prompt.

    Args:
        evaluator: MCQEvaluator instance
        eval_datasets: List of eval_dataset dicts (one per example)
        example_ids: List of example IDs

    Returns:
        List of BatchRequest objects (1 per example)
    """
    batch_requests = []
    for eval_dataset, example_id in zip(eval_datasets, example_ids):
        scenario = eval_dataset["scenario"]
        audio_files = eval_dataset["audio_files"]
        sentences_1_3 = sorted([f for f in audio_files if f["sentence_number"] in [1, 2, 3]], key=lambda x: x["sentence_number"])
        sentence_4_high = next((f for f in audio_files if f["sentence_number"] == 4 and f["eq_level"] == "high"), None)
        sentence_5 = next((f for f in audio_files if f["sentence_number"] == 5), None)
        sentence_6_high = next((f for f in audio_files if f["sentence_number"] == 6 and f["eq_level"] == "high"), None)
        sentence_6_low = next((f for f in audio_files if f["sentence_number"] == 6 and f["eq_level"] == "low"), None)

        if not all([sentences_1_3, sentence_4_high, sentence_5, sentence_6_high, sentence_6_low]):
            batch_requests.append(BatchRequest(
                request_id=f"{example_id}_s6_mtf",
                example_id=example_id,
                run_idx=0,
                sentence_num=6,
                prompt="",
                audio_paths=[],
                high_eq_option="option1",
                use_s6_multiturn_factor=True,
            ))
            continue

        high_audio = sentence_6_high["audio_path"]
        low_audio = sentence_6_low["audio_path"]
        use_option1 = determine_option_order(example_id, 6, 0, 1)
        if use_option1:
            option_order = [high_audio, low_audio]
            high_is_option = "option1"
        else:
            option_order = [low_audio, high_audio]
            high_is_option = "option2"

        # Context: S1, S2, S3, correct S4 (high EQ), S5. Options: S6_high, S6_low
        context_audio_inputs = [f["audio_path"] for f in sentences_1_3]
        context_audio_inputs.append(sentence_4_high["audio_path"])  # Correct S4
        context_audio_inputs.append(sentence_5["audio_path"])  # S5
        audio_inputs = context_audio_inputs + option_order

        # Build prompt with context/situation for 001-style (audio model will use get_prompt with use_s6_multiturn_factor)
        prompt = f"""Context: {scenario.get('context', '')}
Situation: {scenario.get('description', '')}
"""
        batch_requests.append(BatchRequest(
            request_id=f"{example_id}_s6_mtf",
            example_id=example_id,
            run_idx=0,
            sentence_num=6,
            prompt=prompt,
            audio_paths=audio_inputs,
            high_eq_option=high_is_option,
            use_s6_multiturn_factor=True,
        ))
    return batch_requests


def prepare_sentence_4_text_batch_requests(
    evaluator: Any,
    eval_datasets: List[Dict],
    example_ids: List[str],
    num_runs: int = 3,
) -> List[TextBatchRequest]:
    """Prepare text-only S4 batch requests (transcript + tone, no audio). Same structure as MCQ S4."""
    requests = []
    for eval_dataset, example_id in zip(eval_datasets, example_ids):
        for run_idx in range(num_runs):
            out = evaluator._create_text_prompt_sentence4(eval_dataset, example_id, run_idx, num_runs)
            if out is None:
                continue
            prompt, high_eq_option = out
            requests.append(TextBatchRequest(
                example_id=example_id,
                run_idx=run_idx,
                sentence_num=4,
                prompt=prompt,
                high_eq_option=high_eq_option,
            ))
    return requests


def prepare_sentence_6_text_batch_requests(
    evaluator: Any,
    eval_datasets: List[Dict],
    example_ids: List[str],
    selected_4_per_example: List[List[str]],
    num_runs: int = 3,
) -> List[TextBatchRequest]:
    """Prepare text-only S6 batch requests (transcript + tone, no audio). Same structure as MCQ S6."""
    requests = []
    for eval_dataset, example_id, selected_4_runs in zip(eval_datasets, example_ids, selected_4_per_example):
        for run_idx in range(num_runs):
            selected_4 = selected_4_runs[run_idx] if run_idx < len(selected_4_runs) else "high"
            out = evaluator._create_text_prompt_sentence6(
                eval_dataset, selected_4, example_id, run_idx, num_runs
            )
            if out is None:
                continue
            prompt, high_eq_option = out
            requests.append(TextBatchRequest(
                example_id=example_id,
                run_idx=run_idx,
                sentence_num=6,
                prompt=prompt,
                high_eq_option=high_eq_option,
            ))
    return requests


def eval_dataset_has_complete_text(eval_dataset: Dict[str, Any]) -> bool:
    """Return True if the eval_dataset has conversation with tone_high/tone_low for S4 and S6."""
    conversation = eval_dataset.get("conversation", [])
    s4 = next((s for s in conversation if s.get("sentence_number") == 4), None)
    s6 = next((s for s in conversation if s.get("sentence_number") == 6), None)
    if not s4 or not s6:
        return False
    return bool(s4.get("tone_high") or s4.get("tone_low")) and bool(s6.get("tone_high") or s6.get("tone_low"))


def eval_dataset_has_complete_emotion_features(example_id: str, emotion_lookup: Dict) -> bool:
    """Return True if emotion_lookup has all required keys for this example_id.

    Required keys: (example_id, "1"), ("2"), ("3"), ("4_high"), ("4_low"), ("5"), ("6_high"), ("6_low").
    """
    required = ["1", "2", "3", "4_high", "4_low", "5", "6_high", "6_low"]
    for sentence_key in required:
        if (example_id, sentence_key) not in emotion_lookup:
            return False
    return True


def eval_dataset_has_complete_audio(eval_dataset: Dict[str, Any]) -> bool:
    """Return True if the eval_dataset has all audio required for sentence 4 and 6 evaluation."""
    audio_files = eval_dataset.get("audio_files", [])
    sentences_1_3 = [f for f in audio_files if f.get("sentence_number") in (1, 2, 3)]
    sentence_4_high = next((f for f in audio_files if f.get("sentence_number") == 4 and f.get("eq_level") == "high"), None)
    sentence_4_low = next((f for f in audio_files if f.get("sentence_number") == 4 and f.get("eq_level") == "low"), None)
    sentence_5 = next((f for f in audio_files if f.get("sentence_number") == 5), None)
    sentence_6_high = next((f for f in audio_files if f.get("sentence_number") == 6 and f.get("eq_level") == "high"), None)
    sentence_6_low = next((f for f in audio_files if f.get("sentence_number") == 6 and f.get("eq_level") == "low"), None)
    return (
        len(sentences_1_3) == 3
        and sentence_4_high is not None
        and sentence_4_low is not None
        and sentence_5 is not None
        and sentence_6_high is not None
        and sentence_6_low is not None
    )


def run_single_evaluation(evaluator: Any, eval_dataset: Dict[str, Any], run_idx: int, num_runs: int, batch_processor: Any = None, example_id: str = "") -> tuple:
    """Run a single evaluation run (sentence 4 + sentence 6). Returns (run_idx, result_4, result_6)."""
    print(f"    Run {run_idx + 1}/{num_runs}:")
    print(f"      [Run {run_idx + 1}] Evaluating sentence 4...")
    if batch_processor:
        result_4 = evaluate_sentence_4_batched(evaluator, eval_dataset, batch_processor, example_id, run_idx, num_runs)
    else:
        result_4 = evaluator.evaluate_sentence_4(eval_dataset)
    if "error" in result_4:
        print(f"      [Run {run_idx + 1}] ⚠ Sentence 4 run error: {result_4.get('error')}")
        result_6 = {"error": "Sentence 4 evaluation failed; sentence 6 skipped"}
        return (run_idx, result_4, result_6)
    selected_4_run = "high" if result_4.get("correct") else "low"
    print(f"      [Run {run_idx + 1}] Evaluating sentence 6...")
    if batch_processor:
        result_6 = evaluate_sentence_6_batched(evaluator, eval_dataset, selected_4_run, batch_processor, example_id, run_idx, num_runs)
    else:
        result_6 = evaluator.evaluate_sentence_6(eval_dataset, selected_sentence_4=selected_4_run)
    if "error" in result_6:
        print(f"      [Run {run_idx + 1}] ⚠ Sentence 6 run error: {result_6.get('error')}")
    return (run_idx, result_4, result_6)


def evaluate_sentence_4_batched(
    evaluator: Any,
    eval_dataset: Dict[str, Any],
    batch_processor: Any,
    example_id: str,
    run_idx: int,
    num_runs: int = 3,
    submit_only: bool = False,
) -> Any:
    """Evaluate sentence 4 using batch processor."""
    scenario = eval_dataset["scenario"]
    audio_files = eval_dataset["audio_files"]
    sentences_1_3 = sorted([f for f in audio_files if f["sentence_number"] in [1, 2, 3]], key=lambda x: x["sentence_number"])
    sentence_4_high = next((f for f in audio_files if f["sentence_number"] == 4 and f["eq_level"] == "high"), None)
    sentence_4_low = next((f for f in audio_files if f["sentence_number"] == 4 and f["eq_level"] == "low"), None)
    if not all([sentences_1_3, sentence_4_high, sentence_4_low]):
        return {"error": "Missing required audio files", "correct": None} if not submit_only else None
    high_audio = sentence_4_high["audio_path"]
    low_audio = sentence_4_low["audio_path"]
    use_option1 = determine_option_order(example_id, 4, run_idx, num_runs)
    if use_option1:
        option_order = [high_audio, low_audio]
        high_is_option = "option1"
    else:
        option_order = [low_audio, high_audio]
        high_is_option = "option2"
    context_audio_inputs = [f["audio_path"] for f in sentences_1_3]
    audio_inputs = context_audio_inputs + option_order
    prompt = evaluator._create_prompt(scenario, sentence_num=4, previous_conversation_text=None)
    request = BatchRequest(
        request_id=f"{example_id}_run{run_idx}_s4",
        example_id=example_id,
        run_idx=run_idx,
        sentence_num=4,
        prompt=prompt,
        audio_paths=audio_inputs,
        high_eq_option=high_is_option
    )
    request = batch_processor.submit_request(request)
    if submit_only:
        return request
    decision = batch_processor.wait_for_result(request)
    return evaluator._parse_decision_from_dict(decision, sentence_num=4, method="audio-model", high_eq_option=high_is_option)


def evaluate_sentence_6_batched(
    evaluator: Any,
    eval_dataset: Dict[str, Any],
    selected_sentence_4: str,
    batch_processor: Any,
    example_id: str,
    run_idx: int,
    num_runs: int = 3,
    submit_only: bool = False,
) -> Any:
    """Evaluate sentence 6 using batch processor."""
    scenario = eval_dataset["scenario"]
    conversation = eval_dataset["conversation"]
    audio_files = eval_dataset["audio_files"]
    sentence_5 = next((f for f in audio_files if f["sentence_number"] == 5), None)
    sentence_6_high = next((f for f in audio_files if f["sentence_number"] == 6 and f["eq_level"] == "high"), None)
    sentence_6_low = next((f for f in audio_files if f["sentence_number"] == 6 and f["eq_level"] == "low"), None)
    if not all([sentence_5, sentence_6_high, sentence_6_low]):
        return {"error": "Missing required audio files", "correct": None} if not submit_only else None
    high_audio = sentence_6_high["audio_path"]
    low_audio = sentence_6_low["audio_path"]
    use_option1 = determine_option_order(example_id, 6, run_idx, num_runs)
    if use_option1:
        option_order = [high_audio, low_audio]
        high_is_option = "option1"
    else:
        option_order = [low_audio, high_audio]
        high_is_option = "option2"
    audio_inputs = [sentence_5["audio_path"]] + option_order
    from src.models.audio_models import is_on_device_audio_model
    is_audio_native = is_on_device_audio_model(evaluator.audio_model)
    conversation_text = None if is_audio_native else evaluator._build_conversation_text(conversation, selected_sentence_4)
    prompt = evaluator._create_prompt(scenario, sentence_num=6, previous_conversation_text=conversation_text)
    request = BatchRequest(
        request_id=f"{example_id}_run{run_idx}_s6",
        example_id=example_id,
        run_idx=run_idx,
        sentence_num=6,
        prompt=prompt,
        audio_paths=audio_inputs,
        high_eq_option=high_is_option
    )
    request = batch_processor.submit_request(request)
    if submit_only:
        return request
    decision = batch_processor.wait_for_result(request)
    return evaluator._parse_decision_from_dict(decision, sentence_num=6, method="audio-model", high_eq_option=high_is_option)


def process_example_results(
    example: Dict[str, Any],
    example_idx: int,
    run_results_4: List[Any],
    run_results_6: List[Any],
    example_start_time: float,
) -> Dict[str, Any]:
    """Process and aggregate results for a single example. Returns example_result dict."""
    valid_4 = [r for r in run_results_4 if r is not None and "error" not in r]
    correct_votes_4 = sum(1 for r in valid_4 if r.get("correct") is True)
    wrong_votes_4 = sum(1 for r in valid_4 if r.get("correct") is False)
    if len(valid_4) == 0:
        correct_4 = None
        selected_4_eq = None
    else:
        correct_4 = correct_votes_4 > wrong_votes_4 if correct_votes_4 != wrong_votes_4 else False
        selected_4_eq = "high" if correct_4 else "low"
    valid_6 = [r for r in run_results_6 if r is not None and "error" not in r]
    correct_votes_6 = sum(1 for r in valid_6 if r.get("correct") is True)
    wrong_votes_6 = sum(1 for r in valid_6 if r.get("correct") is False)
    if len(valid_6) == 0:
        correct_6 = None
        selected_6_eq = None
    else:
        correct_6 = correct_votes_6 > wrong_votes_6 if correct_votes_6 != wrong_votes_6 else False
        selected_6_eq = "high" if correct_6 else "low"
    total_correct = sum(1 for x in [correct_4, correct_6] if x is True)
    total_questions = sum(1 for x in [correct_4, correct_6] if x is not None)
    sample_level_correct = (correct_4 is True and correct_6 is True)
    example_end_time = time.time()
    evaluation_time = example_end_time - example_start_time
    example_result = {
        "dataset_id": example.get("dataset_id", f"example_{example_idx+1}"),
        "eq_scale": example.get("eq_scale", ""),
        "scenario_title": example.get("scenario_title", ""),
        "evaluation_time_seconds": round(evaluation_time, 2),
        "sentence_4": {
            "correct": correct_4,
            "selected_eq_level": selected_4_eq,
            "vote_breakdown": {"correct_votes": correct_votes_4, "wrong_votes": wrong_votes_4, "total_runs": len(run_results_4)},
            "individual_results": run_results_4,
            "error": None if len(valid_4) > 0 else "All runs failed",
        },
        "sentence_6": {
            "correct": correct_6,
            "selected_eq_level": selected_6_eq,
            "vote_breakdown": {"correct_votes": correct_votes_6, "wrong_votes": wrong_votes_6, "total_runs": len(run_results_6)},
            "individual_results": run_results_6,
            "error": None if len(valid_6) > 0 else "All runs failed",
        },
        "sample_level": {"correct": sample_level_correct},
        "overall": {
            "correct": total_correct,
            "total": total_questions,
            "accuracy": total_correct / total_questions if total_questions > 0 else 0.0
        }
    }
    s4_status = "✓" if correct_4 else ("✗" if correct_4 is False else "?")
    s6_status = "✓" if correct_6 else ("✗" if correct_6 is False else "?")
    print(f"    Sentence 4: {s4_status}")
    print(f"    Sentence 6: {s6_status}")
    print(f"    Accuracy: {example_result['overall']['accuracy']*100:.1f}%")
    print(f"    Evaluation time: {evaluation_time:.2f} seconds")
    return example_result


def process_example_results_multiturn_factor(
    example: Dict[str, Any],
    example_idx: int,
    run_results_6: List[Any],
    example_start_time: float,
) -> Dict[str, Any]:
    """Process results for multiturn-factor evaluator (S6 only, 1 run per example)."""
    valid_6 = [r for r in run_results_6 if r is not None and "error" not in r]
    if len(valid_6) == 0:
        correct_6 = None
        selected_6_eq = None
    else:
        result_6 = valid_6[0]  # Single run
        correct_6 = result_6.get("correct")
        selected_6_eq = "high" if correct_6 else "low"
    total_correct = 1 if correct_6 is True else 0
    total_questions = 1 if correct_6 is not None else 0
    example_end_time = time.time()
    evaluation_time = example_end_time - example_start_time
    example_result = {
        "dataset_id": example.get("dataset_id", f"example_{example_idx+1}"),
        "eq_scale": example.get("eq_scale", ""),
        "scenario_title": example.get("scenario_title", ""),
        "evaluation_time_seconds": round(evaluation_time, 2),
        "sentence_4": {
            "correct": None,
            "selected_eq_level": None,
            "vote_breakdown": {"correct_votes": 0, "wrong_votes": 0, "total_runs": 0},
            "individual_results": [],
            "error": "Skipped (multiturn-factor evaluates S6 only)",
        },
        "sentence_6": {
            "correct": correct_6,
            "selected_eq_level": selected_6_eq,
            "vote_breakdown": {"correct_votes": 1 if correct_6 else 0, "wrong_votes": 0 if correct_6 else 1, "total_runs": 1},
            "individual_results": run_results_6,
            "error": None if len(valid_6) > 0 else "All runs failed",
        },
        "sample_level": {"correct": correct_6},
        "overall": {
            "correct": total_correct,
            "total": total_questions,
            "accuracy": total_correct / total_questions if total_questions > 0 else 0.0
        }
    }
    s6_status = "✓" if correct_6 else ("✗" if correct_6 is False else "?")
    print(f"    Sentence 6: {s6_status} (multiturn-factor, 1 run)")
    print(f"    Accuracy: {example_result['overall']['accuracy']*100:.1f}%")
    print(f"    Evaluation time: {evaluation_time:.2f} seconds")
    return example_result
