#!/usr/bin/env python3
"""
Evaluate Hugging Face dataset using GPT-4o audio API.

This script loads a Hugging Face dataset and runs MCQ evaluation on all examples.
"""

import argparse
import yaml
import time
import threading
from pathlib import Path
from dotenv import load_dotenv
from datasets import load_from_disk, load_dataset
from src.evaluation.registry import create_evaluator, list_evaluators
from src.evaluation.process import (
    convert_hf_to_eval_format,
    eval_dataset_has_complete_audio,
    eval_dataset_has_complete_emotion_features,
    eval_dataset_has_complete_text,
    evaluate_sentence_4_batched,
    evaluate_sentence_6_batched,
    preprocess_audio_files,
    prepare_sentence_4_batch_requests,
    prepare_sentence_4_text_batch_requests,
    prepare_sentence_6_batch_requests,
    prepare_sentence_6_text_batch_requests,
    prepare_sentence_6_multiturn_factor_batch_requests,
    process_example_results,
    process_example_results_multiturn_factor,
    run_single_evaluation,
)
from src.utils.helpers import (
    load_gemini_resume_state,
    save_json,
    save_results_incremental,
    upsert_evaluation_result,
)
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import uuid
from typing import Optional, Callable, List, Tuple, Any, Dict

# Load environment variables
load_dotenv(override=True)


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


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


CLOUD_AUDIO_PROVIDERS = frozenset({"openai", "gpt-4o-audio-preview", "gemini"})


def resolve_audio_provider(model: str) -> str:
    """Map CLI --model values to AudioModelFactory provider names."""
    if model in ("gpt-4o-audio-preview", "openai"):
        return "openai"
    return model


def is_cloud_api_model(model: str) -> bool:
    return model in CLOUD_AUDIO_PROVIDERS


def merge_cloud_provider_config(
    config: dict,
    provider: str,
    model_name: Optional[str] = None,
) -> None:
    """Merge YAML + CLI overrides for cloud API audio providers."""
    if "audio_models" not in config:
        config["audio_models"] = {}
    if "providers" not in config["audio_models"]:
        config["audio_models"]["providers"] = {}

    from_yaml = (
        config.get("models", {})
        .get("audio_models", {})
        .get("providers", {})
        .get(provider, {})
    )
    provider_config = dict(from_yaml)
    llm_defaults = (
        config.get("models", {})
        .get("llm", {})
        .get("providers", {})
        .get(provider, {})
    )
    provider_config = {**llm_defaults, **provider_config}

    if provider == "openai":
        provider_config.setdefault("model", "gpt-4o-audio-preview")
    elif provider == "gemini":
        provider_config.setdefault("model", "@YOUR_PORTKEY_VIRTUAL_KEY/gemini-2.5-pro")

    if model_name:
        provider_config["model"] = model_name
        provider_config["model_name"] = model_name
        print(f"Using model name: {model_name} (overriding config)")

    provider_config.setdefault("model_name", provider_config.get("model"))
    config["audio_models"]["providers"][provider] = provider_config


def _run_parallel_runs(
    num_runs: int,
    run_fn: Callable[[int], Tuple[int, Any, Any]],
) -> Tuple[List[Any], List[Any]]:
    """Run num_runs evaluations in parallel; run_fn(run_idx) -> (run_idx, result_4, result_6)."""
    run_results_4: List[Any] = [None] * num_runs
    run_results_6: List[Any] = [None] * num_runs
    with ThreadPoolExecutor(max_workers=num_runs) as executor:
        futures = {executor.submit(run_fn, run_idx): run_idx for run_idx in range(num_runs)}
        for future in as_completed(futures):
            run_idx, result_4, result_6 = future.result()
            run_results_4[run_idx] = result_4
            run_results_6[run_idx] = result_6
    return run_results_4, run_results_6


def _evaluate_cloud_examples_parallel(
    dataset,
    max_examples: int,
    num_runs: int,
    api_parallel_workers: int,
    evaluator: Any,
    is_multiturn_factor: bool,
    is_text_like: bool,
    all_results: List[Dict[str, Any]],
    results_path: Path,
    dataset_name: str,
    model_name: str,
    use_api_flag: bool,
    evaluator_name: str,
    evaluator_config: Optional[dict],
    batch_processor: Any = None,
    resume_completed_ids: Optional[set] = None,
) -> None:
    """Evaluate examples in parallel for OpenAI/Gemini cloud API paths."""
    results_lock = threading.Lock()
    peak_calls = api_parallel_workers * (1 if is_multiturn_factor else num_runs)
    mode = "text" if is_text_like else ("multiturn-factor" if is_multiturn_factor else "audio MCQ")
    print(
        f"Processing up to {api_parallel_workers} examples in parallel "
        f"({mode}; peak ~{peak_calls} concurrent API calls)"
    )
    completed_ids = resume_completed_ids or set()

    def process_one(i: int, example: dict) -> dict:
        example_id = example.get("dataset_id", f"example_{i+1}")
        example_start_time = time.time()
        try:
            eval_dataset = convert_hf_to_eval_format(example)
            if not is_text_like:
                preprocess_audio_files(evaluator, eval_dataset)

            if is_multiturn_factor:
                if not eval_dataset_has_complete_audio(eval_dataset):
                    raise ValueError("Missing required audio files for multiturn-factor evaluation")
                requests = prepare_sentence_6_multiturn_factor_batch_requests(
                    evaluator, [eval_dataset], [example_id]
                )
                if requests and requests[0].audio_paths:
                    decision = evaluator.audio_model.evaluate_audio_choice(
                        requests[0].prompt, requests[0].audio_paths
                    )
                    if decision:
                        run_results_6 = [evaluator._parse_decision_from_dict(
                            decision,
                            sentence_num=6,
                            method="audio-model",
                            high_eq_option=requests[0].high_eq_option,
                        )]
                    else:
                        run_results_6 = [{"error": "No result"}]
                else:
                    run_results_6 = [{"error": "Missing audio"}]
                return process_example_results_multiturn_factor(
                    example, i, run_results_6, example_start_time
                )

            if is_text_like:

                def text_run(run_idx: int) -> Tuple[int, Any, Any]:
                    return evaluator.run_single_evaluation(
                        eval_dataset, run_idx, num_runs, example_id
                    )

                run_results_4, run_results_6 = _run_parallel_runs(num_runs, text_run)
            else:

                def audio_run(run_idx: int) -> Tuple[int, Any, Any]:
                    return run_single_evaluation(
                        evaluator,
                        eval_dataset,
                        run_idx,
                        num_runs,
                        batch_processor,
                        example_id,
                    )

                run_results_4, run_results_6 = _run_parallel_runs(num_runs, audio_run)

            return process_example_results(
                example, i, run_results_4, run_results_6, example_start_time
            )
        except Exception as e:
            return {
                "dataset_id": example_id,
                "eq_scale": example.get("eq_scale", ""),
                "scenario_title": example.get("scenario_title", ""),
                "error": str(e),
                "evaluation_time_seconds": round(time.time() - example_start_time, 2),
            }

    work_items = [
        (i, example)
        for i, example in enumerate(dataset)
        if i < max_examples
        and example.get("dataset_id", f"example_{i+1}") not in completed_ids
    ]
    total_target = min(max_examples, len(dataset))
    if completed_ids:
        print(
            f"Resume: {len(completed_ids)} examples already complete, "
            f"{len(work_items)} remaining (progress starts at {len(completed_ids) + 1}/{total_target})"
        )
    if not work_items:
        print("All examples already evaluated; nothing to run.")
        return
    completed = len(completed_ids)
    with ThreadPoolExecutor(max_workers=api_parallel_workers) as executor:
        future_to_item = {
            executor.submit(process_one, i, example): (i, example)
            for i, example in work_items
        }
        for future in as_completed(future_to_item):
            i, example = future_to_item[future]
            example_id = example.get("dataset_id", f"example_{i+1}")
            completed += 1
            try:
                result = future.result()
            except Exception as e:
                result = {
                    "dataset_id": example_id,
                    "eq_scale": example.get("eq_scale", ""),
                    "scenario_title": example.get("scenario_title", ""),
                    "error": str(e),
                    "evaluation_time_seconds": 0,
                }
            print(f"  [{completed}/{total_target}] Finished: {example_id}")
            with results_lock:
                upsert_evaluation_result(all_results, result)
                save_results_incremental(
                    all_results,
                    results_path,
                    dataset_name,
                    model_name,
                    use_api_flag,
                    evaluator=evaluator_name,
                    evaluator_config=evaluator_config,
                )


def main():
    parser = argparse.ArgumentParser(description="Evaluate Hugging Face SpeechEQ dataset")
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
        "--token",
        type=str,
        default=None,
        help="Hugging Face token (if not provided, uses HF_TOKEN from .env, environment, or ~/.huggingface/token)"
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
        default="gpt-4o-audio-preview",
        help=(
            "Model / audio-model provider. Use 'gpt-4o-audio-preview' or 'openai' for OpenAI API; "
            "'gemini' for Gemini via Portkey (requires PORTKEY_API_KEY); "
            "'qwen' (Qwen2.5/3-Omni), 'mimo' (XiaomiMiMo/MiMo-Audio), 'kimi' (MoonshotAI/Kimi-Audio), "
            "'funaudio' (FunAudioLLM/Fun-Audio-Chat) for on-device. For text evaluator, "
            "'openai', 'gemini', or 'qwen' work the same way as MCQ."
        ),
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help=(
            "HF model path / hub id to override the provider default. "
            "Examples: 'Qwen/Qwen2.5-Omni-3B', 'Qwen/Qwen3-Omni-30B-A3B-Instruct', "
            "'XiaomiMiMo/MiMo-Audio-7B-Instruct', 'moonshotai/Kimi-Audio-7B-Instruct', "
            "'FunAudioLLM/Fun-Audio-Chat-8B', 'gpt-4o-audio-preview-2025-06-03', "
            "'@YOUR_PORTKEY_VIRTUAL_KEY/gemini-2.5-pro'."
        ),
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
        "--api-parallel-workers",
        type=int,
        default=8,
        help=(
            "For OpenAI/Gemini cloud API only: number of examples to evaluate in parallel "
            "(default: 8). Each example still runs 3 randomized runs in parallel for MCQ, "
            "so peak concurrent API calls is roughly api_parallel_workers × 3."
        ),
    )
    parser.add_argument(
        "--use-vllm",
        action="store_true",
        help=(
            "Use vLLM-style batched inference for on-device models (much faster). "
            "Per-provider policy:\n"
            "  - qwen:     mainline vLLM. Hard-required (init failure aborts the run).\n"
            "  - kimi:     mainline vLLM (>= 0.20.1, needs KimiAudioTokenizer). Best-effort:\n"
            "              falls back to kimia_infer on init failure unless --require-vllm.\n"
            "  - funaudio: mainline vLLM (needs FunAudioChatForConditionalGeneration). Best-\n"
            "              effort: falls back to transformers on init failure unless\n"
            "              --require-vllm.\n"
            "  - mimo:     vllm-omni offline Omni.generate() (mainline vLLM does NOT support MiMo).\n"
            "              Best-effort: falls back to the MimoAudio transformers backend on\n"
            "              failure unless --require-vllm. Requires vllm-omni installed."
        ),
    )
    parser.add_argument(
        "--require-vllm",
        action="store_true",
        help=(
            "Hard-require vLLM init success (no transformers fallback). Applies to kimi, "
            "funaudio, and mimo. Useful for CI when you want runs to fail explicitly if "
            "the vLLM/vllm-omni path is unavailable. No-op without --use-vllm."
        ),
    )
    parser.add_argument(
        "--vllm-omni-repo",
        type=str,
        default=None,
        help=(
            "[mimo only] Path to a local clone of the vllm-omni repo. Used to locate "
            "examples/offline_inference/mimo_audio/message_convert.py and "
            "vllm_omni/deploy/mimo_audio.yaml. Requires --use-vllm --model mimo."
        ),
    )
    parser.add_argument(
        "--vllm-omni-deploy-config",
        type=str,
        default=None,
        help="[mimo only] Explicit path to vllm-omni deploy/mimo_audio.yaml for offline Omni.",
    )
    parser.add_argument(
        "--vllm-omni-max-num-seqs",
        type=int,
        default=None,
        help=(
            "[mimo only] Max prompts per Omni.generate() call and deploy max_num_seqs "
            "(default: 40). evaluate.py still prepares 80×num_runs requests per example "
            "batch; SpeechEQ chunks inference into multiple generate calls of this size."
        ),
    )
    parser.add_argument(
        "--prompt-name",
        type=str,
        default="base",
        help="Name of the prompt to use from the prompt library (default: 'base'). Use --list-prompts to see available prompts."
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
    parser.add_argument(
        "--evaluator",
        type=str,
        default="mcq",
        help="Evaluator to use: mcq (default), persona, multiturn-factor, text, ser_llm"
    )
    parser.add_argument(
        "--identity-preset",
        type=str,
        default=None,
        help="Identity preset for persona evaluator (e.g., patient_therapist, young_engineer)"
    )
    parser.add_argument(
        "--identity-json",
        type=str,
        default=None,
        help="Path to JSON file with custom identity: {demographics, occupation, traits}"
    )
    parser.add_argument(
        "--emotion-features",
        type=str,
        default="emotion_features.csv",
        help="Path to emotion_features.csv for ser_llm evaluator (default: emotion_features.csv)"
    )

    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Determine if using API or on-device model
    use_api = is_cloud_api_model(args.model)
    
    # Load Hugging Face dataset
    print("="*70)
    print("Loading Hugging Face Dataset")
    print("="*70)
    
    if args.from_hub:
        print(f"Loading from Hugging Face Hub: {args.dataset_path}")
        dataset = load_dataset(args.dataset_path, token=args.token)
        # If it's a DatasetDict, take the first split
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
    
    # Build evaluator-specific config
    evaluator_config = {}
    if args.evaluator == "persona":
        if args.identity_preset:
            evaluator_config["identity_preset"] = args.identity_preset
        if args.identity_json:
            with open(args.identity_json, "r") as f:
                evaluator_config["identity"] = json.load(f)
    elif args.evaluator == "multiturn-factor":
        evaluator_config["s6_only"] = True  # Only evaluate S6 with 7-audio input (S1-S5 + S6 options)
    elif args.evaluator == "ser_llm":
        evaluator_config["emotion_features_path"] = args.emotion_features

    # Initialize evaluator via registry
    is_text_evaluator = args.evaluator == "text"
    is_ser_llm_evaluator = args.evaluator == "ser_llm"
    is_text_like_evaluator = is_text_evaluator or is_ser_llm_evaluator
    # Text-like evaluators (text, ser_llm) use same model provider as MCQ (qwen, openai, etc.)
    audio_provider = resolve_audio_provider(args.model) if (use_api and not is_text_like_evaluator) else args.model

    if use_api and not is_text_like_evaluator:
        merge_cloud_provider_config(
            config,
            resolve_audio_provider(args.model),
            model_name=args.model_name,
        )
    elif use_api and is_text_like_evaluator and args.model_name:
        llm_providers = config.setdefault("models", {}).setdefault("llm", {}).setdefault("providers", {})
        provider_cfg = dict(llm_providers.get(args.model, {}))
        provider_cfg["model"] = args.model_name
        llm_providers[args.model] = provider_cfg
        print(f"Using model name: {args.model_name} (overriding config)")

    if not use_api:
        if args.model_name:
            if "audio_models" not in config:
                config["audio_models"] = {}
            if "providers" not in config["audio_models"]:
                config["audio_models"]["providers"] = {}
            if args.model not in config["audio_models"]["providers"]:
                config["audio_models"]["providers"][args.model] = {}
            config["audio_models"]["providers"][args.model]["model_name"] = args.model_name
            print(f"Using model name: {args.model_name} (overriding config)")

        if args.use_vllm:
            if "audio_models" not in config:
                config["audio_models"] = {}
            if "providers" not in config["audio_models"]:
                config["audio_models"]["providers"] = {}
            if args.model not in config["audio_models"]["providers"]:
                config["audio_models"]["providers"][args.model] = {}
            config["audio_models"]["providers"][args.model]["use_vllm"] = True
            # Provider-specific hard-fail vs. soft-fallback policy.
            # - qwen:     vLLM is stable and the perf gap vs transformers is huge → hard-require.
            # - kimi:     mainline vLLM (>= 0.20.1) is recent and experimental for multi-audio chat
            #             → best-effort, transparent fallback to kimia_infer.
            # - funaudio: mainline vLLM `FunAudioChatForConditionalGeneration` is upstream PR
            #             territory → best-effort, transparent fallback to transformers.
            # - mimo:     mainline vLLM does NOT support MiMo at all; we use vllm-omni
            #             offline Omni.generate() → best-effort, transparent fallback to
            #             MimoAudio transformers.
            # Users who want the hard-fail behavior on any of these can pass `--require-vllm`.
            best_effort_providers = {"kimi", "funaudio", "mimo"}
            hard_require_vllm = (
                args.model not in best_effort_providers
                or bool(getattr(args, "require_vllm", False))
            )
            config["audio_models"]["providers"][args.model]["require_vllm"] = hard_require_vllm
            mode = "required - will fail if vLLM initialization fails" if hard_require_vllm \
                else "best-effort - will fall back to the transformers path on vLLM failure"
            backend_label = "vllm-omni offline" if args.model == "mimo" else "vLLM"
            print(f"Using {backend_label} for {args.model} inference ({mode})")

            # Route mimo-specific --vllm-omni-* CLI overrides into the provider config.
            if args.model == "mimo":
                mimo_cfg = config["audio_models"]["providers"]["mimo"]
                if getattr(args, "vllm_omni_repo", None):
                    mimo_cfg["vllm_omni_repo_path"] = args.vllm_omni_repo
                if getattr(args, "vllm_omni_deploy_config", None):
                    mimo_cfg["vllm_omni_deploy_config"] = args.vllm_omni_deploy_config
                if getattr(args, "vllm_omni_max_num_seqs", None) is not None:
                    mimo_cfg["vllm_omni_max_num_seqs"] = args.vllm_omni_max_num_seqs

        if args.prompt_name and args.prompt_name != "base":
            if "audio_models" not in config:
                config["audio_models"] = {}
            if "providers" not in config["audio_models"]:
                config["audio_models"]["providers"] = {}
            if args.model not in config["audio_models"]["providers"]:
                config["audio_models"]["providers"][args.model] = {}
            config["audio_models"]["providers"][args.model]["prompt_name"] = args.prompt_name
            print(f"Using prompt: {args.prompt_name}")

    print(f"\nInitializing evaluator: {args.evaluator} with model: {args.model}")
    evaluator, uses_audio_pipeline = create_evaluator(
        args.evaluator,
        audio_model_provider=audio_provider,
        config=config,
        evaluator_config=evaluator_config if evaluator_config else None,
    )
    batch_processor = None

    # Text evaluator uses LLM only (no audio pipeline)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize prompt file (clear it at the start)
    prompt_file = output_dir / "example.txt"
    with open(prompt_file, "w", encoding="utf-8") as f:
        f.write("Prompt Examples (First Request of Each Batch)\n")
        f.write("="*70 + "\n\n")
    
    # Determine dataset name and model name for results file
    if args.from_hub:
        dataset_name = args.dataset_path.replace("/", "_").replace("-", "_")
    else:
        dataset_name = Path(args.dataset_path).name
    
    # Set model_name for display (use model_name if provided, otherwise use model provider name)
    model_name = args.model_name if args.model_name else args.model
    
    # For filename, extract part after slash if model_name contains one and convert to lowercase
    # e.g., "Qwen/Qwen2.5-Omni-7B" -> "qwen2.5-omni-7b"
    if "/" in model_name:
        model_name_for_file = model_name.split("/")[-1].lower()
    else:
        model_name_for_file = model_name.lower()
    
    # Get prompt name for filename
    # For API models, use "api" as prompt name; for text evaluator, use "text"; for on-device models, use the actual prompt name
    if is_text_evaluator:
        prompt_name_for_file = "text"
    elif use_api:
        prompt_name_for_file = "api"
    else:
        # Prefer the prompt_name stored on the audio model (any on-device provider exposes it),
        # falling back to the CLI default.
        prompt_name_for_file = args.prompt_name
        if hasattr(evaluator, "audio_model") and hasattr(evaluator.audio_model, "prompt_name"):
            prompt_name_for_file = getattr(evaluator.audio_model, 'prompt_name', args.prompt_name)
    
    # Create results filename: <dataset>_<model>_<prompt>[_<evaluator>][_<identity>].json
    results_filename = f"{dataset_name}_{model_name_for_file}_{prompt_name_for_file}.json"
    if args.evaluator != "mcq":
        results_filename = f"{dataset_name}_{model_name_for_file}_{prompt_name_for_file}_{args.evaluator}.json"
        if args.evaluator == "persona" and evaluator_config:
            identity_suffix = None
            if evaluator_config.get("identity_preset"):
                identity_suffix = evaluator_config["identity_preset"]
            elif evaluator_config.get("identity") and args.identity_json:
                identity_suffix = Path(args.identity_json).stem
            if identity_suffix:
                results_filename = f"{dataset_name}_{model_name_for_file}_{prompt_name_for_file}_{args.evaluator}_{identity_suffix}.json"
    results_path = output_dir / results_filename

    # Evaluate all examples
    print("\n" + "="*70)
    print(f"Running Evaluation (evaluator: {args.evaluator})")
    print("="*70)
    print(f"Results will be saved incrementally to: {results_path}")
    
    all_results = []
    resume_completed_ids: set = set()
    max_examples = args.max_examples or len(dataset)
    num_runs = 3
    batch_size = 80

    is_multiturn_factor = args.evaluator == "multiturn-factor"

    if use_api and audio_provider == "gemini" and not is_text_like_evaluator:
        loaded_results, resume_completed_ids = load_gemini_resume_state(results_path)
        if loaded_results:
            all_results = loaded_results
            print(
                f"\nGemini resume: loaded {len(all_results)} saved results from {results_path.name} "
                f"({len(resume_completed_ids)} complete, will skip those examples)"
            )

    if is_text_like_evaluator:
        # Text-like evaluator (text or ser_llm): same batch flow as MCQ, but with transcript+tone instead of audio
        if evaluator.audio_model is not None:
            # Qwen path: batch processing (same as MCQ vLLM)
            eval_type = "ser_llm (emotion features)" if is_ser_llm_evaluator else "text (transcript + tone)"
            print(f"Processing examples in batches of {batch_size} with {eval_type} evaluator (same flow as MCQ)")
            example_batches = []
            current_batch = []
            for i, example in enumerate(dataset):
                if i >= max_examples:
                    break
                current_batch.append((i, example))
                if len(current_batch) >= batch_size:
                    example_batches.append(current_batch)
                    current_batch = []
            if current_batch:
                example_batches.append(current_batch)

            for batch_idx, example_batch in enumerate(example_batches):
                print(f"\n{'='*70}")
                print(f"Processing batch {batch_idx + 1}/{len(example_batches)} ({len(example_batch)} examples)")
                print(f"{'='*70}")
                batch_start_time = time.time()
                eval_datasets = []
                example_ids = []
                examples_info = []
                for i, example in example_batch:
                    example_id = example.get('dataset_id', f'example_{i+1}')
                    example_ids.append(example_id)
                    examples_info.append({'index': i, 'example': example, 'example_id': example_id})
                    print(f"  [{i+1}/{max_examples}] {example_id}: {example.get('eq_scale', 'N/A')} - {example.get('scenario_title', 'N/A')}")
                    eval_datasets.append(convert_hf_to_eval_format(example))

                # Filter by completeness (text: tone_high/tone_low; ser_llm: emotion features)
                skip_reason = "missing emotion features" if is_ser_llm_evaluator else "missing tone for sentence 4 or 6"
                eval_datasets_filtered, example_ids_filtered, examples_info_filtered, examples_info_skipped = [], [], [], []
                for ed, eid, info in zip(eval_datasets, example_ids, examples_info):
                    if is_ser_llm_evaluator:
                        has_data = eval_dataset_has_complete_emotion_features(eid, evaluator.emotion_lookup)
                    else:
                        has_data = eval_dataset_has_complete_text(ed)
                    if has_data:
                        eval_datasets_filtered.append(ed)
                        example_ids_filtered.append(eid)
                        examples_info_filtered.append(info)
                    else:
                        examples_info_skipped.append(info)
                        print(f"  Skipping {eid}: {skip_reason}")

                if not eval_datasets_filtered:
                    for info in examples_info_skipped:
                        all_results.append({
                            "dataset_id": info["example_id"],
                            "eq_scale": info["example"].get("eq_scale", "N/A"),
                            "scenario_title": info["example"].get("scenario_title", "N/A"),
                            "error": f"Skipped: {skip_reason}",
                            "evaluation_time_seconds": 0,
                        })
                    save_results_incremental(all_results, results_path, dataset_name, model_name, use_api or is_text_like_evaluator, evaluator=args.evaluator, evaluator_config=evaluator_config)
                    continue

                # S4: prepare, batch generate, parse
                print(f"\n  Preparing {len(eval_datasets_filtered) * num_runs} sentence 4 text requests...")
                s4_requests = prepare_sentence_4_text_batch_requests(evaluator, eval_datasets_filtered, example_ids_filtered, num_runs)
                print(f"  Processing {len(s4_requests)} sentence 4 requests (batch)...")
                s4_responses = evaluator.audio_model.generate_text_batch([r.prompt for r in s4_requests])
                example_run_results_4 = {}
                example_selected_4 = {}
                for req, resp in zip(s4_requests, s4_responses):
                    eid, run_idx = req.example_id, req.run_idx
                    if eid not in example_run_results_4:
                        example_run_results_4[eid] = [None] * num_runs
                        example_selected_4[eid] = [None] * num_runs
                    try:
                        parsed = evaluator._parse_decision_from_dict({"raw_response": resp}, 4, "text-model", req.high_eq_option)
                        example_run_results_4[eid][run_idx] = parsed
                        example_selected_4[eid][run_idx] = "high" if parsed.get("correct") else "low"
                    except Exception as e:
                        example_run_results_4[eid][run_idx] = {"error": str(e)}
                        example_selected_4[eid][run_idx] = "high"

                # S6: prepare, batch generate, parse
                print(f"\n  Preparing {len(eval_datasets_filtered) * num_runs} sentence 6 text requests...")
                s6_requests = prepare_sentence_6_text_batch_requests(
                    evaluator, eval_datasets_filtered, example_ids_filtered,
                    [example_selected_4[eid] for eid in example_ids_filtered],
                    num_runs,
                )
                print(f"  Processing {len(s6_requests)} sentence 6 requests (batch)...")
                s6_responses = evaluator.audio_model.generate_text_batch([r.prompt for r in s6_requests])
                example_run_results_6 = {}
                for req, resp in zip(s6_requests, s6_responses):
                    eid, run_idx = req.example_id, req.run_idx
                    if eid not in example_run_results_6:
                        example_run_results_6[eid] = [None] * num_runs
                    try:
                        parsed = evaluator._parse_decision_from_dict({"raw_response": resp}, 6, "text-model", req.high_eq_option)
                        example_run_results_6[eid][run_idx] = parsed
                    except Exception as e:
                        example_run_results_6[eid][run_idx] = {"error": str(e)}

                # Process results (same as MCQ)
                skipped_ids = {info["example_id"] for info in examples_info_skipped}
                for info in examples_info:
                    example_id, example, i = info["example_id"], info["example"], info["index"]
                    example_start_time = batch_start_time
                    if example_id in skipped_ids:
                        all_results.append({"dataset_id": example_id, "eq_scale": example.get("eq_scale", "N/A"), "scenario_title": example.get("scenario_title", "N/A"), "error": f"Skipped: {skip_reason}", "evaluation_time_seconds": 0})
                        continue
                    run_results_4 = example_run_results_4.get(example_id, [None] * num_runs)
                    run_results_6 = example_run_results_6.get(example_id, [None] * num_runs)
                    try:
                        all_results.append(process_example_results(example, i, run_results_4, run_results_6, example_start_time))
                    except Exception as e:
                        all_results.append({"dataset_id": example_id, "eq_scale": example.get("eq_scale", ""), "scenario_title": example.get("scenario_title", ""), "error": str(e), "evaluation_time_seconds": round(time.time() - example_start_time, 2)})

                    save_results_incremental(all_results, results_path, dataset_name, model_name, use_api or is_text_like_evaluator, evaluator=args.evaluator, evaluator_config=evaluator_config)
                print(f"\n  ✓ Batch {batch_idx + 1} completed in {time.time() - batch_start_time:.2f} seconds")
        else:
            if use_api:
                _evaluate_cloud_examples_parallel(
                    dataset=dataset,
                    max_examples=max_examples,
                    num_runs=num_runs,
                    api_parallel_workers=args.api_parallel_workers,
                    evaluator=evaluator,
                    is_multiturn_factor=False,
                    is_text_like=True,
                    all_results=all_results,
                    results_path=results_path,
                    dataset_name=dataset_name,
                    model_name=model_name,
                    use_api_flag=use_api or is_text_like_evaluator,
                    evaluator_name=args.evaluator,
                    evaluator_config=evaluator_config if evaluator_config else None,
                )
            else:
                print("Processing examples with text evaluator (sequential)")
                for i, example in enumerate(dataset):
                    if i >= max_examples:
                        break
                    example_id = example.get("dataset_id", f"example_{i+1}")
                    example_start_time = time.time()
                    try:
                        eval_dataset = convert_hf_to_eval_format(example)
                        run_results_4, run_results_6 = [None] * num_runs, [None] * num_runs
                        for run_idx in range(num_runs):
                            _, r4, r6 = evaluator.run_single_evaluation(
                                eval_dataset, run_idx, num_runs, example_id
                            )
                            run_results_4[run_idx], run_results_6[run_idx] = r4, r6
                        all_results.append(
                            process_example_results(
                                example, i, run_results_4, run_results_6, example_start_time
                            )
                        )
                    except Exception as e:
                        all_results.append({
                            "dataset_id": example_id,
                            "eq_scale": example.get("eq_scale", ""),
                            "scenario_title": example.get("scenario_title", ""),
                            "error": str(e),
                            "evaluation_time_seconds": round(time.time() - example_start_time, 2),
                        })
                    save_results_incremental(
                        all_results, results_path, dataset_name, model_name,
                        use_api or is_text_like_evaluator,
                        evaluator=args.evaluator,
                        evaluator_config=evaluator_config,
                    )

    elif args.use_vllm:
        if is_multiturn_factor:
            print(f"Processing examples in batches of {batch_size} with vLLM (multiturn-factor: S6 only, 1 run per example)")
        else:
            print(f"Processing examples in batches of {batch_size} with vLLM (15 requests per batch: {batch_size} examples × {num_runs} runs)")
        
        # Group examples into batches
        example_batches = []
        current_batch = []
        for i, example in enumerate(dataset):
            if i >= max_examples:
                break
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
            
            # Step 1: Convert and preprocess all examples in batch
            eval_datasets = []
            example_ids = []
            examples_info = []
            
            for i, example in example_batch:
                example_id = example.get('dataset_id', f'example_{i+1}')
                example_ids.append(example_id)
                examples_info.append({
                    'index': i,
                    'example': example,
                    'example_id': example_id
                })
                print(f"  [{i+1}/{max_examples}] {example_id}: {example.get('eq_scale', 'N/A')} - {example.get('scenario_title', 'N/A')}")
                
                # Convert HF format to evaluation format
                eval_dataset = convert_hf_to_eval_format(example)
                eval_datasets.append(eval_dataset)
                
                # Preprocess audio files
                preprocess_audio_files(evaluator, eval_dataset)
            
            # Filter out examples with missing audio (skip them and continue with the rest)
            eval_datasets_filtered = []
            example_ids_filtered = []
            examples_info_filtered = []
            examples_info_skipped = []
            for ed, eid, info in zip(eval_datasets, example_ids, examples_info):
                if eval_dataset_has_complete_audio(ed):
                    eval_datasets_filtered.append(ed)
                    example_ids_filtered.append(eid)
                    examples_info_filtered.append(info)
                else:
                    examples_info_skipped.append(info)
                    print(f"  Skipping {eid}: missing audio for sentence 4 or 6")
            
            if not eval_datasets_filtered:
                print("  No examples in this batch have complete audio; adding skipped results and continuing.")
                for info in examples_info_skipped:
                    all_results.append({
                        "dataset_id": info["example_id"],
                        "eq_scale": info["example"].get("eq_scale", "N/A"),
                        "scenario_title": info["example"].get("scenario_title", "N/A"),
                        "error": "Skipped: missing audio",
                        "evaluation_time_seconds": 0,
                    })
                continue
            
            if is_multiturn_factor:
                # Multiturn-factor: only S6, 7 audios (S1-S5 + S6 options), 1 run per example
                print(f"\n  Preparing {len(eval_datasets_filtered)} sentence 6 requests (multiturn-factor, 7 audios each)...")
                sentence_6_requests = prepare_sentence_6_multiturn_factor_batch_requests(
                    evaluator, eval_datasets_filtered, example_ids_filtered
                )
                print(f"  Processing {len(sentence_6_requests)} sentence 6 requests with vLLM (multiturn-factor)...")
                prompt_file = output_dir / "example.txt"
                sentence_6_results = evaluator.audio_model.evaluate_audio_choice_batch(
                    sentence_6_requests,
                    previous_conversations=[None] * len(sentence_6_requests),
                    previous_responses=[None] * len(sentence_6_requests),
                    previous_audio_paths=[None] * len(sentence_6_requests),
                    save_prompt_file=str(prompt_file),
                    batch_info={"batch_idx": batch_idx + 1, "sentence_num": 6}
                )
                example_run_results_4 = {eid: [] for eid in example_ids_filtered}
            else:
                # Standard MCQ: S4 then S6
                # Step 2: Prepare all sentence 4 requests (only for examples with complete audio)
                print(f"\n  Preparing {len(eval_datasets_filtered) * num_runs} sentence 4 requests ({len(eval_datasets_filtered)} examples, {len(examples_info_skipped)} skipped)...")
                sentence_4_requests = prepare_sentence_4_batch_requests(
                    evaluator, eval_datasets_filtered, example_ids_filtered, num_runs=num_runs
                )
                
                # Step 3: Process all sentence 4 requests in one batch
                print(f"  Processing {len(sentence_4_requests)} sentence 4 requests with vLLM...")
                prompt_file = output_dir / "example.txt"
                sentence_4_results = evaluator.audio_model.evaluate_audio_choice_batch(
                    sentence_4_requests,
                    save_prompt_file=str(prompt_file),
                    batch_info={"batch_idx": batch_idx + 1, "sentence_num": 4}
                )
                
                # Step 4: Parse sentence 4 results and organize by example
                print(f"  Parsing sentence 4 results...")
                example_run_results_4 = {}
                example_selected_4 = {}
                example_conversations_4 = {}
                example_audio_paths_4 = {}
                
                from src.models.audio_models import QwenAudioProvider
                if isinstance(evaluator.audio_model, QwenAudioProvider) and evaluator.audio_model.use_vllm:
                    sentence_4_conversations = []
                    sentence_4_audio_paths = []
                    for request in sentence_4_requests:
                        context_paths = request.audio_paths[:-2] if len(request.audio_paths) > 2 else []
                        option1_path = request.audio_paths[-2] if len(request.audio_paths) >= 2 else None
                        option2_path = request.audio_paths[-1] if len(request.audio_paths) >= 1 else None
                        
                        if not option1_path or not option2_path:
                            sentence_4_conversations.append(None)
                            sentence_4_audio_paths.append(None)
                            continue
                        
                        context = ""
                        situation = ""
                        if "Context:" in request.prompt and "Situation:" in request.prompt:
                            import re
                            context_match = re.search(r'Context:\s*(.+?)(?:\n|$)', request.prompt, re.MULTILINE)
                            situation_match = re.search(r'Situation:\s*(.+?)(?:\n|$)', request.prompt, re.MULTILINE)
                            if context_match:
                                context = context_match.group(1).strip()
                            if situation_match:
                                situation = situation_match.group(1).strip()
                        
                        from src.prompts.qwen_prompts import get_system_message
                        prompt_name = getattr(evaluator.audio_model, 'prompt_name', 'base')
                        eval_cfg = getattr(evaluator, 'evaluator_config', {}) or {}
                        system_message = get_system_message(
                            prompt_name=prompt_name,
                            identity_preset=eval_cfg.get('identity_preset'),
                            identity=eval_cfg.get('identity'),
                        )
                        
                        qwen_prompt = evaluator.audio_model._build_qwen_evaluation_prompt(
                            request.prompt, len(context_paths),
                            sentence_num=request.sentence_num,
                            context=context, situation=situation
                        )
                        
                        content = []
                        prompt_parts = qwen_prompt.split("<|audio_bos|><|AUDIO|><|audio_eos|>")
                        audio_paths_ordered = list(context_paths) + [option1_path, option2_path]
                        audio_idx = 0
                        
                        for i, part in enumerate(prompt_parts):
                            content.append({"type": "text", "text": part})
                            if i < len(prompt_parts) - 1 and audio_idx < len(audio_paths_ordered):
                                audio_file = evaluator.audio_model._load_audio(audio_paths_ordered[audio_idx])
                                content.append({"type": "audio", "audio": audio_file})
                                audio_idx += 1
                        
                        conversation = [
                            {"role": "system", "content": [{"type": "text", "text": system_message}]},
                            {"role": "user", "content": content}
                        ]
                        sentence_4_conversations.append(conversation)
                        sentence_4_audio_paths.append(request.audio_paths)
                else:
                    sentence_4_conversations = [None] * len(sentence_4_requests)
                    sentence_4_audio_paths = [None] * len(sentence_4_requests)
                
                for idx, (request, result) in enumerate(zip(sentence_4_requests, sentence_4_results)):
                    example_id = request.example_id
                    run_idx = request.run_idx
                    
                    if example_id not in example_run_results_4:
                        example_run_results_4[example_id] = [None] * num_runs
                        example_selected_4[example_id] = [None] * num_runs
                        example_conversations_4[example_id] = [None] * num_runs
                        example_audio_paths_4[example_id] = [None] * num_runs
                    
                    try:
                        parsed_result = evaluator._parse_decision_from_dict(
                            result, sentence_num=4, method="audio-model",
                            high_eq_option=request.high_eq_option
                        )
                        example_run_results_4[example_id][run_idx] = parsed_result
                        example_conversations_4[example_id][run_idx] = sentence_4_conversations[idx]
                        example_audio_paths_4[example_id][run_idx] = sentence_4_audio_paths[idx]
                        if parsed_result and "error" not in parsed_result:
                            selected_4 = "high" if parsed_result.get("correct") else "low"
                        else:
                            selected_4 = "high"
                        example_selected_4[example_id][run_idx] = selected_4
                    except Exception as e:
                        print(f"    ⚠ Error parsing sentence 4 result for {example_id} run {run_idx + 1}: {e}")
                        example_run_results_4[example_id][run_idx] = {"error": str(e)}
                        example_selected_4[example_id][run_idx] = "high"
                        example_conversations_4[example_id][run_idx] = None
                        example_audio_paths_4[example_id][run_idx] = None
                
                # Step 5: Prepare sentence 6 requests
                print(f"\n  Preparing {len(eval_datasets_filtered) * num_runs} sentence 6 requests...")
                sentence_6_requests = prepare_sentence_6_batch_requests(
                    evaluator, eval_datasets_filtered, example_ids_filtered,
                    [example_selected_4[eid] for eid in example_ids_filtered],
                    num_runs=num_runs
                )
                
                # Step 6: Process sentence 6 requests
                use_shortened_s6 = getattr(evaluator, "evaluator_config", {}).get("s6_context_mode") == "shortened"
                if use_shortened_s6:
                    print(f"  Processing {len(sentence_6_requests)} sentence 6 requests with vLLM (shortened context)...")
                else:
                    print(f"  Processing {len(sentence_6_requests)} sentence 6 requests with vLLM (appending to sentence 4 conversations)...")

                previous_conversations = []
                previous_responses = []
                previous_audio_paths = []
                if use_shortened_s6:
                    previous_conversations = [None] * len(sentence_6_requests)
                    previous_responses = [None] * len(sentence_6_requests)
                    previous_audio_paths = [None] * len(sentence_6_requests)
                else:
                    for request in sentence_6_requests:
                        example_id = request.example_id
                        run_idx = request.run_idx
                        conv_4 = example_conversations_4.get(example_id, [None] * num_runs)[run_idx] if run_idx < num_runs else None
                        result_4 = example_run_results_4.get(example_id, [None] * num_runs)[run_idx] if run_idx < num_runs else None
                        audio_paths_4 = example_audio_paths_4.get(example_id, [None] * num_runs)[run_idx] if run_idx < num_runs else None
                        previous_conversations.append(conv_4)
                        previous_responses.append(result_4)
                        previous_audio_paths.append(audio_paths_4)

                prompt_file = output_dir / "example.txt"
                sentence_6_results = evaluator.audio_model.evaluate_audio_choice_batch(
                    sentence_6_requests,
                    previous_conversations=previous_conversations,
                    previous_responses=previous_responses,
                    previous_audio_paths=previous_audio_paths,
                    save_prompt_file=str(prompt_file),
                    batch_info={"batch_idx": batch_idx + 1, "sentence_num": 6}
                )
            
            # Step 7: Parse sentence 6 results and organize by example
            print(f"  Parsing sentence 6 results...")
            example_run_results_6 = {}
            mtf_num_runs = 1 if is_multiturn_factor else num_runs
            
            for request, result in zip(sentence_6_requests, sentence_6_results):
                example_id = request.example_id
                run_idx = request.run_idx
                
                if example_id not in example_run_results_6:
                    example_run_results_6[example_id] = [None] * mtf_num_runs
                
                try:
                    parsed_result = evaluator._parse_decision_from_dict(
                        result, sentence_num=6, method="audio-model",
                        high_eq_option=request.high_eq_option
                    )
                    example_run_results_6[example_id][run_idx] = parsed_result
                except Exception as e:
                    print(f"    ⚠ Error parsing sentence 6 result for {example_id} run {run_idx + 1}: {e}")
                    example_run_results_6[example_id][run_idx] = {"error": str(e)}
            
            # Step 8: Process results for each example in the batch (including skipped)
            skipped_ids = {info["example_id"] for info in examples_info_skipped}
            print(f"\n  Processing results for {len(example_batch)} examples ({len(examples_info_filtered)} evaluated, {len(examples_info_skipped)} skipped)...")
            for info in examples_info:
                i = info['index']
                example = info['example']
                example_id = info['example_id']
                example_start_time = batch_start_time  # Use batch start time
                
                if example_id in skipped_ids:
                    all_results.append({
                        "dataset_id": example_id,
                        "eq_scale": example.get('eq_scale', 'N/A'),
                        "scenario_title": example.get('scenario_title', 'N/A'),
                        "error": "Skipped: missing audio",
                        "evaluation_time_seconds": 0,
                    })
                    continue
                
                run_results_4 = example_run_results_4.get(example_id, [None] * num_runs)
                run_results_6 = example_run_results_6.get(example_id, [None] * mtf_num_runs)
                
                try:
                    if is_multiturn_factor:
                        example_result = process_example_results_multiturn_factor(
                            example, i, run_results_6, example_start_time
                        )
                    else:
                        example_result = process_example_results(
                            example, i, run_results_4, run_results_6, example_start_time
                        )
                    all_results.append(example_result)
                except Exception as e:
                    example_end_time = time.time()
                    evaluation_time = example_end_time - example_start_time
                    print(f"  ✗ Error processing results for {example_id}: {e}")
                    all_results.append({
                        "dataset_id": example_id,
                        "eq_scale": example.get('eq_scale', 'N/A'),
                        "scenario_title": example.get('scenario_title', 'N/A'),
                        "error": str(e),
                        "evaluation_time_seconds": round(evaluation_time, 2)
                    })
                finally:
                    evaluator.audio_model.cleanup_temp_files()
            
            batch_end_time = time.time()
            batch_time = batch_end_time - batch_start_time
            print(f"\n  ✓ Batch {batch_idx + 1} completed in {batch_time:.2f} seconds")
            
            # Save results incrementally
            save_results_incremental(
                all_results, results_path, dataset_name, model_name, use_api,
                evaluator=args.evaluator,
                evaluator_config=evaluator_config if evaluator_config else None,
            )

    elif use_api:
        _evaluate_cloud_examples_parallel(
            dataset=dataset,
            max_examples=max_examples,
            num_runs=num_runs,
            api_parallel_workers=args.api_parallel_workers,
            evaluator=evaluator,
            is_multiturn_factor=is_multiturn_factor,
            is_text_like=False,
            all_results=all_results,
            results_path=results_path,
            dataset_name=dataset_name,
            model_name=model_name,
            use_api_flag=use_api,
            evaluator_name=args.evaluator,
            evaluator_config=evaluator_config if evaluator_config else None,
            batch_processor=batch_processor,
            resume_completed_ids=resume_completed_ids if audio_provider == "gemini" else None,
        )

    else:
        # On-device transformers (one example at a time, 3 parallel runs per example)
        if is_multiturn_factor:
            print(f"Processing examples one by one with transformers (multiturn-factor: S6 only)")
        else:
            print(f"Processing examples one by one with transformers (3 parallel threads per example)")
        
        for i, example in enumerate(dataset):
            if i >= max_examples:
                break
            
            print(f"\n[{i+1}/{max_examples}] Evaluating example: {example.get('dataset_id', f'example_{i+1}')}")
            print(f"  EQ Scale: {example.get('eq_scale', 'N/A')}")
            print(f"  Scenario: {example.get('scenario_title', 'N/A')}")
            
            # Record start time for this example
            example_start_time = time.time()
            
            try:
                # Convert HF format to evaluation format
                eval_dataset = convert_hf_to_eval_format(example)
                
                # Preprocess all audio files once to cache temp files
                print("  Preprocessing audio files...")
                preprocess_audio_files(evaluator, eval_dataset)

                if is_multiturn_factor:
                    # Multiturn-factor: only S6, 7 audios, 1 run
                    if not eval_dataset_has_complete_audio(eval_dataset):
                        raise ValueError("Missing required audio files for multiturn-factor evaluation")
                    example_id = example.get('dataset_id', f'example_{i+1}')
                    requests = prepare_sentence_6_multiturn_factor_batch_requests(
                        evaluator, [eval_dataset], [example_id]
                    )
                    if requests and requests[0].audio_paths:
                        results = evaluator.audio_model.evaluate_audio_choice_batch(requests)
                        run_results_6 = [evaluator._parse_decision_from_dict(
                            results[0], sentence_num=6, method="audio-model",
                            high_eq_option=requests[0].high_eq_option
                        )] if results else [{"error": "No result"}]
                    else:
                        run_results_6 = [{"error": "Missing audio"}]
                    example_result = process_example_results_multiturn_factor(
                        example, i, run_results_6, example_start_time
                    )
                else:
                    # Run paired evaluations (sentence 4 then 6) multiple times
                    print(f"  Running {num_runs} evaluation runs in parallel (sentence 4 -> sentence 6)...")
                    run_results_4 = [None] * num_runs
                    run_results_6 = [None] * num_runs

                    with ThreadPoolExecutor(max_workers=num_runs) as executor:
                        future_to_run = {
                            executor.submit(run_single_evaluation, evaluator, eval_dataset, run_idx, num_runs, batch_processor, example.get('dataset_id', f'example_{i+1}')): run_idx
                            for run_idx in range(num_runs)
                        }
                        for future in as_completed(future_to_run):
                            run_idx, result_4, result_6 = future.result()
                            run_results_4[run_idx] = result_4
                            run_results_6[run_idx] = result_6
                    
                    example_result = process_example_results(
                        example, i, run_results_4, run_results_6, example_start_time
                    )
                all_results.append(example_result)
                
            except Exception as e:
                example_end_time = time.time()
                evaluation_time = example_end_time - example_start_time
                print(f"  ✗ Error evaluating example: {e}")
                import traceback
                traceback.print_exc()
                error_result = {
                    "dataset_id": example.get("dataset_id", f"example_{i+1}"),
                    "eq_scale": example.get("eq_scale", ""),
                    "error": str(e),
                    "evaluation_time_seconds": round(evaluation_time, 2)
                }
                all_results.append(error_result)
            
            # Save results incrementally
            save_results_incremental(
                all_results, results_path, dataset_name, model_name, use_api,
                evaluator=args.evaluator,
                evaluator_config=evaluator_config if evaluator_config else None,
            )

    # Load final results to print summary
    with open(results_path, 'r') as f:
        final_results = json.load(f)
    
    total_examples = final_results["total_examples"]
    successful_examples = final_results["successful_evaluations"]
    total_accuracy = final_results["overall_accuracy"]
    total_correct = final_results["total_correct_answers"]
    total_questions = final_results["total_questions"]
    subscale_stats = final_results["subscale_statistics"]
    
    # Print summary
    print("\n" + "="*70)
    print("EVALUATION SUMMARY")
    print("="*70)
    print(f"Dataset: {dataset_name}")
    print(f"Model: {model_name} ({'API' if use_api else 'On-Device'})")
    print(f"Total examples evaluated: {total_examples}")
    print(f"Successful: {successful_examples}")
    print(f"Failed: {total_examples - successful_examples}")
    print(f"Overall accuracy: {total_accuracy*100:.1f}%")
    print(f"Total correct: {total_correct}/{total_questions}")
    
    # Print subscale statistics
    print("\n" + "="*70)
    print("SUBCALE STATISTICS")
    print("="*70)
    for subscale, stats in sorted(subscale_stats.items()):
        print(f"\n{subscale}:")
        print(f"  Examples: {stats['total_examples']}")
        print(f"  Successful: {stats['successful_evaluations']}")
        print(f"  Failed: {stats['failed_evaluations']}")
        if stats['total_questions'] > 0:
            print(f"  Accuracy: {stats['accuracy']*100:.1f}% ({stats['total_correct']}/{stats['total_questions']})")
        else:
            print(f"  Accuracy: N/A (no successful evaluations)")
    
    print("\n" + "="*70)
    print(f"Results saved to: {results_path}")
    print("="*70)


if __name__ == "__main__":
    main()

