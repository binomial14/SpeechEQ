#!/usr/bin/env python3
"""Benchmark-style evaluation stats: first N completed examples (see NUM_EXAMPLES_FIXED).

Records per vLLM forward pass: estimated input text/audio tokens, output tokens,
and inference-only wall time (inside ``vLLM.generate``). Does not include dataset
load, SER feature extraction, HF conversion, or chat-template construction.

Evaluators: ``mcq`` (audio), ``ser_llm`` / ``ser_raw_llm`` (on-device SER from
``data_processing.py``, no CSV).

On-device models require ``--use-vllm``. Cloud API (Gemini via Portkey) uses the
same MCQ path as ``evaluate.py`` and records per-API-call usage/latency (no vLLM).

Usage::

    python evaluate_stat.py --dataset-path SpeechEQ/SpeechEQ --from-hub \\
        --token $HF_TOKEN --model gemini \\
        --model-name "@YOUR_PORTKEY_VIRTUAL_KEY/gemini-2.5-pro" --evaluator mcq

    python evaluate_stat.py --dataset-path SpeechEQ/SpeechEQ --from-hub \\
        --token $HF_TOKEN --model qwen --model-name Qwen/Qwen3-Omni-30B-A3B-Instruct \\
        --use-vllm --evaluator mcq --prompt-name 001

    python evaluate_stat.py --dataset-path SpeechEQ/SpeechEQ --from-hub \\
        --token $HF_TOKEN --model kimi --model-name moonshotai/Kimi-Audio-7B-Instruct \\
        --use-vllm --evaluator mcq --prompt-name 001

    python evaluate_stat.py --dataset-path SpeechEQ/SpeechEQ --from-hub \\
        --token $HF_TOKEN --model funaudio --model-name FunAudioLLM/Fun-Audio-Chat-8B \\
        --use-vllm --evaluator mcq --prompt-name 001

    python evaluate_stat.py --dataset-path SpeechEQ/SpeechEQ --from-hub \\
        --token $HF_TOKEN --model mimo --model-name XiaomiMiMo/MiMo-Audio-7B-Instruct \\
        --use-vllm --evaluator mcq --prompt-name 001
"""

from __future__ import annotations

import argparse
import json
import re
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from dotenv import load_dotenv

from src.evaluation.mcq_evaluator import MCQEvaluator
from src.evaluation.process import (
    convert_hf_to_eval_format,
    eval_dataset_has_complete_audio,
    prepare_sentence_4_batch_requests,
    prepare_sentence_6_batch_requests,
    preprocess_audio_files,
)
from src.evaluation.registry import create_evaluator
from src.evaluation.ser_ondevice_evaluator import (
    SERLLMOnDeviceEvaluator,
    SERRawLLMEvaluator,
)
from src.models.audio_models import (
    FunAudioChatProvider,
    GeminiPortkeyAudioProvider,
    KimiAudioProvider,
    MiMoAudioProvider,
    QwenAudioProvider,
    _audio_path_to_mime,
)
from src.prompts.qwen_prompts import get_system_message

load_dotenv(override=True)

NUM_EXAMPLES_FIXED = 10

CLOUD_AUDIO_PROVIDERS = frozenset({"openai", "gpt-4o-audio-preview", "gemini"})


def _log(msg: str) -> None:
    """Print progress immediately (unbuffered for long API waits)."""
    print(msg, flush=True)


def resolve_audio_provider(model: str) -> str:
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
    """Merge YAML + CLI overrides for cloud API audio providers (same as evaluate.py)."""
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


def resolve_to_dataset(raw: Any, split: Optional[str] = None) -> Tuple[Dataset, str]:
    """Turn Hub/disk load result into a single ``Dataset`` (row-level).

    Do not use ``hasattr(raw, 'keys')``: a ``Dataset`` also exposes column names
    via ``keys()``, so ``raw[raw.keys()[0]]`` would be a column, not a split.

    Returns:
        (dataset, split_label) where split_label is the split name or ``\"<single>\"``.
    """
    if isinstance(raw, DatasetDict):
        if split is not None:
            if split not in raw:
                raise ValueError(f"Unknown split {split!r}. Available: {list(raw.keys())}")
            out = raw[split]
            print(f"Using split: {split} ({len(out)} examples)")
            return out, split
        for name in ("test", "validation", "val", "eval", "train"):
            if name in raw:
                out = raw[name]
                print(f"Using split: {name} ({len(out)} examples)")
                return out, name
        first = list(raw.keys())[0]
        out = raw[first]
        print(f"Using split: {first} ({len(out)} examples)")
        return out, first
    if isinstance(raw, Dataset):
        print(f"Single Dataset ({len(raw)} examples)")
        return raw, "<single>"
    raise TypeError(f"Expected Dataset or DatasetDict, got {type(raw).__name__}")


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def patched_generate_batch_with_vllm_for_stats(self, inputs: list, max_new_tokens: int = 1024):
    """Replace QwenAudioProvider._generate_batch_with_vllm; times each forward separately."""
    from src.models.stat_qwen_vllm import (
        make_sampling_params,
        timed_vllm_generate_multimodal,
        timed_vllm_generate_text_only,
    )

    tokenizer = self.processor.tokenizer
    sp = make_sampling_params(max_new_tokens, temperature=0.8)
    out_texts = []
    store: List[Dict[str, Any]] = getattr(self, "_stat_records", [])
    for inp in inputs:
        if isinstance(inp, dict) and inp.get("multi_modal_data"):
            text, stats, _ = timed_vllm_generate_multimodal(self.vllm_llm, inp, sp, tokenizer)
        elif isinstance(inp, dict) and "prompt" in inp:
            text, stats, _ = timed_vllm_generate_text_only(
                self.vllm_llm, inp["prompt"], sp, tokenizer
            )
        elif isinstance(inp, str):
            text, stats, _ = timed_vllm_generate_text_only(self.vllm_llm, inp, sp, tokenizer)
        else:
            raise TypeError(f"Unexpected vLLM input type: {type(inp)}")
        store.append(dict(stats))
        out_texts.append(text)
    return out_texts


def patched_kimi_vllm_batch_generate_for_stats(
    self,
    batch_requests: List,
    all_audio_paths: List[List[Any]],
    previous_responses: Optional[List] = None,
    previous_audio_paths: Optional[List] = None,
) -> List[str]:
    """Replace KimiAudioProvider._vllm_batch_generate; times each forward separately."""
    from vllm import SamplingParams  # type: ignore

    from src.models.audio_models import _pad_kimi_vllm_batch_audios
    from src.models.stat_qwen_vllm import get_vllm_tokenizer, timed_vllm_generate_multimodal

    inputs: List[Dict[str, Any]] = []
    per_request_indices: List[int] = []
    for idx, request in enumerate(batch_requests):
        audio_paths = all_audio_paths[idx]
        if not audio_paths:
            continue
        prev_resp = (
            previous_responses[idx]
            if previous_responses and idx < len(previous_responses)
            else None
        )
        prev_audio = (
            previous_audio_paths[idx]
            if previous_audio_paths and idx < len(previous_audio_paths)
            else None
        )
        try:
            inputs.append(
                self._build_vllm_generate_input(
                    request, audio_paths, prev_resp=prev_resp, prev_audio=prev_audio
                )
            )
            per_request_indices.append(idx)
        except Exception as e:
            print(f"⚠ Kimi vLLM input build failed for request {idx}: {e}")

    results_by_idx: Dict[int, str] = {}
    if not inputs:
        return ["" for _ in batch_requests]

    _pad_kimi_vllm_batch_audios(inputs)
    sampling = SamplingParams(
        max_tokens=int(self.max_new_tokens),
        temperature=self.temperature,
        top_k=self.text_top_k if self.text_top_k and self.text_top_k > 0 else -1,
        repetition_penalty=self.text_repetition_penalty,
    )
    tokenizer = get_vllm_tokenizer(self._vllm_llm)
    store: List[Dict[str, Any]] = getattr(self, "_stat_records", [])
    for inp, req_idx in zip(inputs, per_request_indices):
        text, stats, _ = timed_vllm_generate_multimodal(
            self._vllm_llm, inp, sampling, tokenizer
        )
        store.append(dict(stats))
        results_by_idx[req_idx] = text
    return [results_by_idx.get(i, "") for i in range(len(batch_requests))]


def patched_funaudio_vllm_batch_generate_for_stats(
    self,
    batch_requests: List,
    all_audio_paths: List[List[Any]],
    previous_responses: Optional[List] = None,
    previous_audio_paths: Optional[List] = None,
) -> Tuple[List[str], Optional[str], Optional[List[Any]]]:
    """Replace FunAudioChatProvider._vllm_batch_generate; times each forward separately."""
    from vllm import SamplingParams  # type: ignore

    from src.models.audio_models import _pad_funaudio_vllm_batch_audios
    from src.models.stat_qwen_vllm import get_vllm_tokenizer, timed_vllm_generate_multimodal

    inputs, per_request_indices, first_prompt, first_audio_paths = self._prebuild_vllm_inputs(
        batch_requests,
        all_audio_paths,
        previous_responses=previous_responses,
        previous_audio_paths=previous_audio_paths,
    )
    results_by_idx: Dict[int, str] = {}
    if not inputs:
        return ["" for _ in batch_requests], first_prompt, first_audio_paths

    _pad_funaudio_vllm_batch_audios(inputs)
    sampling = SamplingParams(
        max_tokens=int(self.max_new_tokens),
        temperature=self.temperature,
        top_p=self.top_p,
        top_k=self.top_k if self.top_k and self.top_k > 0 else -1,
        repetition_penalty=self.repetition_penalty,
    )
    tokenizer = get_vllm_tokenizer(self.vllm_llm)
    store: List[Dict[str, Any]] = getattr(self, "_stat_records", [])
    for inp, req_idx in zip(inputs, per_request_indices):
        text, stats, _ = timed_vllm_generate_multimodal(
            self.vllm_llm, inp, sampling, tokenizer
        )
        store.append(dict(stats))
        results_by_idx[req_idx] = text
    return (
        [results_by_idx.get(i, "") for i in range(len(batch_requests))],
        first_prompt,
        first_audio_paths,
    )


def patched_omni_generate_text_batch_for_stats(
    self,
    prompts: List[Dict[str, Any]],
) -> List[str]:
    """Replace MiMoAudioProvider._omni_generate_text_batch; times each generate separately."""
    from src.models.stat_mimo_omni import get_mimo_text_tokenizer, timed_omni_generate

    if not prompts:
        return []
    if self._omni is None:
        raise RuntimeError("MiMo vllm-omni offline Omni is not initialized")

    tokenizer = get_mimo_text_tokenizer(self.model_path)
    store: List[Dict[str, Any]] = getattr(self, "_stat_records", [])
    raws: List[str] = []
    for prompt_dict in prompts:
        text, stats, _ = timed_omni_generate(
            self._omni,
            prompt_dict,
            self._omni_sampling_params,
            tokenizer,
        )
        store.append(dict(stats))
        raws.append(text)
    return raws


def build_sentence4_conversation_for_s6(
    evaluator: MCQEvaluator,
    request,
) -> Optional[list]:
    """Rebuild S4 user+system conversation for multi-turn S6 (matches evaluate.py logic)."""
    am = evaluator.audio_model
    if not isinstance(am, QwenAudioProvider):
        return None
    context_paths = request.audio_paths[:-2] if len(request.audio_paths) > 2 else []
    option1_path = request.audio_paths[-2] if len(request.audio_paths) >= 2 else None
    option2_path = request.audio_paths[-1] if len(request.audio_paths) >= 1 else None
    if not option1_path or not option2_path:
        return None
    context, situation = "", ""
    if "Context:" in request.prompt and "Situation:" in request.prompt:
        context_match = re.search(r"Context:\s*(.+?)(?:\n|$)", request.prompt, re.MULTILINE)
        situation_match = re.search(r"Situation:\s*(.+?)(?:\n|$)", request.prompt, re.MULTILINE)
        if context_match:
            context = context_match.group(1).strip()
        if situation_match:
            situation = situation_match.group(1).strip()
    prompt_name = getattr(am, "prompt_name", "base")
    eval_cfg = getattr(evaluator, "evaluator_config", {}) or {}
    system_message = get_system_message(
        prompt_name=prompt_name,
        identity_preset=eval_cfg.get("identity_preset"),
        identity=eval_cfg.get("identity"),
    )
    qwen_prompt = am._build_qwen_evaluation_prompt(
        request.prompt,
        len(context_paths),
        sentence_num=request.sentence_num,
        context=context,
        situation=situation,
    )
    content = []
    prompt_parts, _ = am._split_by_audio_tokens(qwen_prompt)
    audio_paths_ordered = list(context_paths) + [option1_path, option2_path]
    audio_idx = 0
    for i, part in enumerate(prompt_parts):
        content.append({"type": "text", "text": part})
        if i < len(prompt_parts) - 1 and audio_idx < len(audio_paths_ordered):
            audio_file = am._load_audio(audio_paths_ordered[audio_idx])
            content.append({"type": "audio", "audio": audio_file})
            audio_idx += 1
    return [
        {"role": "system", "content": [{"type": "text", "text": system_message}]},
        {"role": "user", "content": content},
    ]


def _patched_call_gemini_audio_for_stats(
    self: GeminiPortkeyAudioProvider,
    prompt: str,
    audio_file_paths: List[str],
    model: Optional[str] = None,
) -> str:
    """Timed Gemini Portkey call; append usage/latency to ``self._stat_records``."""
    import base64

    from src.models.stat_cloud_api import timed_chat_completion
    from src.utils.api_retry import call_with_api_retries

    model = model or self._model
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    for audio_file in audio_file_paths:
        audio_path = Path(audio_file)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        with open(audio_path, "rb") as f:
            audio_data = f.read()
        mime = _audio_path_to_mime(audio_path)
        audio_b64 = base64.b64encode(audio_data).decode("utf-8")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{audio_b64}"},
        })
    messages = [{"role": "user", "content": content}]
    label = getattr(self, "_stat_log_label", None)
    if label:
        _log(f"    → {label} — sending request to Portkey/Gemini ({len(audio_file_paths)} audio file(s))...")

    def create():
        return call_with_api_retries(
            lambda: self._client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            ),
            operation="Gemini Portkey API",
        )

    response, stats, _ = timed_chat_completion(
        create,
        prompt=prompt,
        audio_paths=list(audio_file_paths),
    )
    store: List[Dict[str, Any]] = getattr(self, "_stat_records", [])
    store.append(dict(stats))
    if label:
        _log(
            f"    ✓ {label} — response received "
            f"({stats.get('inference_seconds', 0):.1f}s, "
            f"in={stats.get('input_tokens_total', 0)} out={stats.get('output_tokens', 0)} tokens)"
        )

    if not response or not response.choices:
        raise ValueError("API returned empty response")
    message = response.choices[0].message
    if hasattr(message, "content") and message.content:
        return message.content
    raise ValueError("API returned response but no text content found.")


def attach_cloud_stat_wrapper(provider: Any, records: List[Dict[str, Any]]) -> None:
    """Patch cloud API providers to record per-request usage/latency."""
    provider._stat_records = records
    if isinstance(provider, GeminiPortkeyAudioProvider):
        provider._call_gemini_audio = types.MethodType(
            _patched_call_gemini_audio_for_stats, provider
        )
    else:
        raise RuntimeError(
            f"evaluate_stat cloud path unsupported provider: {type(provider).__name__}. "
            "Supported: gemini (Portkey)."
        )


def attach_stat_wrapper(provider: Any, records: List[Dict[str, Any]]) -> None:
    """Patch the provider's vLLM generate path to record per-forward stats."""
    provider._stat_records = records
    if isinstance(provider, QwenAudioProvider):
        provider._generate_batch_with_vllm = types.MethodType(
            patched_generate_batch_with_vllm_for_stats, provider
        )
    elif isinstance(provider, KimiAudioProvider):
        provider._vllm_batch_generate = types.MethodType(
            patched_kimi_vllm_batch_generate_for_stats, provider
        )
    elif isinstance(provider, FunAudioChatProvider):
        provider._vllm_batch_generate = types.MethodType(
            patched_funaudio_vllm_batch_generate_for_stats, provider
        )
    elif isinstance(provider, MiMoAudioProvider):
        provider._omni_generate_text_batch = types.MethodType(
            patched_omni_generate_text_batch_for_stats, provider
        )
    else:
        raise RuntimeError(
            f"evaluate_stat unsupported audio provider: {type(provider).__name__}. "
            "Supported: qwen, kimi, funaudio, mimo (all with --use-vllm)."
        )


def run_mcq_stats(
    evaluator: MCQEvaluator,
    ds: Any,
    num_runs: int,
    records: List[Dict[str, Any]],
    max_examples: int,
) -> Dict[str, Any]:
    """Run MCQ S4/S6 with batch size 1 (one BatchRequest per vLLM call).

    Outer loop is **exactly** ``min(max_examples, len(ds))`` iterations (dataset
    indices ``0 .. row_limit-1``). Never scans beyond that slice.
    """
    examples_evaluated = 0
    examples_skipped = 0
    forward_passes = 0

    row_limit = min(max_examples, len(ds))
    _log(f"\nOn-device MCQ stats: {row_limit} examples × {num_runs} runs (vLLM)")
    for i in range(row_limit):
        ex = ds[i]
        eid = ex.get("dataset_id", f"example_{i+1}")
        _log(
            f"\n[{i + 1}/{row_limit}] {eid}: "
            f"{ex.get('eq_scale', 'N/A')} — {ex.get('scenario_title', 'N/A')}"
        )
        ed = convert_hf_to_eval_format(ex)
        if not eval_dataset_has_complete_audio(ed):
            examples_skipped += 1
            _log("  ⚠ Skipped (incomplete audio)")
            continue
        preprocess_audio_files(evaluator, ed)

        s4_reqs = prepare_sentence_4_batch_requests(evaluator, [ed], [eid], num_runs=num_runs)
        selected_4_runs: List[str] = []
        conversations_4: List[Optional[list]] = []
        audio_paths_4: List[Optional[list]] = []
        s4_parsed_for_s6: List[Optional[dict]] = []

        for run_idx in range(num_runs):
            req = s4_reqs[run_idx]
            if not req.audio_paths:
                selected_4_runs.append("high")
                conversations_4.append(None)
                audio_paths_4.append(None)
                s4_parsed_for_s6.append(None)
                continue
            _log(f"  Run {run_idx + 1}/{num_runs} — sentence 4 (vLLM forward)...")
            n_before = len(records)
            results = evaluator.audio_model.evaluate_audio_choice_batch(
                [req], batch_info={"sentence_num": 4, "run": run_idx}
            )
            forward_passes += 1
            if len(records) > n_before:
                records[-1].update(
                    {
                        "example_id": eid,
                        "sentence_num": 4,
                        "run_idx": run_idx,
                        "eval_mode": "mcq",
                    }
                )
                rec = records[-1]
                _log(
                    f"    ✓ sentence 4 forward done "
                    f"({rec.get('inference_seconds', 0):.1f}s)"
                )
            res = results[0] if results else {}
            try:
                parsed = evaluator._parse_decision_from_dict(
                    res, sentence_num=4, method="audio-model", high_eq_option=req.high_eq_option
                )
                sel = "high" if parsed.get("correct") else "low"
            except Exception:
                sel = "high"
                parsed = {"error": "parse_failed", "correct": None}
            selected_4_runs.append(sel)
            conversations_4.append(build_sentence4_conversation_for_s6(evaluator, req))
            audio_paths_4.append(list(req.audio_paths))
            pr = dict(parsed)
            pr["selected"] = pr.get("selected_option", pr.get("selected", ""))
            s4_parsed_for_s6.append(pr)

        s6_reqs = prepare_sentence_6_batch_requests(
            evaluator, [ed], [eid], [selected_4_runs], num_runs=num_runs
        )
        use_shortened = getattr(evaluator, "evaluator_config", {}).get("s6_context_mode") == "shortened"
        uses_qwen_s6_conv = isinstance(evaluator.audio_model, QwenAudioProvider)

        for run_idx in range(num_runs):
            req = s6_reqs[run_idx]
            if not req.audio_paths:
                continue
            if use_shortened:
                prev_c = prev_r = prev_a = [None]
            else:
                if s4_parsed_for_s6[run_idx] is None:
                    continue
                if uses_qwen_s6_conv and conversations_4[run_idx] is None:
                    continue
                prev_c = [conversations_4[run_idx]] if uses_qwen_s6_conv else [None]
                prev_r = [s4_parsed_for_s6[run_idx]]
                prev_a = [audio_paths_4[run_idx]]
            _log(f"  Run {run_idx + 1}/{num_runs} — sentence 6 (vLLM forward)...")
            n_before = len(records)
            evaluator.audio_model.evaluate_audio_choice_batch(
                [req],
                previous_conversations=prev_c,
                previous_responses=prev_r,
                previous_audio_paths=prev_a,
                batch_info={"sentence_num": 6, "run": run_idx},
            )
            forward_passes += 1
            if len(records) > n_before:
                records[-1].update(
                    {
                        "example_id": eid,
                        "sentence_num": 6,
                        "run_idx": run_idx,
                        "eval_mode": "mcq",
                    }
                )
                rec = records[-1]
                _log(
                    f"    ✓ sentence 6 forward done "
                    f"({rec.get('inference_seconds', 0):.1f}s)"
                )
        examples_evaluated += 1
        _log(f"  ✓ Example {i + 1}/{row_limit} complete")

    return {
        "examples_evaluated": examples_evaluated,
        "examples_skipped": examples_skipped,
        "forward_passes": forward_passes,
        "dataset_rows_looped": row_limit,
    }


def run_mcq_cloud_stats(
    evaluator: MCQEvaluator,
    ds: Any,
    num_runs: int,
    records: List[Dict[str, Any]],
    max_examples: int,
) -> Dict[str, Any]:
    """Run MCQ S4/S6 via cloud API (one ``evaluate_audio_choice`` call per forward)."""
    examples_evaluated = 0
    examples_skipped = 0
    forward_passes = 0

    row_limit = min(max_examples, len(ds))
    total_api_calls = row_limit * num_runs * 2
    _log(
        f"\nCloud MCQ stats: {row_limit} examples × {num_runs} runs × 2 sentences "
        f"(up to {total_api_calls} sequential API calls)"
    )
    api_call_idx = 0

    for i in range(row_limit):
        ex = ds[i]
        eid = ex.get("dataset_id", f"example_{i+1}")
        _log(
            f"\n[{i + 1}/{row_limit}] {eid}: "
            f"{ex.get('eq_scale', 'N/A')} — {ex.get('scenario_title', 'N/A')}"
        )
        _log("  Preparing audio...")
        ed = convert_hf_to_eval_format(ex)
        if not eval_dataset_has_complete_audio(ed):
            examples_skipped += 1
            _log("  ⚠ Skipped (incomplete audio)")
            continue
        preprocess_audio_files(evaluator, ed)

        s4_reqs = prepare_sentence_4_batch_requests(evaluator, [ed], [eid], num_runs=num_runs)
        selected_4_runs: List[str] = []

        for run_idx in range(num_runs):
            req = s4_reqs[run_idx]
            if not req.audio_paths:
                selected_4_runs.append("high")
                continue
            api_call_idx += 1
            evaluator.audio_model._stat_log_label = (
                f"API {api_call_idx}/{total_api_calls} — sentence 4, run {run_idx + 1}/{num_runs}"
            )
            n_before = len(records)
            results = evaluator.audio_model.evaluate_audio_choice(req.prompt, req.audio_paths)
            forward_passes += 1
            if len(records) > n_before:
                records[-1].update(
                    {
                        "example_id": eid,
                        "sentence_num": 4,
                        "run_idx": run_idx,
                        "eval_mode": "mcq",
                    }
                )
            try:
                parsed = evaluator._parse_decision_from_dict(
                    results or {},
                    sentence_num=4,
                    method="audio-model",
                    high_eq_option=req.high_eq_option,
                )
                sel = "high" if parsed.get("correct") else "low"
            except Exception:
                sel = "high"
            selected_4_runs.append(sel)

        s6_reqs = prepare_sentence_6_batch_requests(
            evaluator, [ed], [eid], [selected_4_runs], num_runs=num_runs
        )

        for run_idx in range(num_runs):
            req = s6_reqs[run_idx]
            if not req.audio_paths:
                continue
            api_call_idx += 1
            evaluator.audio_model._stat_log_label = (
                f"API {api_call_idx}/{total_api_calls} — sentence 6, run {run_idx + 1}/{num_runs}"
            )
            n_before = len(records)
            evaluator.audio_model.evaluate_audio_choice(req.prompt, req.audio_paths)
            forward_passes += 1
            if len(records) > n_before:
                records[-1].update(
                    {
                        "example_id": eid,
                        "sentence_num": 6,
                        "run_idx": run_idx,
                        "eval_mode": "mcq",
                    }
                )
        examples_evaluated += 1
        _log(f"  ✓ Example {i + 1}/{row_limit} complete ({forward_passes} API calls so far)")

    if hasattr(evaluator.audio_model, "_stat_log_label"):
        delattr(evaluator.audio_model, "_stat_log_label")

    return {
        "examples_evaluated": examples_evaluated,
        "examples_skipped": examples_skipped,
        "forward_passes": forward_passes,
        "dataset_rows_looped": row_limit,
    }


def run_ser_stats(
    evaluator: SERLLMOnDeviceEvaluator | SERRawLLMEvaluator,
    examples: List[dict],
    num_runs: int,
    records: List[Dict[str, Any]],
    max_examples: int,
) -> Dict[str, Any]:
    """LLM stage for SER on ``examples`` (at most ``max_examples`` items)."""
    examples_evaluated = 0
    examples_skipped = 0
    forward_passes = 0

    for ex in examples[:max_examples]:
        eid = ex.get("dataset_id", "")
        if not evaluator.ser_example_complete(eid):
            examples_skipped += 1
            continue
        ed = convert_hf_to_eval_format(ex)

        for run_idx in range(num_runs):
            out = evaluator._create_text_prompt_sentence4(ed, eid, run_idx, num_runs)
            if out is None:
                continue
            prompt, high_eq = out
            n_before = len(records)
            texts = evaluator.audio_model.generate_text_batch([prompt])
            forward_passes += 1
            if len(records) > n_before:
                records[-1].update(
                    {
                        "example_id": eid,
                        "sentence_num": 4,
                        "run_idx": run_idx,
                        "eval_mode": "ser_text",
                    }
                )
            text = texts[0] if texts else ""
            parsed = evaluator._parse_decision_from_dict(
                {"raw_response": text}, 4, "text-model", high_eq
            )
            sel4 = "high" if parsed.get("correct") else "low"

            out6 = evaluator._create_text_prompt_sentence6(ed, sel4, eid, run_idx, num_runs)
            if out6 is None:
                continue
            p6, h6 = out6
            n_before = len(records)
            texts6 = evaluator.audio_model.generate_text_batch([p6])
            forward_passes += 1
            if len(records) > n_before:
                records[-1].update(
                    {
                        "example_id": eid,
                        "sentence_num": 6,
                        "run_idx": run_idx,
                        "eval_mode": "ser_text",
                    }
                )
        examples_evaluated += 1

    return {
        "examples_evaluated": examples_evaluated,
        "examples_skipped": examples_skipped,
        "forward_passes": forward_passes,
        "ser_examples_looped": min(len(examples), max_examples),
    }


def aggregate_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {
            "num_llm_forward_passes": 0,
            "sum_input_tokens_total": 0,
            "sum_input_tokens_text_est": 0,
            "sum_input_tokens_audio_est": 0,
            "sum_output_tokens": 0,
            "sum_inference_seconds": 0.0,
        }
    n = len(records)
    keys = (
        "input_tokens_total",
        "input_tokens_text_est",
        "input_tokens_audio_est",
        "output_tokens",
        "inference_seconds",
    )
    sums = {f"sum_{k}": sum(float(r.get(k, 0) or 0) for r in records) for k in keys}
    means = {f"mean_{k}": sums[f"sum_{k}"] / n for k in keys}
    out = {"num_llm_forward_passes": n, **sums}
    out.update(means)
    return out


def main():
    parser = argparse.ArgumentParser(description="Evaluation statistics (capped examples, prompt 001)")
    parser.add_argument("--dataset-path", type=str, required=True)
    parser.add_argument("--from-hub", action="store_true")
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="DatasetDict split name (e.g. test). If omitted, prefers test, then validation, then train.",
    )
    parser.add_argument("--token", type=str, default=None)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--output-dir", type=str, default="./evaluation_stat_results")
    parser.add_argument("--model", type=str, default="qwen")
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument(
        "--use-vllm",
        action="store_true",
        help="Required for on-device models (qwen, kimi, funaudio, mimo). Not used for gemini.",
    )
    parser.add_argument(
        "--vllm-omni-repo",
        type=str,
        default=None,
        help=(
            "[mimo only] Path to a local vllm-omni clone for message_convert.py and "
            "deploy/mimo_audio.yaml. Requires --use-vllm --model mimo."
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
            "[mimo only] Max prompts per Omni.generate() chunk in MiMoAudioProvider "
            "(default from config, usually 40). evaluate_stat still records one timed "
            "forward per prompt via the stats wrapper."
        ),
    )
    parser.add_argument("--prompt-name", type=str, default="001")
    parser.add_argument(
        "--evaluator",
        type=str,
        choices=("mcq", "ser_llm", "ser_raw_llm"),
        default="mcq",
    )
    parser.add_argument("--num-runs", type=int, default=3)
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for on-device SER (cuda/cpu); default auto",
    )
    parser.add_argument(
        "--dump-per-forward",
        action="store_true",
        help="Include every forward-pass record in the JSON (large file)",
    )
    args = parser.parse_args()

    use_cloud_api = is_cloud_api_model(args.model)
    if not use_cloud_api and not args.use_vllm:
        raise SystemExit(
            "evaluate_stat.py requires --use-vllm for on-device models, "
            "or --model gemini for Portkey/Vertex API stats."
        )

    config = load_config(args.config)

    if use_cloud_api:
        merge_cloud_provider_config(
            config,
            resolve_audio_provider(args.model),
            model_name=args.model_name,
        )

    if args.model_name:
        if "audio_models" not in config:
            config["audio_models"] = {}
        if "providers" not in config["audio_models"]:
            config["audio_models"]["providers"] = {}
        if args.model not in config["audio_models"]["providers"]:
            config["audio_models"]["providers"][args.model] = {}
        config["audio_models"]["providers"][args.model]["model_name"] = args.model_name

    if args.use_vllm:
        if "audio_models" not in config:
            config["audio_models"] = {}
        if "providers" not in config["audio_models"]:
            config["audio_models"]["providers"] = {}
        if args.model not in config["audio_models"]["providers"]:
            config["audio_models"]["providers"][args.model] = {}
        config["audio_models"]["providers"][args.model]["use_vllm"] = True
        config["audio_models"]["providers"][args.model]["require_vllm"] = True
        if args.model == "mimo":
            mimo_cfg = config["audio_models"]["providers"]["mimo"]
            if getattr(args, "vllm_omni_repo", None):
                mimo_cfg["vllm_omni_repo_path"] = args.vllm_omni_repo
            if getattr(args, "vllm_omni_deploy_config", None):
                mimo_cfg["vllm_omni_deploy_config"] = args.vllm_omni_deploy_config
            if getattr(args, "vllm_omni_max_num_seqs", None) is not None:
                mimo_cfg["vllm_omni_max_num_seqs"] = args.vllm_omni_max_num_seqs

    if args.prompt_name != "base":
        if "audio_models" not in config:
            config["audio_models"] = {}
        if "providers" not in config["audio_models"]:
            config["audio_models"]["providers"] = {}
        if args.model not in config["audio_models"]["providers"]:
            config["audio_models"]["providers"][args.model] = {}
        config["audio_models"]["providers"][args.model]["prompt_name"] = args.prompt_name

    print("Loading dataset...")
    if args.from_hub:
        loaded = load_dataset(args.dataset_path, token=args.token)
    else:
        loaded = load_from_disk(args.dataset_path)

    ds, resolved_split = resolve_to_dataset(loaded, args.split)
    n_rows = len(ds)
    print(
        f"Split has {n_rows} rows; outer loop fixed to first "
        f"{min(NUM_EXAMPLES_FIXED, n_rows)} indices only."
    )

    stat_records: List[Dict[str, Any]] = []

    if args.evaluator == "mcq":
        audio_provider = (
            resolve_audio_provider(args.model) if use_cloud_api else args.model
        )
        evaluator, _ = create_evaluator(
            "mcq",
            audio_model_provider=audio_provider,
            config=config,
            evaluator_config=None,
        )
        if not isinstance(evaluator, MCQEvaluator):
            raise RuntimeError("Expected MCQEvaluator")
        if use_cloud_api:
            if not isinstance(evaluator.audio_model, GeminiPortkeyAudioProvider):
                raise RuntimeError(
                    "evaluate_stat cloud mcq path requires GeminiPortkeyAudioProvider "
                    "(set PORTKEY_API_KEY and --model gemini)"
                )
            attach_cloud_stat_wrapper(evaluator.audio_model, stat_records)
            _log("Initialized MCQ evaluator (Gemini via Portkey)")
            _log(f"Recording stats for first {NUM_EXAMPLES_FIXED} examples, {args.num_runs} run(s) each")
            meta = run_mcq_cloud_stats(
                evaluator, ds, args.num_runs, stat_records, NUM_EXAMPLES_FIXED
            )
        else:
            supported_mcq = (
                QwenAudioProvider,
                KimiAudioProvider,
                FunAudioChatProvider,
                MiMoAudioProvider,
            )
            if not isinstance(evaluator.audio_model, supported_mcq):
                raise RuntimeError(
                    "evaluate_stat mcq path requires QwenAudioProvider, KimiAudioProvider, "
                    "FunAudioChatProvider, or MiMoAudioProvider with --use-vllm"
                )
            if isinstance(evaluator.audio_model, QwenAudioProvider) and evaluator.audio_model.vllm_llm is None:
                raise RuntimeError("Qwen evaluate_stat requires --use-vllm (vLLM init failed or not enabled)")
            if isinstance(evaluator.audio_model, KimiAudioProvider) and evaluator.audio_model._vllm_llm is None:
                raise RuntimeError("Kimi evaluate_stat requires --use-vllm (vLLM init failed or not enabled)")
            if isinstance(evaluator.audio_model, FunAudioChatProvider) and evaluator.audio_model.vllm_llm is None:
                raise RuntimeError(
                    "Fun-Audio-Chat evaluate_stat requires --use-vllm (vLLM init failed or not enabled)"
                )
            if isinstance(evaluator.audio_model, MiMoAudioProvider) and evaluator.audio_model._omni is None:
                raise RuntimeError(
                    "MiMo evaluate_stat requires --use-vllm with vllm-omni offline Omni "
                    "(init failed or not enabled). Ensure vllm-omni is installed and "
                    "MIMO_AUDIO_TOKENIZER_PATH points at a local tokenizer directory."
                )
            attach_stat_wrapper(evaluator.audio_model, stat_records)
            _log(f"Initialized MCQ evaluator ({type(evaluator.audio_model).__name__}, vLLM)")
            meta = run_mcq_stats(
                evaluator, ds, args.num_runs, stat_records, NUM_EXAMPLES_FIXED
            )
    else:
        if use_cloud_api:
            raise SystemExit("ser_llm / ser_raw_llm are on-device only; use --evaluator mcq with --model gemini")
        eval_cfg = {
            "prompt_name": args.prompt_name,
            "device": args.device,
        }
        cls = SERLLMOnDeviceEvaluator if args.evaluator == "ser_llm" else SERRawLLMEvaluator
        evaluator = cls(audio_model_provider=args.model, config={**config, "evaluator_config": eval_cfg})
        if not isinstance(evaluator.audio_model, QwenAudioProvider):
            raise RuntimeError("SER path requires Qwen vLLM (QwenAudioProvider)")
        attach_stat_wrapper(evaluator.audio_model, stat_records)
        print(
            f"On-device SER prebuild (untimed), first {NUM_EXAMPLES_FIXED} dataset rows only..."
        )
        ser_rows = evaluator.prebuild_first_n_complete_from_dataset(
            ds, NUM_EXAMPLES_FIXED
        )
        print(f"SER ready for {len(ser_rows)} examples (skipped incomplete rows).")
        meta = run_ser_stats(
            evaluator, ser_rows, args.num_runs, stat_records, NUM_EXAMPLES_FIXED
        )

    summary: Dict[str, Any] = {
        "dataset_path": args.dataset_path,
        "from_hub": args.from_hub,
        "dataset_split_resolved": resolved_split,
        "split_cli": args.split,
        "num_examples_in_split": n_rows,
        "num_examples_cap": NUM_EXAMPLES_FIXED,
        "evaluator": args.evaluator,
        "prompt_name": "api" if use_cloud_api else args.prompt_name,
        "num_runs": args.num_runs,
        "num_examples_evaluated": meta.get("examples_evaluated"),
        "model": args.model,
        "model_name": args.model_name,
        "evaluation_type": "api" if use_cloud_api else "on_device",
        "meta": meta,
        "aggregates": aggregate_records(stat_records),
    }
    if args.dump_per_forward:
        summary["per_forward_records"] = stat_records

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.from_hub:
        ds_name = args.dataset_path.replace("/", "_").replace("-", "_")
    else:
        ds_name = Path(args.dataset_path).name
    mn = (args.model_name or args.model).split("/")[-1].lower()
    if "@" in mn:
        mn = mn.split("@", 1)[-1]
    prompt_tag = "api" if use_cloud_api else args.prompt_name
    out_path = out_dir / f"{ds_name}_{mn}_{prompt_tag}_{args.evaluator}_stat_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({"wrote": str(out_path), "aggregates": summary["aggregates"], "meta": meta}, indent=2))


if __name__ == "__main__":
    main()
