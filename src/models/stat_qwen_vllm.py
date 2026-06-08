"""Helpers for timed vLLM generation and token statistics (evaluate_stat).

Times only the vLLM ``generate`` call. Splits templated multimodal prompt strings
into text segments (between model-specific audio placeholders) to estimate input
text vs audio token counts:
``audio_tokens = max(0, prompt_total - sum(segment token counts))``.

Supported placeholder patterns: Qwen2.5/3-Omni, Fun-Audio-Chat, Kimi-Audio.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

from vllm import SamplingParams


# Ordered by specificity; first match wins for the split separator.
_AUDIO_PLACEHOLDER_PATTERNS = (
    "<|im_media_begin|><|im_kimia_text_blank|><|im_media_end|>",  # Kimi vLLM
    "<|audio_bos|><|AUDIO|><|audio_eos|>",  # Qwen2.5-Omni / Fun-Audio-Chat vLLM
    "<|audio_start|><|audio_pad|><|audio_end|>",  # Qwen3-Omni
)


def _split_templated_prompt_text_segments(templated_prompt: str) -> List[str]:
    """Split prompt string into text-only segments between audio placeholders."""
    for pattern in _AUDIO_PLACEHOLDER_PATTERNS:
        if pattern in templated_prompt:
            return [p for p in templated_prompt.split(pattern) if p]
    return [templated_prompt]


def estimate_input_text_token_count(tokenizer, templated_prompt: str) -> int:
    """Sum token counts of text segments (audio placeholders removed)."""
    total = 0
    for seg in _split_templated_prompt_text_segments(templated_prompt):
        ids = tokenizer.encode(seg, add_special_tokens=False)
        total += len(ids)
    return total


def _extract_stats_from_output(
    output: Any,
    tokenizer,
    templated_prompt: str,
) -> Dict[str, Any]:
    n_out = 0
    out0 = output.outputs[0] if output.outputs else None
    if out0 is not None:
        tok = getattr(out0, "token_ids", None)
        if tok is not None:
            n_out = len(tok)
        else:
            # vLLM may expose cumulative logprobs length or text-only fallback
            text = getattr(out0, "text", "") or ""
            if text:
                n_out = len(tokenizer.encode(text, add_special_tokens=False))

    pt_ids = getattr(output, "prompt_token_ids", None)
    n_prompt = len(pt_ids) if pt_ids is not None else None

    n_text_est = estimate_input_text_token_count(tokenizer, templated_prompt)
    if n_prompt is not None:
        n_audio_est = max(0, n_prompt - n_text_est)
    else:
        n_audio_est = 0
        n_prompt = n_text_est

    return {
        "input_tokens_total": n_prompt,
        "input_tokens_text_est": n_text_est,
        "input_tokens_audio_est": n_audio_est,
        "output_tokens": n_out,
    }


def timed_vllm_generate_multimodal(
    vllm_llm: Any,
    input_dict: Dict[str, Any],
    sampling_params: SamplingParams,
    tokenizer,
) -> Tuple[str, Dict[str, Any], float]:
    """Run vLLM generate for one multimodal input; time only ``generate``."""
    t0 = time.perf_counter()
    try:
        outputs = vllm_llm.generate(
            [input_dict],
            sampling_params=sampling_params,
        )
    except TypeError:
        outputs = vllm_llm.generate(
            prompts=[input_dict],
            sampling_params=sampling_params,
        )
    elapsed = time.perf_counter() - t0
    out = outputs[0]
    text = out.outputs[0].text if out.outputs else ""
    templated = input_dict.get("prompt", "")
    stats = _extract_stats_from_output(out, tokenizer, templated)
    stats["inference_seconds"] = elapsed
    return text, stats, elapsed


def timed_vllm_generate_text_only(
    vllm_llm: Any,
    templated_prompt: str,
    sampling_params: SamplingParams,
    tokenizer,
) -> Tuple[str, Dict[str, Any], float]:
    """Run vLLM generate for a single text prompt (already chat-templated string)."""
    t0 = time.perf_counter()
    try:
        outputs = vllm_llm.generate(
            [templated_prompt],
            sampling_params=sampling_params,
        )
    except TypeError:
        outputs = vllm_llm.generate(
            prompts=[templated_prompt],
            sampling_params=sampling_params,
        )
    elapsed = time.perf_counter() - t0
    out = outputs[0]
    text = out.outputs[0].text if out.outputs else ""
    n_text_est = estimate_input_text_token_count(tokenizer, templated_prompt)
    n_out = 0
    out0 = out.outputs[0] if out.outputs else None
    if out0 is not None:
        tok = getattr(out0, "token_ids", None)
        if tok is not None:
            n_out = len(tok)
        else:
            t = getattr(out0, "text", "") or ""
            if t:
                n_out = len(tokenizer.encode(t, add_special_tokens=False))
    pt_ids = getattr(out, "prompt_token_ids", None)
    n_prompt = len(pt_ids) if pt_ids is not None else n_text_est
    stats = {
        "input_tokens_total": n_prompt,
        "input_tokens_text_est": n_text_est,
        "input_tokens_audio_est": max(0, n_prompt - n_text_est),
        "output_tokens": n_out,
        "inference_seconds": elapsed,
    }
    return text, stats, elapsed


def make_sampling_params(max_tokens: int = 1024, temperature: float = 0.8) -> SamplingParams:
    return SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=None)


def get_vllm_tokenizer(vllm_llm: Any):
    """Return the tokenizer backing a mainline ``LLM`` instance."""
    if hasattr(vllm_llm, "get_tokenizer"):
        return vllm_llm.get_tokenizer()
    llm_engine = getattr(vllm_llm, "llm_engine", None)
    if llm_engine is not None and hasattr(llm_engine, "get_tokenizer"):
        return llm_engine.get_tokenizer()
    raise RuntimeError("Could not resolve tokenizer from vLLM LLM instance")
