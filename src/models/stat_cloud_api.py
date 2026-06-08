"""Timed cloud API completions for evaluate_stat (Gemini via Portkey, OpenAI audio)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _usage_value(usage: Any, key: str) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        return int(usage.get(key) or 0)
    return int(getattr(usage, key, None) or 0)


def estimate_text_tokens(prompt: str) -> int:
    """Rough text token estimate when the API does not split modalities."""
    if not prompt:
        return 0
    return max(1, len(prompt) // 4)


def estimate_audio_tokens_from_paths(audio_paths: List[str]) -> int:
    """Heuristic audio input tokens from file sizes (used only to fill the audio bucket)."""
    total_bytes = 0
    for p in audio_paths:
        path = Path(p)
        if path.is_file():
            total_bytes += path.stat().st_size
    if total_bytes <= 0:
        return 0
    # ~32 bytes per token is a coarse upper-bound style heuristic for compressed audio payloads
    return max(0, total_bytes // 32)


def extract_usage_stats(
    response: Any,
    prompt: str,
    audio_paths: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Build stat record fields from an OpenAI-compatible chat completion response."""
    usage = getattr(response, "usage", None)
    if usage is None and hasattr(response, "model_dump"):
        dumped = response.model_dump()
        usage = dumped.get("usage") if isinstance(dumped, dict) else None

    prompt_tokens = _usage_value(usage, "prompt_tokens")
    completion_tokens = _usage_value(usage, "completion_tokens")
    total_tokens = _usage_value(usage, "total_tokens")
    if prompt_tokens <= 0 and total_tokens > 0:
        prompt_tokens = max(0, total_tokens - completion_tokens)

    text_est = estimate_text_tokens(prompt)
    if prompt_tokens > 0:
        audio_est = max(0, prompt_tokens - text_est)
    else:
        audio_est = estimate_audio_tokens_from_paths(audio_paths or [])
        prompt_tokens = text_est + audio_est

    return {
        "input_tokens_total": prompt_tokens,
        "input_tokens_text_est": text_est,
        "input_tokens_audio_est": audio_est,
        "output_tokens": completion_tokens,
    }


def timed_chat_completion(
    create_fn,
    *,
    prompt: str,
    audio_paths: Optional[List[str]] = None,
) -> Tuple[Any, Dict[str, Any], float]:
    """Time a single chat.completions.create call and return (response, stats, elapsed)."""
    t0 = time.perf_counter()
    response = create_fn()
    elapsed = time.perf_counter() - t0
    stats = extract_usage_stats(response, prompt, audio_paths)
    stats["inference_seconds"] = elapsed
    return response, stats, elapsed
