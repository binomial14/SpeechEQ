"""Timed vLLM-Omni ``Omni.generate`` stats for MiMo-Audio (evaluate_stat).

Times only the ``Omni.generate`` call. Text vs audio input tokens are estimated
by splitting the templated prompt on MiMo audio placeholders
(``<|sosp|><|empty|><|eosp|>`` from ``message_convert.preprocess_input`` for wav paths).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from src.models.mimo_omni_offline import parse_omni_text_outputs

_MIMO_AUDIO_PLACEHOLDER = "<|sosp|><|empty|><|eosp|>"
_TEXT_TOKENIZER_CACHE: Dict[str, Any] = {}


def _split_mimo_prompt_text_segments(templated_prompt: str) -> List[str]:
    if _MIMO_AUDIO_PLACEHOLDER in templated_prompt:
        return [p for p in templated_prompt.split(_MIMO_AUDIO_PLACEHOLDER) if p]
    return [templated_prompt]


def estimate_input_text_token_count(tokenizer, templated_prompt: str) -> int:
    """Sum token counts of text segments (audio placeholders removed)."""
    if tokenizer is None:
        return 0
    total = 0
    for seg in _split_mimo_prompt_text_segments(templated_prompt):
        ids = tokenizer.encode(seg, add_special_tokens=False)
        total += len(ids)
    return total


def get_mimo_text_tokenizer(model_path: str):
    """Lazy-load the MiMo text tokenizer for prompt token estimates."""
    key = model_path or ""
    if key in _TEXT_TOKENIZER_CACHE:
        return _TEXT_TOKENIZER_CACHE[key]
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    _TEXT_TOKENIZER_CACHE[key] = tok
    return tok


def extract_stats_from_omni_outputs(
    omni_outputs: List[Any],
    batch_size: int,
    templated_prompt: str,
    tokenizer,
) -> Dict[str, Any]:
    """Build token stats from one ``Omni.generate`` result (text stage)."""
    request_output = None
    for stage_output in omni_outputs:
        if getattr(stage_output, "final_output_type", None) != "text":
            continue
        request_output = getattr(stage_output, "request_output", None)
        if request_output is not None:
            break

    n_out = 0
    n_prompt: Optional[int] = None
    if request_output is not None:
        pt_ids = getattr(request_output, "prompt_token_ids", None)
        if pt_ids is not None:
            n_prompt = len(pt_ids)
        enc_pt = getattr(request_output, "encoder_prompt_token_ids", None)
        if enc_pt is not None:
            n_prompt = (n_prompt or 0) + len(enc_pt)
        out0 = request_output.outputs[0] if request_output.outputs else None
        if out0 is not None:
            tok = getattr(out0, "token_ids", None)
            if tok is not None:
                n_out = len(tok)
            else:
                text = getattr(out0, "text", "") or ""
                if text and tokenizer is not None:
                    n_out = len(tokenizer.encode(text, add_special_tokens=False))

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


def timed_omni_generate(
    omni: Any,
    prompt_dict: Dict[str, Any],
    sampling_params: List[Any],
    tokenizer,
) -> Tuple[str, Dict[str, Any], float]:
    """Run ``Omni.generate`` for one prompt; time only the generate call."""
    t0 = time.perf_counter()
    omni_outputs = omni.generate(
        [prompt_dict],
        sampling_params,
        use_tqdm=False,
    )
    elapsed = time.perf_counter() - t0
    templated = prompt_dict.get("prompt", "") or ""
    text = parse_omni_text_outputs(omni_outputs, 1)[0]
    stats = extract_stats_from_omni_outputs(omni_outputs, 1, templated, tokenizer)
    stats["inference_seconds"] = elapsed
    return text, stats, elapsed
