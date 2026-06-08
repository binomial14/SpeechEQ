"""Helpers for MiMo-Audio offline inference via vLLM-Omni ``Omni.generate``.

Prompt formatting follows the official vllm-omni example:
``examples/offline_inference/mimo_audio/message_convert.py``.
"""

from __future__ import annotations

import json
import os
import sys

import yaml

from typing import Any, Dict, List, Optional, Tuple

_OMNI_SEED = 42
_DEFAULT_AUDIO_TOKENIZER_REPO = "XiaomiMiMo/MiMo-Audio-Tokenizer"
# Align with Qwen/Kimi/FunAudio mainline vLLM and upstream mimo_audio.yaml.
_DEFAULT_MAX_NUM_BATCHED_TOKENS = 8192
_DEFAULT_MAX_MODEL_LEN = 8192
_MESSAGE_CONVERT: Any = None
_RESOLVED_TOKENIZER_PATH: Optional[str] = None


def ensure_audio_tokenizer_path(tokenizer_path: Optional[str] = None) -> str:
    """Resolve MiMo audio tokenizer to a local directory for vLLM-Omni workers.

    vLLM-Omni checks ``os.path.exists(MIMO_AUDIO_TOKENIZER_PATH)`` in child
    processes, so a HuggingFace repo ID alone is not enough — download first.
    """
    global _RESOLVED_TOKENIZER_PATH
    if _RESOLVED_TOKENIZER_PATH and os.path.isdir(_RESOLVED_TOKENIZER_PATH):
        os.environ["MIMO_AUDIO_TOKENIZER_PATH"] = _RESOLVED_TOKENIZER_PATH
        return _RESOLVED_TOKENIZER_PATH

    candidate = (
        (tokenizer_path or "").strip()
        or os.environ.get("MIMO_AUDIO_TOKENIZER_PATH", "").strip()
        or _DEFAULT_AUDIO_TOKENIZER_REPO
    )
    if os.path.isdir(candidate):
        local_path = os.path.abspath(candidate)
    else:
        repo_id = candidate
        print(f"  Downloading MiMo audio tokenizer from Hugging Face: {repo_id}")
        try:
            from vllm_omni.model_executor.model_loader.weight_utils import (
                download_weights_from_hf_specific,
            )

            local_path = download_weights_from_hf_specific(
                model_name_or_path=repo_id,
                cache_dir=None,
                allow_patterns=["*"],
                require_all=True,
            )
        except Exception as e:
            try:
                from huggingface_hub import snapshot_download

                local_path = snapshot_download(repo_id=repo_id, repo_type="model")
            except Exception as inner:
                raise RuntimeError(
                    "Could not resolve MiMo audio tokenizer to a local path.\n"
                    f"  Requested: {candidate}\n"
                    "vLLM-Omni requires MIMO_AUDIO_TOKENIZER_PATH to point at an "
                    "existing directory (not a bare HuggingFace repo ID).\n"
                    "Fix options:\n"
                    "  1) Pre-download: hf download XiaomiMiMo/MiMo-Audio-Tokenizer "
                    "--local-dir /path/to/MiMo-Audio-Tokenizer\n"
                    "  2) Set tokenizer_path in config.yaml to that local directory\n"
                    "  3) Export MIMO_AUDIO_TOKENIZER_PATH=/path/to/MiMo-Audio-Tokenizer\n"
                    f"Underlying errors: {e}; {inner}"
                ) from inner
        local_path = os.path.abspath(local_path)
        if not os.path.isdir(local_path):
            raise RuntimeError(
                f"Downloaded MiMo audio tokenizer is not a directory: {local_path}"
            )

    os.environ["MIMO_AUDIO_TOKENIZER_PATH"] = local_path
    _RESOLVED_TOKENIZER_PATH = local_path
    print(f"  MIMO_AUDIO_TOKENIZER_PATH={local_path}")
    return local_path


def resolve_vllm_omni_repo_root(vllm_omni_repo_path: Optional[str] = None) -> Optional[str]:
    """Return the vllm-omni source/package root for asset lookup."""
    if vllm_omni_repo_path:
        repo_root = os.path.abspath(vllm_omni_repo_path)
        if not os.path.isdir(repo_root):
            raise RuntimeError(f"vllm-omni repo path does not exist: {repo_root}")
        return repo_root
    try:
        import vllm_omni  # type: ignore

        pkg_file = getattr(vllm_omni, "__file__", None)
        if pkg_file:
            return os.path.dirname(os.path.dirname(os.path.abspath(pkg_file)))
    except Exception:
        pass
    return None


def _speecheq_cache_dir() -> str:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cache = os.path.join(root, ".cache", "vllm_omni")
    os.makedirs(cache, exist_ok=True)
    return cache


def resolve_base_deploy_config(
    deploy_override: Optional[str] = None,
    vllm_omni_repo_path: Optional[str] = None,
) -> str:
    """Resolve upstream ``vllm_omni/deploy/mimo_audio.yaml`` (max_num_seqs: 1)."""
    candidates: List[str] = []
    if deploy_override:
        candidates.append(deploy_override)
    repo_root = resolve_vllm_omni_repo_root(vllm_omni_repo_path)
    if repo_root:
        candidates.extend([
            os.path.join(repo_root, "vllm_omni", "deploy", "mimo_audio.yaml"),
            os.path.join(repo_root, "deploy", "mimo_audio.yaml"),
        ])
    try:
        import vllm_omni  # type: ignore

        pkg_dir = os.path.dirname(os.path.abspath(vllm_omni.__file__))
        candidates.append(os.path.join(pkg_dir, "deploy", "mimo_audio.yaml"))
    except Exception:
        pass
    deploy_path = next((p for p in candidates if os.path.isfile(p)), None)
    if not deploy_path:
        raise RuntimeError(
            "Could not locate vllm-omni deploy config (mimo_audio.yaml).\n"
            f"Tried: {candidates or ['<none>']}\n"
            "Fix options:\n"
            "  1) pip install -e /path/to/vllm-omni clone\n"
            "  2) Pass vllm_omni_repo_path in config or --vllm-omni-repo\n"
            "  3) Pass vllm_omni_deploy_config / --vllm-omni-deploy-config explicitly."
        )
    return deploy_path


def prepare_batched_deploy_config(
    max_num_seqs: int = 40,
    *,
    max_num_batched_tokens: Optional[int] = None,
    max_model_len: Optional[int] = None,
    base_deploy_path: Optional[str] = None,
    vllm_omni_repo_path: Optional[str] = None,
) -> str:
    """Return a deploy YAML tuned for SpeechEQ offline batching.

    Parallelism comes from ``max_num_seqs`` (many short MCQ requests per wave).
    Per-sequence length stays bounded via ``max_num_batched_tokens`` /
    ``max_model_len`` at 8192 — same ballpark as Qwen/Kimi/FunAudio vLLM init.

    When ``max_num_seqs <= 1`` and batched-token/model-len overrides are unset,
    returns the upstream deploy yaml unchanged (serial, lowest memory).
    """
    if max_num_seqs < 1:
        raise ValueError(f"max_num_seqs must be >= 1, got {max_num_seqs}")

    batched_tokens = (
        max_num_batched_tokens
        if max_num_batched_tokens is not None
        else _DEFAULT_MAX_NUM_BATCHED_TOKENS
    )
    model_len = max_model_len if max_model_len is not None else _DEFAULT_MAX_MODEL_LEN

    if max_num_seqs <= 1 and max_num_batched_tokens is None and max_model_len is None:
        return resolve_base_deploy_config(
            deploy_override=base_deploy_path,
            vllm_omni_repo_path=vllm_omni_repo_path,
        )

    cache_path = os.path.join(
        _speecheq_cache_dir(),
        f"mimo_audio_max_seqs_{max_num_seqs}_tokens_{batched_tokens}_len_{model_len}.yaml",
    )
    if os.path.isfile(cache_path):
        return cache_path

    base_path = base_deploy_path or resolve_base_deploy_config(
        vllm_omni_repo_path=vllm_omni_repo_path
    )
    with open(base_path, encoding="utf-8") as f:
        deploy = yaml.safe_load(f)

    stages = deploy.get("stages") or []
    for stage in stages:
        stage["max_num_seqs"] = max_num_seqs
        stage["max_num_batched_tokens"] = batched_tokens
        stage["max_model_len"] = model_len

    with open(cache_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(deploy, f, default_flow_style=False, sort_keys=False)

    print(
        f"  Prepared batched MiMo deploy config: max_num_seqs={max_num_seqs}, "
        f"max_num_batched_tokens={batched_tokens}, max_model_len={model_len} "
        f"-> {cache_path}"
    )
    return cache_path


def resolve_deploy_config(
    deploy_override: Optional[str] = None,
    vllm_omni_repo_path: Optional[str] = None,
    *,
    max_num_seqs: Optional[int] = None,
    max_num_batched_tokens: Optional[int] = None,
    max_model_len: Optional[int] = None,
) -> str:
    """Resolve deploy config for offline ``Omni`` init.

    When ``max_num_seqs > 1`` (default 80), patches the upstream vllm-omni yaml
    for parallel batching with Kimi/Qwen-like token limits (8192). An explicit
    ``deploy_override`` is used as-is without patching.
    """
    if deploy_override:
        path = os.path.abspath(deploy_override)
        if not os.path.isfile(path):
            raise RuntimeError(f"vllm-omni deploy config does not exist: {path}")
        return path
    if max_num_seqs is None:
        max_num_seqs = 40
    return prepare_batched_deploy_config(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        vllm_omni_repo_path=vllm_omni_repo_path,
    )


def resolve_message_convert_dir(
    vllm_omni_repo_path: Optional[str] = None,
) -> str:
    """Return the directory containing ``message_convert.py``."""
    candidates: List[str] = []
    repo_root = resolve_vllm_omni_repo_root(vllm_omni_repo_path)
    if repo_root:
        candidates.append(
            os.path.join(repo_root, "examples", "offline_inference", "mimo_audio")
        )
    deploy_parent = None
    try:
        import vllm_omni  # type: ignore

        pkg_dir = os.path.dirname(os.path.abspath(vllm_omni.__file__))
        deploy_parent = os.path.dirname(pkg_dir)
        candidates.append(
            os.path.join(deploy_parent, "examples", "offline_inference", "mimo_audio")
        )
    except Exception:
        pass

    example_dir = next(
        (p for p in candidates if os.path.isfile(os.path.join(p, "message_convert.py"))),
        None,
    )
    if not example_dir:
        raise RuntimeError(
            "Could not locate vllm-omni message_convert.py.\n"
            f"Tried: {candidates or ['<none>']}\n"
            "Install vllm-omni from source or pass --vllm-omni-repo."
        )
    return example_dir


def load_message_convert(tokenizer_path: str, vllm_omni_repo_path: Optional[str] = None):
    """Import and return vllm-omni's ``message_convert`` module (cached)."""
    global _MESSAGE_CONVERT
    if _MESSAGE_CONVERT is not None:
        return _MESSAGE_CONVERT

    ensure_audio_tokenizer_path(tokenizer_path)
    example_dir = resolve_message_convert_dir(vllm_omni_repo_path)
    if example_dir not in sys.path:
        sys.path.insert(0, example_dir)

    import message_convert  # type: ignore

    _MESSAGE_CONVERT = message_convert
    return message_convert


def build_audio_understanding_prompt(
    wav_path: str,
    question_text: str,
    *,
    thinking: bool = False,
    tokenizer_path: str,
    vllm_omni_repo_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Build an Omni prompt dict for single-audio understanding (S4 / single-turn S6)."""
    mc = load_message_convert(tokenizer_path, vllm_omni_repo_path)
    segs = mc.get_audio_understanding_sft_prompt(
        wav_path, question_text, thinking=thinking
    )
    return {
        "prompt": mc.to_prompt(segs),
        "multi_modal_data": {"audio": [mc.get_audio_data(wav_path)]},
    }


def build_s2t_multiturn_prompt(
    message_list: List[Dict[str, Any]],
    audio_wav_paths: List[str],
    *,
    thinking: bool = False,
    tokenizer_path: str,
    vllm_omni_repo_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Build an Omni prompt dict for multi-turn speech-to-text dialogue (S6)."""
    mc = load_message_convert(tokenizer_path, vllm_omni_repo_path)
    segs = mc.get_s2t_dialogue_sft_multiturn_prompt(message_list, thinking=thinking)
    return {
        "prompt": mc.to_prompt(segs),
        "multi_modal_data": {
            "audio": [mc.get_audio_data(p) for p in audio_wav_paths],
        },
    }


def make_sampling_params_list(max_new_tokens: int) -> List[Any]:
    """Thinker + code2wav sampling params matching vllm-omni end2end defaults."""
    from vllm import SamplingParams

    thinker = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=int(max_new_tokens),
        seed=_OMNI_SEED,
        logit_bias={},
        repetition_penalty=1.1,
    )
    code2wav = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=4096 * 16,
        seed=_OMNI_SEED,
        detokenize=True,
        repetition_penalty=1.1,
    )
    return [thinker, code2wav]


def parse_omni_text_outputs(omni_outputs: List[Any], batch_size: int) -> List[str]:
    """Map ``Omni.generate`` outputs back to batch indices via request_id prefix."""
    raws = [""] * batch_size
    for stage_output in omni_outputs:
        if getattr(stage_output, "final_output_type", None) != "text":
            continue
        output = stage_output.request_output
        request_id = getattr(output, "request_id", "") or ""
        try:
            idx = int(str(request_id).split("_", 1)[0])
        except (ValueError, IndexError):
            continue
        if idx < 0 or idx >= batch_size:
            continue
        try:
            text = output.outputs[0].text or ""
        except (AttributeError, IndexError):
            text = ""
        text = str(text)
        if "<chinese>" in text or "<english>" in text:
            text = text.replace("<chinese>", "").replace("<english>", "").strip()
        if text.strip():
            raws[idx] = text
    return raws


def assistant_text_from_prev_response(prev_resp: Any) -> str:
    """Format S4 assistant turn for S6 multiturn."""
    if isinstance(prev_resp, dict):
        selected = prev_resp.get("selected_option") or prev_resp.get("selected") or ""
        reasoning = prev_resp.get("reasoning", "")
        return json.dumps({"selected": selected, "reasoning": reasoning}, ensure_ascii=False)
    if isinstance(prev_resp, str) and prev_resp:
        return prev_resp
    return json.dumps({"selected": "option1", "reasoning": ""})
