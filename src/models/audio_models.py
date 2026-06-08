"""Audio model providers for evaluation (AudioFlamingo, Qwen, OpenAI, etc.)."""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Tuple
import base64
import json
import os
import re
from pathlib import Path

from src.utils.helpers import extract_json_from_response


# Qwen-style audio token patterns recognised across providers.
QWEN_AUDIO_PATTERN_25 = "<|audio_bos|><|AUDIO|><|audio_eos|>"
QWEN_AUDIO_PATTERN_3 = "<|audio_start|><|audio_pad|><|audio_end|>"


def split_qwen_audio_tokens(text: str) -> Tuple[List[str], Optional[str]]:
    """Split a Qwen-style prompt by audio-token placeholders.

    Returns (parts, pattern_used) where:
    - parts: list of text segments with the audio placeholders removed.
    - pattern_used: "25", "3", or None when no audio placeholders are present.
    """
    has_25 = QWEN_AUDIO_PATTERN_25 in text
    has_3 = QWEN_AUDIO_PATTERN_3 in text
    if has_25 and has_3:
        return text.split(QWEN_AUDIO_PATTERN_25), "25"
    if has_25:
        return text.split(QWEN_AUDIO_PATTERN_25), "25"
    if has_3:
        return text.split(QWEN_AUDIO_PATTERN_3), "3"
    return [text], None


def count_qwen_audio_tokens(text: str) -> int:
    """Count Qwen-style audio token placeholders (both 2.5 and 3 patterns)."""
    return text.count(QWEN_AUDIO_PATTERN_25) + text.count(QWEN_AUDIO_PATTERN_3)


_KIMI_REPETITION_MARKERS = (
    "<|im_msg_end|>",
    "<|reserved_token_5|>",
    "<|im_end|>",
    "<|endoftext|>",
)


def truncate_to_first_json(text: str, max_chars: int = 6000) -> str:
    """Return the text up to and including the FIRST balanced top-level JSON object.

    Useful when an LLM emits a clean JSON object and then continues with garbage
    (e.g. Kimi-Audio sometimes loops `<|im_msg_end|>` and re-emits the same JSON
    until `max_new_tokens` is exhausted). If no balanced object is found, we
    strip known special-token repetition markers and clamp to `max_chars` so
    downstream logs stay readable.
    """
    if not text:
        return text or ""
    brace_count = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == '{':
            if brace_count == 0:
                start = i
            brace_count += 1
        elif ch == '}':
            brace_count -= 1
            if brace_count == 0 and start >= 0:
                return text[: i + 1]
    cleaned = text
    for marker in _KIMI_REPETITION_MARKERS:
        cleaned = cleaned.replace(marker, "")
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars]
    return cleaned


def parse_mcq_response(response: str) -> Dict[str, Any]:
    """Parse an MCQ audio-LLM response and extract a {selected, reasoning, raw_response} dict.

    Shared across providers. Priority:
    1. Find JSON object(s) with a `selected` field; prefer the LAST one (most recent for chatty models).
    2. Fall back to explicit selection statements in `reasoning` text.
    3. Fall back to simple `option 1 / option 2` mentions in the response tail.

    Returns a dict with keys `selected` (one of "option1", "option2", or "ERROR"), `reasoning`,
    `raw_response`, and optionally `error`.
    """

    def normalize_selected(selected_str: str) -> Optional[str]:
        if not selected_str:
            return None
        selected = selected_str.strip().lower()
        option1_mentions = list(re.finditer(r'\boption\s*[:\-_\s]*1\b', selected, re.IGNORECASE))
        option2_mentions = list(re.finditer(r'\boption\s*[:\-_\s]*2\b', selected, re.IGNORECASE))
        if len(option1_mentions) > 0 and len(option2_mentions) > 0:
            return None
        if selected in ["option1", "option 1", "option-1", "option_1", "option1.", "option 1."]:
            return "option1"
        if selected in ["option2", "option 2", "option-2", "option_2", "option2.", "option 2."]:
            return "option2"
        option_matches = list(re.finditer(r'\boption\s*[:\-_\s]*([12])(?:\s|$|[^\d])', selected, re.IGNORECASE))
        if option_matches:
            last_match = option_matches[-1]
            num = last_match.group(1)
            after_match = selected[last_match.end():]
            if not after_match or not after_match[0].isdigit():
                return f"option{num}"
        standalone_num = re.match(r'^\s*([12])\s*\.?\s*$', selected)
        if standalone_num:
            return f"option{standalone_num.group(1)}"
        return None

    all_json_candidates: List[Tuple[int, Dict[str, Any]]] = []
    brace_count = 0
    json_start = -1
    for i, char in enumerate(response or ""):
        if char == '{':
            if brace_count == 0:
                json_start = i
            brace_count += 1
        elif char == '}':
            brace_count -= 1
            if brace_count == 0 and json_start >= 0:
                try:
                    decision = json.loads(response[json_start:i + 1])
                    if isinstance(decision, dict) and "selected" in decision:
                        all_json_candidates.append((json_start, decision))
                except json.JSONDecodeError:
                    pass
                json_start = -1

    if not all_json_candidates:
        json_patterns = [
            r'\{[^{}]*(?:"selected"[^{}]*"reasoning"|"reasoning"[^{}]*"selected")[^{}]*\}',
            r'\{[^{}]*"selected"[^{}]*\}',
        ]
        for pattern in json_patterns:
            for match in re.finditer(pattern, response or "", re.DOTALL):
                try:
                    decision = json.loads(match.group())
                    if isinstance(decision, dict) and "selected" in decision:
                        all_json_candidates.append((match.start(), decision))
                except (json.JSONDecodeError, Exception):
                    continue

    all_json_candidates.sort(key=lambda x: x[0], reverse=True)
    for _, decision in all_json_candidates:
        selected_raw = decision.get("selected", "")
        reasoning = (decision.get("reasoning") or "").strip()
        if selected_raw:
            selected_normalized = normalize_selected(str(selected_raw))
            if selected_normalized:
                return {
                    "selected": selected_normalized,
                    "reasoning": reasoning,
                    "raw_response": response,
                }
            return {
                "selected": "ERROR",
                "reasoning": reasoning if reasoning else str(selected_raw),
                "raw_response": response,
                "error": f"Ambiguous or invalid selection in 'selected' field: '{selected_raw}'",
            }

    reasoning_text = ""
    for pattern in [
        r'"reasoning"\s*:\s*"([^"]*)"',
        r"\"reasoning\"\s*:\s*'([^']*)'",
        r'reasoning[:\s]+([^\n}]+)',
    ]:
        matches = list(re.finditer(pattern, response or "", re.IGNORECASE | re.DOTALL))
        if matches:
            reasoning_text = matches[-1].group(1).strip()
            break
    if not reasoning_text:
        reasoning_text = (response or "")[-1000:].strip()

    reasoning_lower = reasoning_text.lower()
    explicit_patterns = [
        r'\b(?:select|choose|pick|prefer|decide\s+on)\s+option\s*[:\-_\s]*([12])\b',
        r'\boption\s*[:\-_\s]*([12])\s+(?:is|seems|appears|would\s+be|should\s+be)\s+(?:better|more|appropriate|suitable)',
        r'\b(?:better|more|appropriate|suitable)\s+option\s*[:\-_\s]*([12])\b',
    ]
    for pattern in explicit_patterns:
        matches = list(re.finditer(pattern, reasoning_lower, re.IGNORECASE))
        if matches:
            num = matches[-1].group(1)
            if num in ("1", "2"):
                return {
                    "selected": f"option{num}",
                    "reasoning": reasoning_text,
                    "raw_response": response,
                }

    response_tail = (response or "")[-500:].lower()
    option2_mentions = list(re.finditer(r'\boption\s*[:\-_\s]*2\b', response_tail, re.IGNORECASE))
    option1_mentions = list(re.finditer(r'\boption\s*[:\-_\s]*1\b', response_tail, re.IGNORECASE))
    if option2_mentions and (not option1_mentions or option2_mentions[-1].start() > option1_mentions[-1].start()):
        return {
            "selected": "option2",
            "reasoning": reasoning_text if reasoning_text else (response or "")[-500:],
            "raw_response": response,
        }
    if option1_mentions:
        return {
            "selected": "option1",
            "reasoning": reasoning_text if reasoning_text else (response or "")[-500:],
            "raw_response": response,
        }

    return {
        "selected": "ERROR",
        "reasoning": reasoning_text if reasoning_text else (response or ""),
        "raw_response": response,
        "error": "Could not parse response - no valid option selection found",
    }


def load_audio_as_array(audio_input: Any, default_sr: int = 16000) -> Tuple["Any", int]:
    """Load any supported audio representation into (np.ndarray[float32], sample_rate).

    Accepts file paths (str/Path), numpy arrays / lists / tuples, and HF Audio-like dicts.
    """
    import numpy as np
    import soundfile as sf

    if isinstance(audio_input, (str, Path)):
        audio_path = Path(audio_input)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        audio_array, sample_rate = sf.read(str(audio_path))
        audio_array = audio_array.astype(np.float32)
        if len(audio_array.shape) > 1:
            audio_array = audio_array[:, 0] if audio_array.shape[1] > 0 else audio_array.flatten()
        return audio_array, sample_rate

    if isinstance(audio_input, (np.ndarray, list, tuple)):
        audio_array = np.array(audio_input, dtype=np.float32)
        if len(audio_array.shape) > 1:
            audio_array = audio_array[:, 0] if audio_array.shape[1] > 0 else audio_array.flatten()
        return audio_array, default_sr

    if hasattr(audio_input, "array") or (isinstance(audio_input, dict) and "array" in audio_input):
        if isinstance(audio_input, dict):
            audio_array = audio_input["array"]
            sampling_rate = audio_input.get("sampling_rate", default_sr)
        else:
            audio_array = audio_input.array
            sampling_rate = getattr(audio_input, "sampling_rate", default_sr)
        audio_array = np.array(audio_array, dtype=np.float32)
        if len(audio_array.shape) > 1:
            audio_array = audio_array[:, 0] if audio_array.shape[1] > 0 else audio_array.flatten()
        return audio_array, sampling_rate

    raise ValueError(f"Unsupported audio input type: {type(audio_input)}")


def concatenate_audio_with_silence(
    audio_inputs: List[Any],
    silence_seconds: float = 0.3,
    target_sr: int = 16000,
) -> Tuple["Any", int]:
    """Concatenate audio inputs (paths/arrays) with a silence separator.

    Returns (audio_array, sample_rate) at `target_sr`. Resamples any inputs that don't match.
    """
    import numpy as np

    pieces: List[Any] = []
    silence = np.zeros(int(silence_seconds * target_sr), dtype=np.float32)
    for idx, audio_input in enumerate(audio_inputs):
        arr, sr = load_audio_as_array(audio_input, default_sr=target_sr)
        if sr != target_sr:
            try:
                import librosa
                arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr).astype(np.float32)
            except Exception:
                # Best-effort: keep original; some models tolerate mixed sample rates.
                pass
        if idx > 0:
            pieces.append(silence)
        pieces.append(arr.astype(np.float32))
    if not pieces:
        return np.zeros(0, dtype=np.float32), target_sr
    return np.concatenate(pieces, axis=0), target_sr


# Whisper-large-v3 hop length (Kimi-Audio audio tower). KimiAudioProcessor pads
# each clip to this boundary before feature extraction.
_KIMI_WHISPER_HOP_LENGTH = 160


def _pad_kimi_vllm_batch_audios(
    inputs: List[Dict[str, Any]],
    hop_length: int = _KIMI_WHISPER_HOP_LENGTH,
) -> None:
    """Pad waveforms in-place so vLLM can stack ``whisper_input_features`` in a batch.

    ``KimiAudioMultiModalProcessor`` registers ``MultiModalFieldConfig.batched``
    for ``whisper_input_features``. Per-request clips with different durations
    produce different mel widths, so vLLM's batch reducer returns a Python list
    and ``KimiAudioForConditionalGeneration._process_audio_input`` crashes on
    ``input_features.dim()``. Padding to a shared hop-aligned sample count
    (same rule as ``KimiAudioProcessor.__call__``) restores Qwen-style batching.
    """
    import numpy as np

    specs: List[tuple[Dict[str, Any], np.ndarray, int]] = []
    for inp in inputs:
        mm = inp.get("multi_modal_data") or {}
        audio_items = mm.get("audio") or []
        if not audio_items:
            continue
        item = audio_items[0]
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            arr, sr = item[0], int(item[1])
        else:
            arr, sr = item, 16000
        specs.append((mm, np.asarray(arr, dtype=np.float32), sr))

    if len(specs) <= 1:
        return

    max_len = max(len(arr) for _, arr, _ in specs)
    if max_len % hop_length != 0:
        max_len += hop_length - (max_len % hop_length)

    for mm, arr, sr in specs:
        if len(arr) < max_len:
            arr = np.pad(arr, (0, max_len - len(arr)), mode="constant", constant_values=0.0)
        mm["audio"] = [(arr.astype(np.float32), sr)]


# Whisper hop length used by FunAudioChat's continuous audio tower
# (``FunAudioChatAudioEncoder`` / WhisperFeatureExtractor).
_FUNAUDIO_WHISPER_HOP_LENGTH = 160


def _pad_funaudio_vllm_batch_audios(
    inputs: List[Dict[str, Any]],
    hop_length: int = _FUNAUDIO_WHISPER_HOP_LENGTH,
) -> None:
    """Pad waveforms in-place so vLLM can batch ``input_features`` for Fun-Audio-Chat.

    ``FunAudioChatMultiModalProcessor`` registers ``MultiModalFieldConfig.batched``
    for ``input_features``, ``speech_ids``, etc. Variable-length clips in one
    ``LLM.generate(inputs)`` call can produce mismatched mel widths; aligning
    waveforms to a shared hop boundary (Whisper rule) restores batching inside
    ``FunAudioChatAudioEncoder.forward``.
    """
    import numpy as np

    per_input: List[tuple[Dict[str, Any], List[tuple[np.ndarray, int]]]] = []
    all_lengths: List[int] = []
    for inp in inputs:
        mm = inp.get("multi_modal_data") or {}
        audio_items = mm.get("audio") or []
        if not audio_items:
            continue
        parsed: List[tuple[np.ndarray, int]] = []
        for item in audio_items:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                arr, sr = item[0], int(item[1])
            else:
                arr, sr = item, 16000
            arr = np.asarray(arr, dtype=np.float32)
            parsed.append((arr, sr))
            all_lengths.append(len(arr))
        per_input.append((mm, parsed))

    if not all_lengths:
        return

    max_len = max(all_lengths)
    if max_len % hop_length != 0:
        max_len += hop_length - (max_len % hop_length)

    for mm, parsed in per_input:
        mm["audio"] = [
            (
                np.pad(arr, (0, max_len - len(arr)), mode="constant", constant_values=0.0)
                if len(arr) < max_len
                else arr,
                sr,
            )
            for arr, sr in parsed
        ]


# ---------------------------------------------------------------------------
# Fun-Audio-Chat vLLM prompt constants (mirrors upstream utils/constant.py +
# HF chat_template.jinja — no Fun-Audio-Chat repo clone required on the vLLM path)
# ---------------------------------------------------------------------------
_FUNAUDIO_DEFAULT_S2T_PROMPT = "You are asked to generate text tokens."
_FUNAUDIO_AUDIO_TEMPLATE = "<|audio_bos|><|AUDIO|><|audio_eos|>"
_FUNAUDIO_IM_START = "<|im_start|>"
_FUNAUDIO_IM_END = "<|im_end|>"


def _format_funaudio_chat_prompt(
    conversation: List[Dict[str, str]],
    add_generation_prompt: bool = True,
) -> str:
    """Render Fun-Audio-Chat's Qwen-style ChatML template without AutoProcessor.

    Matches the ``chat_template.jinja`` shipped with ``FunAudioLLM/Fun-Audio-Chat-8B``
    for the simple system / user / assistant turns SpeechEQ uses (no tools).
    """
    parts: List[str] = []
    for idx, message in enumerate(conversation):
        role = message.get("role", "")
        content = message.get("content") or ""
        if role == "system" and idx == 0:
            parts.append(
                f"{_FUNAUDIO_IM_START}system\n{content}{_FUNAUDIO_IM_END}\n"
            )
        elif role in ("user", "system"):
            parts.append(
                f"{_FUNAUDIO_IM_START}{role}\n{content}{_FUNAUDIO_IM_END}\n"
            )
        elif role == "assistant":
            parts.append(
                f"{_FUNAUDIO_IM_START}assistant\n{content}{_FUNAUDIO_IM_END}\n"
            )
    if add_generation_prompt:
        parts.append(f"{_FUNAUDIO_IM_START}assistant\n")
    return "".join(parts)


class AudioModelProvider(ABC):
    """Abstract base class for audio analysis models."""

    # Set to True for on-device audio LLMs that consume audio directly and do not
    # need a textual transcript/conversation_text spliced into prompts (Qwen, MiMo,
    # Kimi, Fun-Audio, etc.). Cloud APIs that benefit from textual context override
    # to False (e.g. OpenAIAudioProvider).
    is_on_device: bool = False

    @abstractmethod
    def analyze_audio(self, audio_path: str, **kwargs) -> Dict[str, Any]:
        """Analyze audio file and return features/insights."""
        pass

    @abstractmethod
    def compare_tones(self, audio_paths: List[str], **kwargs) -> Dict[str, Any]:
        """Compare tones between multiple audio files."""
        pass

    def evaluate_audio_choice(self, prompt: str, audio_paths: List[str], **kwargs) -> Optional[Dict[str, Any]]:
        """Evaluate audio files and return a decision (for MCQ evaluation).
        
        This is an optional method for models that support direct audio evaluation.
        If not implemented, the evaluator will use compare_tones instead.
        
        Args:
            prompt: Text prompt describing the evaluation task
            audio_paths: List of audio file paths (context + options)
        
        Returns:
            Dictionary with 'selected' (option1/option2) and 'reasoning', or None if not supported
        """
        return None


def is_on_device_audio_model(audio_model: Any) -> bool:
    """Return True for on-device audio LLMs (Qwen/MiMo/Kimi/Fun-Audio).

    Uses the `is_on_device` class flag if present, otherwise defaults to False so
    that any unfamiliar provider falls back to GPT-4o-style behaviour.
    """
    if audio_model is None:
        return False
    return bool(getattr(audio_model, "is_on_device", False))


class AudioFlamingoProvider(AudioModelProvider):
    """AudioFlamingo provider for audio analysis."""
    
    def __init__(self, model_name: str = "audioflamingo"):
        # Placeholder for AudioFlamingo integration
        # In production, this would initialize the AudioFlamingo model
        self.model_name = model_name
        # Example: from audioflamingo import AudioFlamingo
        # self.model = AudioFlamingo.from_pretrained(model_name)
    
    def analyze_audio(self, audio_path: str, **kwargs) -> Dict[str, Any]:
        """Analyze audio using AudioFlamingo."""
        # Placeholder implementation
        # In production, this would use AudioFlamingo to analyze:
        # - Emotional tone
        # - Speech characteristics
        # - EQ indicators
        raise NotImplementedError(
            "AudioFlamingo integration not yet implemented. "
            "This would analyze audio for emotional tone and EQ indicators."
        )
    
    def compare_tones(self, audio_paths: List[str], **kwargs) -> Dict[str, Any]:
        """Compare tones between audio files using AudioFlamingo."""
        # Placeholder implementation
        # In production, this would compare:
        # - Emotional differences
        # - Tone distinctions
        # - EQ level indicators
        raise NotImplementedError(
            "AudioFlamingo tone comparison not yet implemented. "
            "This would compare high/low EQ tones in audio files."
        )


class LlamaAudioProvider(AudioModelProvider):
    """Llama-based audio analysis provider."""
    
    def __init__(self, model_name: str = "llama-2", use_audio_features: bool = True):
        # Placeholder for Llama integration with audio features
        # In production, this would initialize Llama with audio processing capabilities
        self.model_name = model_name
        self.use_audio_features = use_audio_features
    
    def analyze_audio(self, audio_path: str, **kwargs) -> Dict[str, Any]:
        """Analyze audio using Llama (with audio feature extraction)."""
        # Placeholder implementation
        # In production, this would:
        # 1. Extract audio features (using librosa, etc.)
        # 2. Convert features to text description
        # 3. Use Llama to analyze and describe the tone/EQ level
        raise NotImplementedError(
            "Llama audio analysis not yet implemented. "
            "This would use Llama to analyze audio features and describe EQ indicators."
        )
    
    def compare_tones(self, audio_paths: List[str], **kwargs) -> Dict[str, Any]:
        """Compare tones using Llama."""
        # Placeholder implementation
        raise NotImplementedError(
            "Llama tone comparison not yet implemented."
        )


class QwenAudioProvider(AudioModelProvider):
    """Qwen audio model provider for on-device evaluation using Qwen2.5-Omni-3B.
    
    Based on the official Qwen2.5-Omni repository: https://github.com/QwenLM/Qwen2.5-Omni
    
    The model supports multimodal inputs (text, audio, vision, video) and uses:
    - Qwen2_5OmniForConditionalGeneration (not AutoModel)
    - Qwen2_5OmniProcessor (not AutoProcessor)
    - qwen-omni-utils for processing multimodal inputs
    - Conversation-based prompt format with structured content
    
    Qwen2.5-Omni uses a different prompting approach than GPT-4o audio API:
    - Conversation-based format with role/content structure
    - Structured content with type annotations (text, audio, image, video)
    - Uses apply_chat_template and process_mm_info for multimodal processing
    """

    is_on_device = True

    def __init__(self, model_name: str = "Qwen/Qwen2.5-Omni-3B", device: str = "cuda", torch_dtype: str = "float16", use_vllm: bool = False, require_vllm: bool = False, prompt_name: str = "base"):
        """Initialize Qwen audio model.
        
        Args:
            model_name: Name of the Qwen audio model to use (e.g., "Qwen/Qwen2.5-Omni-3B")
            device: Device to run the model on ("cuda" or "cpu")
            torch_dtype: Data type for model weights ("float16" or "float32")
            use_vllm: Whether to use vLLM for inference (faster with batching support)
            require_vllm: If True, raise error if vLLM initialization fails (instead of falling back)
            prompt_name: Name of the prompt to use from the prompt library (default: "base")
        """
        self.model_name = model_name
        self.device = device
        self.torch_dtype = torch_dtype
        self.use_vllm = use_vllm
        self.require_vllm = require_vllm
        self.prompt_name = prompt_name
        self.model = None
        self.vllm_llm = None
        self.processor = None
        self._temp_audio_files = []  # Track temporary files for cleanup
        self._model_device = None  # Store device when model is loaded
        self._model_dtype = None  # Store dtype when model is loaded
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize Qwen2.5-Omni-3B model and processor.
        
        Based on official Qwen2.5-Omni repository: https://github.com/QwenLM/Qwen2.5-Omni
        
        Follows the official README pattern:
        - Qwen2_5OmniForConditionalGeneration with torch_dtype="auto", device_map="auto"
        - Qwen2_5OmniProcessor
        - qwen-omni-utils for process_mm_info
        - vLLM for faster inference (if use_vllm=True)
        """
        try:
            from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
            from qwen_omni_utils import process_mm_info
            
            print(f"Loading Qwen2.5-Omni model: {self.model_name}")
            print(f"Device: {self.device}, dtype: {self.torch_dtype}, use_vllm: {self.use_vllm}")
            
            # Store process_mm_info function
            self.process_mm_info = process_mm_info
            
            # Load processor - always needed for multimodal processing
            self.processor = Qwen2_5OmniProcessor.from_pretrained(self.model_name)
            
            if self.use_vllm:
                # Use vLLM for inference
                try:
                    from vllm import LLM
                    print("Initializing vLLM for Qwen2.5-Omni...")
                    
                    # Check for C compiler (required by Triton/vLLM)
                    import os
                    import shutil
                    cc_available = shutil.which("gcc") or shutil.which("cc") or os.environ.get("CC")
                    if not cc_available:
                        error_msg = (
                            "C compiler not found. vLLM requires a C compiler (gcc/cc) for Triton.\n"
                            "Install with:\n"
                            "  Ubuntu/Debian: sudo apt-get install build-essential\n"
                            "  CentOS/RHEL: sudo yum install gcc gcc-c++\n"
                            "Or set CC environment variable: export CC=/path/to/gcc"
                        )
                        if self.require_vllm:
                            print("\n" + "="*70)
                            print("FATAL ERROR: C compiler not found")
                            print("="*70)
                            print(error_msg)
                            print("="*70)
                            raise RuntimeError(error_msg)
                        print(f"⚠ {error_msg}")
                        print("  Falling back to transformers inference.")
                        self.use_vllm = False
                        # Fall through to transformers initialization
                    else:
                        print(f"  C compiler found: {cc_available}")
                    
                    # Convert torch_dtype string to vLLM dtype
                    vllm_dtype_map = {
                        "float16": "half",
                        "float32": "float",
                        "bfloat16": "bfloat16",
                        "auto": "auto"
                    }
                    vllm_dtype = vllm_dtype_map.get(self.torch_dtype, "half")
                    
                    # Try to initialize vLLM with parameters suitable for multimodal models
                    # For Qwen2.5-Omni, we may need specific parameters
                    vllm_kwargs = {
                        "model": self.model_name,
                        # "trust_remote_code": True,
                        "limit_mm_per_prompt":{"audio": 9},
                        "dtype": vllm_dtype,
                    }
                    
                    # Add optional parameters that might help with multimodal models
                    if self.device == "cuda":
                        vllm_kwargs["tensor_parallel_size"] = 1
                        # Since we're not loading transformers model when using vLLM, we can use more GPU memory
                        vllm_kwargs["gpu_memory_utilization"] = 0.85  # Can use more memory since transformers model is not loaded
                        vllm_kwargs["max_model_len"] = 8192  # Reasonable default
                        vllm_kwargs["enforce_eager"] = True
                        vllm_kwargs["max_num_batched_tokens"] = 8192
                    
                    # Check vLLM version for debugging
                    try:
                        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
                        import vllm
                        vllm_version = vllm.__version__
                        print(f"  vLLM version: {vllm_version}")
                        # Check if version is sufficient for multimodal
                        from packaging import version
                        if version.parse(vllm_version) < version.parse("0.7.2"):
                            print(f"  ⚠ Warning: vLLM version {vllm_version} may not fully support multimodal models")
                            print(f"    Consider upgrading: pip install --upgrade vllm")
                    except:
                        pass
                    
                    # Try initialization
                    print(f"  vLLM parameters: {', '.join(f'{k}={v}' for k, v in vllm_kwargs.items() if k != 'model')}")
                    print(f"  Initializing vLLM with model: {self.model_name}")
                    
                    # Try to initialize - capture any stderr output for debugging
                    import sys
                    import io
                    old_stderr = sys.stderr
                    stderr_capture = io.StringIO()
                    try:
                        sys.stderr = stderr_capture
                        self.vllm_llm = LLM(**vllm_kwargs)
                        sys.stderr = old_stderr
                        print("✓ vLLM initialized successfully")
                    except Exception as init_error:
                        sys.stderr = old_stderr
                        stderr_output = stderr_capture.getvalue()
                        if stderr_output:
                            print(f"  vLLM stderr output:\n{stderr_output}")
                        
                        # Try alternative initialization with minimal parameters
                        error_str = str(init_error)
                        # Check for GPU memory errors
                        if "Free memory" in error_str or "GPU memory utilization" in error_str or "desired GPU memory" in error_str:
                            print(f"  ⚠ GPU memory error: {error_str}")
                            print(f"  Trying with lower GPU memory utilization...")
                            
                            # Try with much lower memory utilization
                            low_mem_kwargs = {
                                "model": self.model_name,
                                "trust_remote_code": True,
                            }
                            if self.device == "cuda":
                                low_mem_kwargs["dtype"] = vllm_dtype
                                low_mem_kwargs["gpu_memory_utilization"] = 0.3  # Very low to leave room
                            
                            try:
                                print(f"  Trying with parameters: {', '.join(f'{k}={v}' for k, v in low_mem_kwargs.items() if k != 'model')}")
                                self.vllm_llm = LLM(**low_mem_kwargs)
                                print("  ✓ vLLM initialized with low memory settings")
                            except Exception as mem_error:
                                print(f"  ✗ Low memory initialization also failed: {mem_error}")
                                raise init_error from mem_error
                        elif "Engine core initialization failed" in error_str or "RuntimeError" in type(init_error).__name__:
                            print(f"  ⚠ First attempt failed: {error_str}")
                            print(f"  Trying alternative initialization with minimal parameters...")
                            
                            # Try with minimal parameters
                            minimal_kwargs = {
                                "model": self.model_name,
                                "trust_remote_code": True,
                            }
                            if self.device == "cuda":
                                minimal_kwargs["dtype"] = vllm_dtype
                                minimal_kwargs["gpu_memory_utilization"] = 0.5  # Much lower memory usage
                            
                            try:
                                print(f"  Trying with parameters: {', '.join(f'{k}={v}' for k, v in minimal_kwargs.items() if k != 'model')}")
                                self.vllm_llm = LLM(**minimal_kwargs)
                                print("  ✓ vLLM initialized with minimal parameters")
                            except Exception as second_error:
                                # If minimal also fails, raise the original error with better context
                                print(f"  ✗ Alternative initialization also failed: {second_error}")
                                raise init_error from second_error
                        else:
                            raise
                    
                    # Skip loading transformers model when vLLM is used
                    # We only need the processor for preprocessing (apply_chat_template, etc.)
                    # vLLM handles the actual model inference
                    self.model = None
                    print("✓ vLLM initialized - skipping transformers model (only processor needed for preprocessing)")
                except ImportError:
                    error_msg = "vLLM not available. Install with: pip install vllm"
                    if self.require_vllm:
                        raise RuntimeError(error_msg)
                    print(f"⚠ {error_msg}, falling back to transformers")
                    self.use_vllm = False
                    # Fall through to transformers initialization
                except Exception as e:
                    import traceback
                    import sys
                    error_type = type(e).__name__
                    error_details = str(e)
                    
                    # Try to get more diagnostic information
                    diagnostics = []
                    try:
                        import vllm
                        diagnostics.append(f"vLLM version: {vllm.__version__}")
                    except:
                        diagnostics.append("vLLM version: unknown")
                    
                    try:
                        import torch
                        diagnostics.append(f"PyTorch version: {torch.__version__}")
                        diagnostics.append(f"CUDA available: {torch.cuda.is_available()}")
                        if torch.cuda.is_available():
                            diagnostics.append(f"CUDA version: {torch.version.cuda}")
                            diagnostics.append(f"GPU count: {torch.cuda.device_count()}")
                            if torch.cuda.device_count() > 0:
                                diagnostics.append(f"GPU 0: {torch.cuda.get_device_name(0)}")
                    except:
                        pass
                    
                    # Check for specific common errors
                    if "C compiler" in error_details or "CC environment variable" in error_details or "triton.knobs.build.impl" in error_details:
                        error_msg = (
                            f"vLLM initialization failed: C compiler not found.\n"
                            f"vLLM requires a C compiler (gcc/cc) for Triton compilation.\n\n"
                            f"Error details: {error_details}\n\n"
                            f"Solutions:\n"
                            f"  1. Install build tools:\n"
                            f"     Ubuntu/Debian: sudo apt-get install build-essential\n"
                            f"     CentOS/RHEL: sudo yum install gcc gcc-c++\n"
                            f"  2. Set CC environment variable:\n"
                            f"     export CC=/usr/bin/gcc\n"
                            f"     # Then run your script again\n"
                            f"  3. Or set Triton build implementation:\n"
                            f"     export TRITON_BUILD_IMPL=cmake  # or 'make'\n"
                            f"     # Then run your script again\n"
                        )
                        troubleshooting = ""
                    elif "Free memory" in error_details or "GPU memory utilization" in error_details or "desired GPU memory" in error_details:
                        # GPU memory error
                        error_msg = (
                            f"vLLM initialization failed: Insufficient GPU memory.\n\n"
                            f"Error details: {error_details}\n\n"
                            f"This means vLLM cannot allocate the requested GPU memory.\n"
                            f"Possible causes:\n"
                            f"  - Other processes are using GPU memory\n"
                            f"  - GPU memory utilization setting is too high\n"
                            f"  - Model is too large for available GPU memory\n\n"
                            f"Solutions:\n"
                            f"  1. Free up GPU memory:\n"
                            f"     - Close other GPU processes\n"
                            f"     - Check with: nvidia-smi\n"
                            f"  2. Reduce GPU memory utilization:\n"
                            f"     - The code will automatically try with lower settings if this error occurs\n"
                            f"  3. Use a smaller model or remove --use-vllm flag\n"
                            f"  4. Restart to clear GPU memory\n"
                        )
                        troubleshooting = ""
                    elif "CalledProcessError" in error_type or "cuda_utils.c" in error_details or "-lcuda" in error_details or ("cuda" in error_details.lower() and ("compil" in error_details.lower() or "gcc" in error_details.lower())):
                        # CUDA compilation error
                        error_msg = (
                            f"vLLM initialization failed: CUDA compilation error.\n"
                            f"Triton failed to compile CUDA utilities.\n\n"
                            f"Error details: {error_details}\n\n"
                            f"This usually means:\n"
                            f"  - CUDA development libraries are missing\n"
                            f"  - CUDA headers are not found\n"
                            f"  - CUDA version mismatch\n\n"
                            f"Solutions:\n"
                            f"  1. Install CUDA development tools:\n"
                            f"     Ubuntu/Debian: sudo apt-get install nvidia-cuda-toolkit\n"
                            f"     Or install CUDA toolkit from: https://developer.nvidia.com/cuda-downloads\n"
                            f"  2. Set CUDA paths if CUDA is installed elsewhere:\n"
                            f"     export CUDA_HOME=/usr/local/cuda\n"
                            f"     export PATH=$CUDA_HOME/bin:$PATH\n"
                            f"     export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH\n"
                            f"  3. Check CUDA installation:\n"
                            f"     nvcc --version\n"
                            f"     nvidia-smi\n"
                            f"  4. Try reinstalling vLLM with CUDA support:\n"
                            f"     pip uninstall vllm\n"
                            f"     pip install vllm\n"
                            f"  5. If CUDA is not available, remove --use-vllm flag to use transformers\n"
                        )
                        troubleshooting = ""
                    else:
                        # Try to get more detailed error information
                        error_msg = f"vLLM failed to initialize Qwen2.5-Omni model.\nError: {error_details}\n"
                        
                        # Add troubleshooting suggestions
                        troubleshooting = (
                            f"\nDiagnostics:\n" + "\n".join(f"  - {d}" for d in diagnostics) +
                            f"\n\nTroubleshooting steps:\n"
                            f"  1. Check vLLM version: pip show vllm (need vllm>=0.7.2 for multimodal)\n"
                            f"  2. Check GPU memory: nvidia-smi\n"
                            f"  3. Try reducing gpu_memory_utilization (currently 0.85)\n"
                            f"  4. Check if model path is correct: {self.model_name}\n"
                            f"  5. Ensure CUDA is available and compatible\n"
                            f"  6. Try updating vLLM: pip install --upgrade vllm\n"
                            f"  7. Check vLLM logs for more details (may be in stderr)\n"
                        )
                    
                    if self.require_vllm:
                        print("\n" + "="*70)
                        print("FATAL ERROR: vLLM initialization failed")
                        print("="*70)
                        print(error_msg)
                        print(troubleshooting)
                        print("Full traceback:")
                        print("-"*70)
                        traceback.print_exc()
                        print("="*70)
                        print("\n❌ Program terminated because --use-vllm flag was set.")
                        print("   Remove --use-vllm flag to use transformers instead.\n")
                        sys.exit(1)
                    
                    print(f"⚠ {error_msg}")
                    print(troubleshooting)
                    print("  Falling back to transformers inference.")
                    traceback.print_exc()
                    self.use_vllm = False
                    # Fall through to transformers initialization
            
            if not self.use_vllm:
                # Load model with transformers - following official README pattern
                # Use "auto" for dtype and device_map as recommended
                import warnings
                with warnings.catch_warnings():
                    # Suppress rope_scaling warnings for mrope_section
                    warnings.filterwarnings("ignore", message=".*Unrecognized keys in.*rope_scaling.*")
                    warnings.filterwarnings("ignore", message=".*torch_dtype.*deprecated.*")
                    self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
                        self.model_name,
                        dtype="auto",  # Changed from torch_dtype to dtype
                        device_map="auto" if self.device == "cuda" else None
                    )
                
                # For CPU, move model explicitly
                # For CPU, move model explicitly
                if self.device == "cpu":
                    self.model = self.model.to("cpu")
                
                self.model.eval()
                # Store device and dtype for later use
                self._model_device = next(self.model.parameters()).device
                self._model_dtype = next(self.model.parameters()).dtype
                print("✓ Qwen2.5-Omni model loaded successfully (transformers)")
            
        except ImportError as e:
            raise ImportError(
                f"Required libraries not installed: {e}\n"
                "Install with:\n"
                "- pip install transformers==4.52.3\n"
                "- pip install qwen-omni-utils[decord] -U\n"
                "- pip install torchvision accelerate\n"
                f"{'- pip install vllm' if self.use_vllm else ''}\n"
                "Note: torchvision is required by qwen-omni-utils for vision processing"
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize Qwen2.5-Omni model: {e}\n"
                "Make sure you have:\n"
                "- transformers==4.52.3\n"
                "- qwen-omni-utils[decord] installed\n"
                "- ffmpeg installed (for audio/video processing)"
                f"{'- vllm installed' if self.use_vllm else ''}"
            )
    
    def _load_audio(self, audio_input):
        """Load and prepare audio for processing.
        
        Handles file paths, numpy arrays, and Audio objects from Hugging Face datasets.
        Qwen2.5-Omni processor can handle file paths directly.
        
        Args:
            audio_input: Can be a string path, Path object, numpy array, or Audio object
            
        Returns:
            str: Path to audio file (creates temp file if input is array)
        """
        from pathlib import Path
        import numpy as np
        import tempfile
        import soundfile as sf
        
        # If it's already a string path, check if it exists
        if isinstance(audio_input, (str, Path)):
            audio_path = Path(audio_input)
            if audio_path.exists():
                return str(audio_path)
            else:
                # If path doesn't exist, it might be a path from another machine
                # This means the dataset wasn't uploaded with audio arrays
                raise FileNotFoundError(
                    f"Audio file not found: {audio_path}\n"
                    "This dataset appears to contain file paths instead of audio arrays.\n"
                    "Please re-upload the dataset with audio stored as arrays, or use the --load-audio flag when converting."
                )
        
        # If it's a numpy array or array-like, save to temporary file
        elif isinstance(audio_input, (np.ndarray, list, tuple)):
            # Convert to numpy array if needed
            audio_array = np.array(audio_input)
            
            # Handle 2D arrays (stereo) - take first channel if needed
            if len(audio_array.shape) > 1:
                audio_array = audio_array[:, 0] if audio_array.shape[1] > 0 else audio_array.flatten()
            
            # Create temporary file
            temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
            temp_path = temp_file.name
            temp_file.close()
            
            # Save audio array to temporary file (Qwen expects 16kHz or 24kHz)
            # Use 16kHz as default for compatibility
            sf.write(temp_path, audio_array, 16000)
            
            # Store temp file path for cleanup later
            self._temp_audio_files.append(temp_path)
            
            return temp_path
        
        # If it's an Audio object from datasets library
        elif hasattr(audio_input, 'array') or (isinstance(audio_input, dict) and 'array' in audio_input):
            # Extract array from Audio object
            if isinstance(audio_input, dict):
                audio_array = audio_input['array']
            else:
                audio_array = audio_input.array
            
            # Handle 2D arrays (stereo)
            if len(audio_array.shape) > 1:
                audio_array = audio_array[:, 0] if audio_array.shape[1] > 0 else audio_array.flatten()
            
            # Create temporary file
            temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
            temp_path = temp_file.name
            temp_file.close()
            
            # Get sampling rate from Audio object if available, otherwise use 16kHz
            sampling_rate = getattr(audio_input, 'sampling_rate', None) or \
                           (audio_input.get('sampling_rate') if isinstance(audio_input, dict) else None) or \
                           16000
            
            sf.write(temp_path, audio_array, sampling_rate)
            self._temp_audio_files.append(temp_path)
            return temp_path
        
        else:
            raise ValueError(f"Unsupported audio input type: {type(audio_input)}. Expected str, Path, numpy array, or Audio object.")
    
    def _load_audio_for_vllm(self, audio_input):
        """Load audio and return in vLLM format: (audio_array, sample_rate) tuple.
        
        According to vLLM documentation: https://docs.vllm.ai/en/v0.7.3/getting_started/examples/audio_language.html
        vLLM expects multi_modal_data["audio"] to be a list of (audio_array, sample_rate) tuples.
        
        Args:
            audio_input: Can be a string path, Path object, numpy array, or Audio object
            
        Returns:
            tuple: (audio_array, sample_rate) in the format vLLM expects
        """
        from pathlib import Path
        import numpy as np
        import soundfile as sf
        
        # If it's already a string path, load it
        if isinstance(audio_input, (str, Path)):
            audio_path = Path(audio_input)
            if audio_path.exists():
                # Load audio file
                audio_array, sample_rate = sf.read(str(audio_path))
                # Convert to float32 and ensure 1D
                audio_array = audio_array.astype(np.float32)
                if len(audio_array.shape) > 1:
                    audio_array = audio_array[:, 0] if audio_array.shape[1] > 0 else audio_array.flatten()
                return (audio_array, sample_rate)
            else:
                raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # If it's a numpy array or array-like
        elif isinstance(audio_input, (np.ndarray, list, tuple)):
            audio_array = np.array(audio_input, dtype=np.float32)
            # Handle 2D arrays (stereo) - take first channel if needed
            if len(audio_array.shape) > 1:
                audio_array = audio_array[:, 0] if audio_array.shape[1] > 0 else audio_array.flatten()
            # Default sample rate for arrays
            return (audio_array, 16000)
        
        # If it's an Audio object from datasets library
        elif hasattr(audio_input, 'array') or (isinstance(audio_input, dict) and 'array' in audio_input):
            # Extract array from Audio object
            if isinstance(audio_input, dict):
                audio_array = audio_input['array']
                sampling_rate = audio_input.get('sampling_rate', 16000)
            else:
                audio_array = audio_input.array
                sampling_rate = getattr(audio_input, 'sampling_rate', 16000)
            
            # Convert to numpy and ensure 1D
            audio_array = np.array(audio_array, dtype=np.float32)
            if len(audio_array.shape) > 1:
                audio_array = audio_array[:, 0] if audio_array.shape[1] > 0 else audio_array.flatten()
            
            return (audio_array, sampling_rate)
        
        else:
            raise ValueError(f"Unsupported audio input type: {type(audio_input)}. Expected str, Path, numpy array, or Audio object.")
    
    def cleanup_temp_files(self):
        """Clean up temporary audio files created from arrays."""
        import os
        for temp_file in self._temp_audio_files:
            try:
                if os.path.exists(temp_file):
                    os.unlink(temp_file)
            except Exception as e:
                print(f"Warning: Failed to delete temp file {temp_file}: {e}")
        self._temp_audio_files.clear()
    
    def _get_audio_token_patterns(self):
        """Get audio token patterns for both Qwen 2.5 and Qwen 3 formats.
        
        Returns:
            tuple: (pattern_25, pattern_3) where:
                - pattern_25: "<|audio_bos|><|AUDIO|><|audio_eos|>" (Qwen 2.5)
                - pattern_3: "<|audio_start|><|audio_pad|><|audio_end|>" (Qwen 3)
        """
        pattern_25 = "<|audio_bos|><|AUDIO|><|audio_eos|>"
        pattern_3 = "<|audio_start|><|audio_pad|><|audio_end|>"
        return pattern_25, pattern_3
    
    def _count_audio_tokens(self, text: str) -> int:
        """Count audio tokens in text, supporting both Qwen 2.5 and Qwen 3 formats.
        
        Args:
            text: Text to search for audio tokens
            
        Returns:
            Total count of audio tokens (both formats combined)
        """
        pattern_25, pattern_3 = self._get_audio_token_patterns()
        count_25 = text.count(pattern_25)
        count_3 = text.count(pattern_3)
        return count_25 + count_3
    
    def _split_by_audio_tokens(self, text: str) -> tuple:
        """Split text by audio tokens, supporting both Qwen 2.5 and Qwen 3 formats.
        
        Args:
            text: Text to split
            
        Returns:
            tuple: (parts, pattern_used) where:
                - parts: List of text parts split by audio tokens
                - pattern_used: The pattern that was found and used ("25", "3", or None)
        """
        pattern_25, pattern_3 = self._get_audio_token_patterns()
        
        # Check which pattern exists in the text
        has_25 = pattern_25 in text
        has_3 = pattern_3 in text
        
        if has_25 and has_3:
            # Both patterns found - this shouldn't happen, but use Qwen 2.5 as default
            print(f"WARNING: Both Qwen 2.5 and Qwen 3 audio token patterns found in text. Using Qwen 2.5 pattern.")
            parts = text.split(pattern_25)
            return parts, "25"
        elif has_25:
            parts = text.split(pattern_25)
            return parts, "25"
        elif has_3:
            parts = text.split(pattern_3)
            return parts, "3"
        else:
            # No audio tokens found
            return [text], None
    
    def analyze_audio(self, audio_path: str, **kwargs) -> Dict[str, Any]:
        """Stub implementation - not used for evaluation."""
        raise NotImplementedError("analyze_audio is not used for evaluation. Use evaluate_audio_choice instead.")
    
    def compare_tones(self, audio_paths: List[str], **kwargs) -> Dict[str, Any]:
        """Stub implementation - not used for evaluation."""
        raise NotImplementedError("compare_tones is not used for evaluation. Use evaluate_audio_choice instead.")
    
    def evaluate_audio_choice(self, prompt: str, audio_paths: List[str], **kwargs) -> Dict[str, Any]:
        """Evaluate audio files and return a decision (for MCQ evaluation).
        
        Qwen2.5-Omni supports multimodal inputs, so we can pass multiple audio files
        in a structured format. Based on the official repository usage.
        
        Args:
            prompt: Text prompt describing the evaluation task
            audio_paths: List of audio file paths (context + option1 + option2)
        
        Returns:
            Dictionary with 'selected' (option1/option2) and 'reasoning'
        """
        if self.processor is None:
            raise RuntimeError("Processor not initialized. Call _initialize_model() first.")
        # When using vLLM, self.model is None (vLLM handles inference)
        # When not using vLLM, self.model must be loaded
        if not self.use_vllm and self.model is None:
            raise RuntimeError("Model not initialized. Call _initialize_model() first.")
        if self.use_vllm and self.vllm_llm is None:
            raise RuntimeError("vLLM not initialized. Call _initialize_model() first.")
        
        # Use batch evaluation with a single request
        from dataclasses import dataclass
        
        @dataclass
        class AudioChoiceRequest:
            prompt: str
            audio_paths: List[str]
        
        request = AudioChoiceRequest(prompt=prompt, audio_paths=audio_paths)
        results = self.evaluate_audio_choice_batch([request])
        
        if not results or "error" in results[0]:
            raise RuntimeError(f"Error evaluating audio choice: {results[0].get('error', 'Unknown error')}")
        
        return results[0]
    
    def evaluate_audio_choice_batch(self, batch_requests: List, previous_conversations: Optional[List] = None, previous_responses: Optional[List] = None, previous_audio_paths: Optional[List] = None, save_prompt_file: Optional[str] = None, batch_info: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """Evaluate multiple audio choices in a single batch (optimization for example-level batching).
        
        Processes multiple evaluation requests together for efficient inference.
        
        Args:
            batch_requests: List of BatchRequest objects from batch_processor
            previous_conversations: Optional list of previous conversation histories (for multi-turn)
            previous_responses: Optional list of previous assistant responses (for multi-turn)
            
        Returns:
            List of result dictionaries, one per request
        """
        if self.processor is None:
            raise RuntimeError("Processor not initialized. Call _initialize_model() first.")
        # When using vLLM, self.model is None (vLLM handles inference)
        # When not using vLLM, self.model must be loaded
        if not self.use_vllm and self.model is None:
            raise RuntimeError("Model not initialized. Call _initialize_model() first.")
        if self.use_vllm and self.vllm_llm is None:
            raise RuntimeError("vLLM not initialized. Call _initialize_model() first.")
        
        # Extract prompts and prepare for batching
        if self.use_vllm and self.vllm_llm is not None:
            # For vLLM, we can batch text prompts directly
            return self._evaluate_batch_with_vllm(batch_requests, previous_conversations, previous_responses, previous_audio_paths, save_prompt_file, batch_info)
        else:
            # For transformers, we need to batch the multimodal inputs
            return self._evaluate_batch_with_transformers(batch_requests)
    
    def _evaluate_batch_with_vllm(self, batch_requests: List, previous_conversations: Optional[List] = None, previous_responses: Optional[List] = None, previous_audio_paths: Optional[List] = None, save_prompt_file: Optional[str] = None, batch_info: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """Batch evaluation using vLLM with multimodal support.
        
        For vLLM, we process audio to get text prompts and multimodal data, then batch the generation.
        
        Args:
            batch_requests: List of BatchRequest objects
            previous_conversations: Optional list of previous conversation histories (for multi-turn)
            previous_responses: Optional list of previous assistant responses (for multi-turn)
            previous_audio_paths: Optional list of previous audio paths (for multi-turn audio data)
            save_prompt_file: Optional file path to save processed prompts (first request only)
            batch_info: Optional dict with batch information (e.g., batch_idx, sentence_num)
        """
        # First, prepare all prompts and multimodal data (process audio to get text + mm_data)
        batch_inputs = []
        first_processed_text = None
        for idx, request in enumerate(batch_requests):
            try:
                # Process audio to get text prompt (same as single evaluation)
                context_paths = request.audio_paths[:-2] if len(request.audio_paths) > 2 else []
                option1_path = request.audio_paths[-2] if len(request.audio_paths) >= 2 else None
                option2_path = request.audio_paths[-1] if len(request.audio_paths) >= 1 else None
                
                if not option1_path or not option2_path:
                    error_msg = f"ERROR: Missing audio files for request {idx} (example_id: {request.example_id}, run_idx: {request.run_idx}, sentence_num: {request.sentence_num})\n"
                    error_msg += f"  option1_path: {option1_path}\n"
                    error_msg += f"  option2_path: {option2_path}\n"
                    error_msg += f"  audio_paths: {request.audio_paths}\n"
                    print(error_msg)
                    raise RuntimeError(error_msg)
                
                # Check if we have a previous conversation (multi-turn)
                if previous_conversations and idx < len(previous_conversations) and previous_conversations[idx] is not None:
                    # Multi-turn: append to previous conversation
                    # Deep copy to avoid modifying original (content lists need deep copy)
                    import copy
                    conversation = copy.deepcopy(previous_conversations[idx])
                    
                    # Add assistant response from previous turn if available
                    if previous_responses and idx < len(previous_responses) and previous_responses[idx] is not None:
                        # Parse the previous response to extract selected and reasoning
                        prev_response = previous_responses[idx]
                        import json
                        import re
                        
                        # Parse the response to get selected and reasoning
                        selected = ""
                        reasoning = ""
                        
                        if isinstance(prev_response, dict):
                            # Already parsed - extract fields
                            # Check for "selected_option" (from _parse_decision_from_dict) or "selected"
                            selected = prev_response.get("selected_option", prev_response.get("selected", ""))
                            reasoning = prev_response.get("reasoning", "")
                            
                            # Normalize selected to lowercase and ensure it's "option1" or "option2"
                            if selected:
                                selected = selected.lower().strip()
                                # Handle variations like "Option 1", "option 1", "option1", etc.
                                if "option" in selected:
                                    # Extract the number and format as "option1" or "option2"
                                    num_match = re.search(r'(\d+)', selected)
                                    if num_match:
                                        num = num_match.group(1)
                                        selected = f"option{num}"
                                elif selected in ["1", "one"]:
                                    selected = "option1"
                                elif selected in ["2", "two"]:
                                    selected = "option2"
                        elif isinstance(prev_response, str):
                            # Raw text response - parse it using _parse_qwen_response
                            try:
                                parsed = self._parse_qwen_response(prev_response)
                                if parsed:
                                    selected = parsed.get("selected", "")
                                    reasoning = parsed.get("reasoning", "")
                            except Exception as e:
                                # If parsing fails, try to extract JSON directly
                                try:
                                    json_match = re.search(r'\{[^{}]*"selected"[^{}]*\}', prev_response, re.DOTALL)
                                    if json_match:
                                        decision = json.loads(json_match.group())
                                        selected = decision.get("selected", "")
                                        reasoning = decision.get("reasoning", "")
                                except Exception:
                                    pass
                        
                        # Format as JSON string for assistant response
                        assistant_content = json.dumps({
                            "selected": selected,
                            "reasoning": reasoning
                        }, ensure_ascii=False)
                        
                        # Assistant content should be a list format for consistency with Qwen processor
                        conversation.append({"role": "assistant", "content": [{"type": "text", "text": assistant_content}]})
                    
                    # Build new user message for sentence 6
                    # Extract context and situation (should be in the original prompt)
                    context = ""
                    situation = ""
                    if "Context:" in request.prompt and "Situation:" in request.prompt:
                        # Parse the prompt to extract context and situation
                        import re
                        context_match = re.search(r'Context:\s*(.+?)(?:\n|$)', request.prompt, re.MULTILINE)
                        situation_match = re.search(r'Situation:\s*(.+?)(?:\n|$)', request.prompt, re.MULTILINE)
                        if context_match:
                            context = context_match.group(1).strip()
                        if situation_match:
                            situation = situation_match.group(1).strip()
                    
                    # Get selected audio path from sentence 4
                    selected_audio_path = None
                    if previous_audio_paths and idx < len(previous_audio_paths) and previous_audio_paths[idx] is not None:
                        # Find which option was selected in sentence 4
                        prev_response = previous_responses[idx] if previous_responses and idx < len(previous_responses) else None
                        if prev_response and isinstance(prev_response, dict):
                            selected = prev_response.get("selected", "").lower()
                            # previous_audio_paths contains: [context1, context2, context3, option1, option2]
                            prev_paths = previous_audio_paths[idx]
                            if len(prev_paths) >= 5:
                                if selected == "option1":
                                    selected_audio_path = prev_paths[-2]  # option1 (index -2)
                                elif selected == "option2":
                                    selected_audio_path = prev_paths[-1]  # option2 (index -1)
                                else:
                                    # Fallback: use option1 if selection is unclear
                                    selected_audio_path = prev_paths[-2]
                        else:
                            # Fallback: use option1 if no response available
                            prev_paths = previous_audio_paths[idx]
                            if len(prev_paths) >= 5:
                                selected_audio_path = prev_paths[-2]
                    
                    # Build user message with new format
                    qwen_prompt = self._build_qwen_evaluation_prompt(
                        request.prompt, len(context_paths),
                        sentence_num=request.sentence_num,
                        context=context, situation=situation
                    )
                    
                    # Split prompt and interleave text with audio items
                    content = []
                    prompt_parts, pattern_used = self._split_by_audio_tokens(qwen_prompt)
                    
                    # Order: selected_audio, sentence5, option1, option2
                    audio_paths_ordered = []
                    if selected_audio_path:
                        audio_paths_ordered.append(selected_audio_path)
                    if context_paths:
                        audio_paths_ordered.append(context_paths[0])  # Sentence 5
                    audio_paths_ordered.extend([option1_path, option2_path])
                    
                    # Validate: expected number of audio tokens should match number of audio files
                    expected_audio_count = len(audio_paths_ordered)
                    expected_prompt_parts = expected_audio_count + 1  # n audio tokens = n+1 text parts
                    if len(prompt_parts) != expected_prompt_parts:
                        error_msg = f"ERROR: Prompt structure mismatch for sentence 6 (request {idx}, example_id: {request.example_id})\n"
                        error_msg += f"  Expected {expected_prompt_parts} prompt parts (for {expected_audio_count} audio tokens), got {len(prompt_parts)}\n"
                        error_msg += f"  Audio files: {len(audio_paths_ordered)} (selected: {1 if selected_audio_path else 0}, sentence5: {1 if context_paths else 0}, options: 2)\n"
                        error_msg += f"  Prompt has {self._count_audio_tokens(qwen_prompt)} audio token placeholders\n"
                        if not selected_audio_path:
                            error_msg += f"  WARNING: selected_audio_path is None (previous response: {previous_responses[idx] if previous_responses and idx < len(previous_responses) else 'N/A'})\n"
                        print(error_msg)
                        raise RuntimeError(error_msg)
                    
                    # Validate selected audio path exists for sentence 6
                    if not selected_audio_path:
                        error_msg = f"ERROR: Missing selected audio path for sentence 6 (request {idx}, example_id: {request.example_id})\n"
                        error_msg += f"  Previous response: {previous_responses[idx] if previous_responses and idx < len(previous_responses) else 'None'}\n"
                        error_msg += f"  Previous audio paths: {previous_audio_paths[idx] if previous_audio_paths and idx < len(previous_audio_paths) else 'None'}\n"
                        print(error_msg)
                        raise RuntimeError(error_msg)
                    
                    audio_idx = 0
                    for i, part in enumerate(prompt_parts):
                        # Always add text part (even if empty, to maintain structure)
                        content.append({"type": "text", "text": part})
                        # Insert audio after each text part (except the last)
                        if i < len(prompt_parts) - 1:
                            if audio_idx >= len(audio_paths_ordered):
                                error_msg = f"ERROR: Not enough audio files for prompt tokens in sentence 6 (request {idx}, example_id: {request.example_id})\n"
                                error_msg += f"  Need {len(prompt_parts) - 1} audio files, have {len(audio_paths_ordered)}\n"
                                error_msg += f"  Audio paths: {audio_paths_ordered}\n"
                                print(error_msg)
                                raise RuntimeError(error_msg)
                            audio_file = self._load_audio(audio_paths_ordered[audio_idx])
                            content.append({"type": "audio", "audio": audio_file})
                            audio_idx += 1
                    
                    # Validate all audio files were used
                    if audio_idx != len(audio_paths_ordered):
                        error_msg = f"ERROR: Audio file count mismatch for sentence 6 (request {idx}, example_id: {request.example_id})\n"
                        error_msg += f"  Used {audio_idx} audio files, but have {len(audio_paths_ordered)}\n"
                        print(error_msg)
                        raise RuntimeError(error_msg)
                    
                    # Collect audio files for vLLM format
                    # For multi-turn, we need ALL audio from the entire conversation history
                    # The chat template will include audio tokens for all messages
                    audio_data_list = []
                    
                    # First, collect all audio from previous conversation (sentence 4)
                    # previous_audio_paths contains: [context1, context2, context3, option1, option2]
                    if previous_audio_paths and idx < len(previous_audio_paths) and previous_audio_paths[idx] is not None:
                        prev_paths = previous_audio_paths[idx]
                        if len(prev_paths) >= 5:
                            # Add all sentence 4 audio: 3 context + 2 options = 5 audios
                            for prev_path in prev_paths:
                                audio_data_list.append(self._load_audio_for_vllm(prev_path))
                        else:
                            error_msg = f"ERROR: Invalid previous_audio_paths for sentence 6 (request {idx}, example_id: {request.example_id})\n"
                            error_msg += f"  Expected 5 audio paths (3 context + 2 options), got {len(prev_paths)}\n"
                            print(error_msg)
                            raise RuntimeError(error_msg)
                    else:
                        error_msg = f"ERROR: Missing previous_audio_paths for sentence 6 (request {idx}, example_id: {request.example_id})\n"
                        print(error_msg)
                        raise RuntimeError(error_msg)
                    
                    # Then add sentence 6 audio: selected + sentence5 + option1 + option2
                    # Note: selected_audio_path is already in prev_paths, but we need it again for sentence 6 prompt
                    if selected_audio_path:
                        audio_data_list.append(self._load_audio_for_vllm(selected_audio_path))
                    else:
                        error_msg = f"ERROR: selected_audio_path is None when building audio_data_list for sentence 6 (request {idx})\n"
                        print(error_msg)
                        raise RuntimeError(error_msg)
                    
                    # Sentence 5 audio
                    if context_paths:
                        audio_data_list.append(self._load_audio_for_vllm(context_paths[0]))  # Sentence 5
                    else:
                        error_msg = f"ERROR: Missing sentence 5 audio for sentence 6 (request {idx}, example_id: {request.example_id})\n"
                        print(error_msg)
                        raise RuntimeError(error_msg)
                    
                    # Options
                    audio_data_list.append(self._load_audio_for_vllm(option1_path))
                    audio_data_list.append(self._load_audio_for_vllm(option2_path))
                    
                    # Total: 5 (sentence 4) + 4 (sentence 6) = 9 audio files
                    # But wait, the prompt text only has 4 audio tokens for sentence 6...
                    # Actually, the chat template should include all audio tokens from the conversation
                    # Let me check the actual prompt structure
                    
                    # Append new user message to conversation
                    conversation.append({"role": "user", "content": content})
                    
                else:
                    # Single-turn: build new conversation (sentence 4)
                    # Extract context and situation from base prompt
                    context = ""
                    situation = ""
                    if "Context:" in request.prompt and "Situation:" in request.prompt:
                        # Parse the prompt to extract context and situation
                        import re
                        context_match = re.search(r'Context:\s*(.+?)(?:\n|$)', request.prompt, re.MULTILINE)
                        situation_match = re.search(r'Situation:\s*(.+?)(?:\n|$)', request.prompt, re.MULTILINE)
                        if context_match:
                            context = context_match.group(1).strip()
                        if situation_match:
                            situation = situation_match.group(1).strip()
                    
                    # Build system message from prompt library (include persona if evaluator_config has identity)
                    from src.prompts.qwen_prompts import get_system_message
                    eval_cfg = getattr(self, "evaluator_config", None) or {}
                    system_message = get_system_message(
                        prompt_name=self.prompt_name,
                        identity_preset=eval_cfg.get("identity_preset"),
                        identity=eval_cfg.get("identity"),
                    )
                    
                    # Build user message with new format
                    use_s6_shortened = getattr(request, "use_s6_shortened", False)
                    use_s6_multiturn_factor = getattr(request, "use_s6_multiturn_factor", False)
                    qwen_prompt = self._build_qwen_evaluation_prompt(
                        request.prompt,
                        len(context_paths),
                        sentence_num=request.sentence_num,
                        context=context,
                        situation=situation,
                        use_s6_shortened=use_s6_shortened,
                        use_s6_multiturn_factor=use_s6_multiturn_factor,
                    )

                    # Split prompt and interleave text with audio items
                    # The audio token placeholders are removed and replaced with actual audio items
                    content = []
                    prompt_parts, pattern_used = self._split_by_audio_tokens(qwen_prompt)

                    # For sentence 4: 3 context audios + 2 option audios = 5 audio tokens
                    # For sentence 6 shortened: 1 context (s5) + 2 options = 3 audio tokens
                    # Order: context1, [context2, context3,] option1, option2
                    audio_paths_ordered = list(context_paths) + [option1_path, option2_path]
                    audio_idx = 0
                    
                    # Validate: expected number of audio tokens should match number of audio files
                    expected_audio_count = len(audio_paths_ordered)
                    expected_prompt_parts = expected_audio_count + 1  # n audio tokens = n+1 text parts
                    if len(prompt_parts) != expected_prompt_parts:
                        error_msg = f"ERROR: Prompt structure mismatch for sentence 4 (request {idx}, example_id: {request.example_id})\n"
                        error_msg += f"  Expected {expected_prompt_parts} prompt parts (for {expected_audio_count} audio tokens), got {len(prompt_parts)}\n"
                        error_msg += f"  Audio files: {len(audio_paths_ordered)} ({len(context_paths)} context + 2 options)\n"
                        error_msg += f"  Prompt has {self._count_audio_tokens(qwen_prompt)} audio token placeholders\n"
                        print(error_msg)
                        raise RuntimeError(error_msg)
                    
                    for i, part in enumerate(prompt_parts):
                        # Always add text part (even if empty, to maintain structure)
                        content.append({"type": "text", "text": part})
                        # Insert audio after each text part (except the last)
                        if i < len(prompt_parts) - 1:
                            if audio_idx >= len(audio_paths_ordered):
                                error_msg = f"ERROR: Not enough audio files for prompt tokens (request {idx}, example_id: {request.example_id})\n"
                                error_msg += f"  Need {len(prompt_parts) - 1} audio files, have {len(audio_paths_ordered)}\n"
                                error_msg += f"  Audio paths: {audio_paths_ordered}\n"
                                print(error_msg)
                                raise RuntimeError(error_msg)
                            audio_file = self._load_audio(audio_paths_ordered[audio_idx])
                            content.append({"type": "audio", "audio": audio_file})
                            audio_idx += 1
                    
                    # Validate all audio files were used
                    if audio_idx != len(audio_paths_ordered):
                        error_msg = f"ERROR: Audio file count mismatch for sentence 4 (request {idx}, example_id: {request.example_id})\n"
                        error_msg += f"  Used {audio_idx} audio files, but have {len(audio_paths_ordered)}\n"
                        print(error_msg)
                        raise RuntimeError(error_msg)
                    
                    # Collect all audio files for vLLM format (in order: context + options)
                    audio_data_list = []
                    for ctx_path in context_paths:
                        audio_data_list.append(self._load_audio_for_vllm(ctx_path))
                    audio_data_list.append(self._load_audio_for_vllm(option1_path))
                    audio_data_list.append(self._load_audio_for_vllm(option2_path))
                    
                    # Build conversation with system message
                    # Qwen processor expects system content to be a list format like user content
                    conversation = [
                        {"role": "system", "content": [{"type": "text", "text": system_message}]},
                        {"role": "user", "content": content}
                    ]
                
                # Validate conversation structure before applying chat template
                if not conversation:
                    error_msg = f"ERROR: Empty conversation for request {idx} (example_id: {request.example_id})\n"
                    print(error_msg)
                    raise RuntimeError(error_msg)
                
                # Validate content structure
                user_messages = [msg for msg in conversation if msg.get("role") == "user"]
                if not user_messages:
                    error_msg = f"ERROR: No user message in conversation for request {idx} (example_id: {request.example_id})\n"
                    error_msg += f"  Conversation: {conversation}\n"
                    print(error_msg)
                    raise RuntimeError(error_msg)
                
                user_content = user_messages[-1].get("content", [])
                if not user_content:
                    error_msg = f"ERROR: Empty user content for request {idx} (example_id: {request.example_id})\n"
                    print(error_msg)
                    raise RuntimeError(error_msg)
                
                # Count audio items in content (for current user message)
                audio_items = [item for item in user_content if item.get("type") == "audio"]
                text_items = [item for item in user_content if item.get("type") == "text"]
                if len(audio_items) == 0:
                    error_msg = f"ERROR: No audio items in content for request {idx} (example_id: {request.example_id})\n"
                    error_msg += f"  Content items: {len(user_content)} (text: {len(text_items)}, audio: {len(audio_items)})\n"
                    print(error_msg)
                    raise RuntimeError(error_msg)
                
                # Count ALL audio items in the entire conversation (for multi-turn, this includes previous messages)
                total_audio_in_conversation = 0
                for msg in conversation:
                    msg_content = msg.get("content", [])
                    if isinstance(msg_content, list):
                        for item in msg_content:
                            if isinstance(item, dict) and item.get("type") == "audio":
                                total_audio_in_conversation += 1
                
                # Validate that audio_data_list matches total audio in conversation
                if len(audio_data_list) != total_audio_in_conversation:
                    error_msg = f"ERROR: Audio count mismatch between conversation and audio_data_list for request {idx} (example_id: {request.example_id}, sentence_num: {request.sentence_num})\n"
                    error_msg += f"  Total audio items in conversation: {total_audio_in_conversation}\n"
                    error_msg += f"  Audio files in audio_data_list: {len(audio_data_list)}\n"
                    error_msg += f"  This will cause IndexError in vLLM (audio_seqlens[audio_idx])\n"
                    if request.sentence_num == 6:
                        error_msg += f"  For sentence 6 multi-turn, expected: 5 (sentence 4) + 4 (sentence 6) = 9 total\n"
                        # Count audio per message
                        for i, msg in enumerate(conversation):
                            msg_content = msg.get("content", [])
                            if isinstance(msg_content, list):
                                msg_audio = sum(1 for item in msg_content if isinstance(item, dict) and item.get("type") == "audio")
                                error_msg += f"    Message {i} ({msg.get('role')}): {msg_audio} audio items\n"
                    print(error_msg)
                    raise RuntimeError(error_msg)
                
                # Apply chat template to get text prompt
                import warnings
                import logging
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*System prompt modified.*")
                    old_level = logging.root.level
                    logging.root.setLevel(logging.ERROR)
                    try:
                        text = self.processor.apply_chat_template(
                            conversation,
                            add_generation_prompt=True,
                            tokenize=False
                        )
                    except Exception as e:
                        error_msg = f"ERROR: Failed to apply chat template for request {idx} (example_id: {request.example_id})\n"
                        error_msg += f"  Error: {str(e)}\n"
                        error_msg += f"  Conversation structure: {[msg.get('role') for msg in conversation]}\n"
                        error_msg += f"  User content items: {len(user_content)} (text: {len(text_items)}, audio: {len(audio_items)})\n"
                        import traceback
                        error_msg += f"  Traceback:\n{traceback.format_exc()}\n"
                        print(error_msg)
                        raise RuntimeError(error_msg) from e
                    finally:
                        logging.root.setLevel(old_level)
                
                # Validate processed text is not empty
                if not text or not text.strip():
                    error_msg = f"ERROR: Empty processed text from chat template for request {idx} (example_id: {request.example_id})\n"
                    error_msg += f"  Conversation: {conversation}\n"
                    print(error_msg)
                    raise RuntimeError(error_msg)
                
                # Count audio tokens in processed text to validate against audio_data_list
                # For multi-turn (sentence 6), the chat template includes ALL audio from the conversation
                # Support both Qwen 2.5 and Qwen 3 formats
                audio_token_count = self._count_audio_tokens(text)
                if audio_token_count != len(audio_data_list):
                    error_msg = f"ERROR: Audio token count mismatch for request {idx} (example_id: {request.example_id}, sentence_num: {request.sentence_num})\n"
                    error_msg += f"  Audio tokens in processed text: {audio_token_count}\n"
                    error_msg += f"  Audio files in audio_data_list: {len(audio_data_list)}\n"
                    error_msg += f"  Total audio items in conversation: {total_audio_in_conversation}\n"
                    error_msg += f"  This will cause IndexError in vLLM when processing audio_seqlens[audio_idx]\n"
                    if request.sentence_num == 6:
                        error_msg += f"  For sentence 6 multi-turn, expected: 5 (sentence 4) + 4 (sentence 6) = 9 total\n"
                        if previous_audio_paths and idx < len(previous_audio_paths) and previous_audio_paths[idx]:
                            error_msg += f"  Previous audio paths count: {len(previous_audio_paths[idx])}\n"
                        # Show breakdown
                        for i, msg in enumerate(conversation):
                            msg_content = msg.get("content", [])
                            if isinstance(msg_content, list):
                                msg_audio = sum(1 for item in msg_content if isinstance(item, dict) and item.get("type") == "audio")
                                if msg_audio > 0:
                                    error_msg += f"    Message {i} ({msg.get('role')}): {msg_audio} audio items\n"
                    print(error_msg)
                    raise RuntimeError(error_msg)
                
                # Save first request's processed text if requested
                if idx == 0 and save_prompt_file is not None:
                    first_processed_text = text
                
                # Prepare multimodal data in vLLM format: list of (audio_array, sample_rate) tuples
                # According to vLLM docs: https://docs.vllm.ai/en/v0.7.3/getting_started/examples/audio_language.html
                # Check that we have audio data - this is required for multimodal evaluation
                if not audio_data_list:
                    raise ValueError(
                        f"No audio data found for evaluation. "
                        f"Expected audio files but got empty audio_data_list. "
                        f"Context paths: {context_paths}, Option1: {option1_path}, Option2: {option2_path}"
                    )
                
                # Validate audio data format
                for i, audio_data in enumerate(audio_data_list):
                    if not isinstance(audio_data, (tuple, list)) or len(audio_data) != 2:
                        raise ValueError(
                            f"Invalid audio data format at index {i}. "
                            f"Expected (audio_array, sample_rate) tuple, got {type(audio_data)}"
                        )
                    audio_array, sample_rate = audio_data
                    if audio_array is None or len(audio_array) == 0:
                        raise ValueError(
                            f"Empty or None audio array at index {i}. "
                            f"Audio file may be corrupted or empty."
                        )
                
                mm_data = {
                    "audio": audio_data_list  # List of (audio_array, sample_rate) tuples
                }
                
                # Build input dict with multimodal data
                input_dict = {
                    "prompt": text,
                    "multi_modal_data": mm_data
                }
                
                batch_inputs.append(input_dict)
            except Exception as e:
                error_msg = f"ERROR: Failed to build prompt for request {idx} (example_id: {request.example_id if 'request' in locals() else 'unknown'}, sentence_num: {request.sentence_num if 'request' in locals() else 'unknown'})\n"
                error_msg += f"  Error: {str(e)}\n"
                error_msg += f"  Error type: {type(e).__name__}\n"
                import traceback
                error_msg += f"  Traceback:\n{traceback.format_exc()}\n"
                print(error_msg)
                raise RuntimeError(error_msg) from e
        
        # Validate all inputs were built successfully
        if len(batch_inputs) != len(batch_requests):
            error_msg = f"ERROR: Input count mismatch: {len(batch_inputs)} inputs for {len(batch_requests)} requests\n"
            print(error_msg)
            raise RuntimeError(error_msg)
        
        # Check for None inputs (should not happen if validation above works)
        none_indices = [i for i, inp in enumerate(batch_inputs) if inp is None]
        if none_indices:
            error_msg = f"ERROR: Found {len(none_indices)} None inputs at indices: {none_indices}\n"
            error_msg += f"  This should not happen - all inputs should be validated above\n"
            print(error_msg)
            raise RuntimeError(error_msg)
        
        valid_inputs = batch_inputs
        
        # Debug: Print prompts before feeding to vLLM
        # print("\n" + "="*70)
        # print("DEBUG: Prompts being fed to vLLM (Qwen model)")
        # print("="*70)
        # for idx, inp in enumerate(valid_inputs):
        #     print(f"\n[Request {idx + 1}/{len(valid_inputs)}]")
        #     print(f"Prompt text ({len(inp['prompt'])} chars):")
        #     print("-" * 70)
        #     print(inp['prompt'])
        #     print("-" * 70)
        #     if 'multi_modal_data' in inp and inp['multi_modal_data']:
        #         mm_data = inp['multi_modal_data']
        #         if 'audio' in mm_data:
        #             print(f"Audio data: {len(mm_data['audio'])} audio file(s)")
        #             for i, audio_item in enumerate(mm_data['audio']):
        #                 if isinstance(audio_item, (tuple, list)) and len(audio_item) == 2:
        #                     audio_array, sample_rate = audio_item
        #                     print(f"  Audio {i+1}: shape={audio_array.shape if hasattr(audio_array, 'shape') else len(audio_array)}, sample_rate={sample_rate}")
        #                 else:
        #                     print(f"  Audio {i+1}: {type(audio_item)}")
        #         else:
        #             print("Audio data: None")
        #     else:
        #         print("Multi-modal data: None")
        # print("="*70 + "\n")
        
        # Batch generate with vLLM
        try:
            generated_texts = self._generate_batch_with_vllm(valid_inputs, max_new_tokens=1024)
        except Exception as e:
            # Don't fall back - stop and show error as requested
            error_msg = f"ERROR: vLLM batch generation failed for batch (sentence_num: {batch_info.get('sentence_num', 'unknown') if batch_info else 'unknown'})\n"
            error_msg += f"  Error: {str(e)}\n"
            error_msg += f"  Error type: {type(e).__name__}\n"
            error_msg += f"  Number of inputs: {len(valid_inputs)}\n"
            import traceback
            error_msg += f"  Traceback:\n{traceback.format_exc()}\n"
            print(error_msg)
            raise RuntimeError(error_msg) from e
        
        # Save processed text to file if requested (first request only)
        if first_processed_text is not None and save_prompt_file is not None:
            from pathlib import Path
            prompt_path = Path(save_prompt_file)
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            sentence_num = batch_info.get("sentence_num", "unknown") if batch_info else "unknown"
            batch_idx = batch_info.get("batch_idx", "unknown") if batch_info else "unknown"
            example_id = batch_requests[0].example_id if batch_requests else "unknown"
            run_idx = batch_requests[0].run_idx if batch_requests else "unknown"
            
            # Get audio paths in order for the first request
            first_request = batch_requests[0]
            audio_paths_ordered = []
            if sentence_num == 4:
                # Sentence 4: context_paths + [option1_path, option2_path]
                context_paths = first_request.audio_paths[:-2] if len(first_request.audio_paths) > 2 else []
                option1_path = first_request.audio_paths[-2] if len(first_request.audio_paths) >= 2 else None
                option2_path = first_request.audio_paths[-1] if len(first_request.audio_paths) >= 1 else None
                audio_paths_ordered = list(context_paths) + [option1_path, option2_path]
            elif sentence_num == 6:
                use_s6_multiturn_factor = getattr(first_request, "use_s6_multiturn_factor", False)
                if use_s6_multiturn_factor:
                    # Multiturn-factor: all 7 audios in request (S1, S2, S3, S4, S5, Option1, Option2)
                    audio_paths_ordered = list(first_request.audio_paths) if first_request.audio_paths else []
                else:
                    # MCQ multi-turn S6: previous audio (5 files) + [selected_audio, sentence5, option1, option2]
                    # Order in prompt: selected_audio, sentence5, option1, option2
                    audio_paths_ordered = []
                    if previous_audio_paths and len(previous_audio_paths) > 0 and previous_audio_paths[0] is not None:
                        prev_paths = previous_audio_paths[0]
                        audio_paths_ordered.append(f"[Previous Sentence 4 Audio ({len(prev_paths)} files):]")
                        audio_paths_ordered.extend(prev_paths)
                        audio_paths_ordered.append(f"[Current Sentence 6 Audio:]")

                    context_paths = first_request.audio_paths[:-2] if len(first_request.audio_paths) > 2 else []
                    option1_path = first_request.audio_paths[-2] if len(first_request.audio_paths) >= 2 else None
                    option2_path = first_request.audio_paths[-1] if len(first_request.audio_paths) >= 1 else None

                    # Determine selected audio path from previous S4 response
                    selected_audio_path = None
                    if previous_audio_paths and len(previous_audio_paths) > 0 and previous_audio_paths[0] is not None:
                        prev_paths = previous_audio_paths[0]
                        if len(prev_paths) >= 5:
                            if previous_responses and len(previous_responses) > 0:
                                prev_response = previous_responses[0]
                                if isinstance(prev_response, dict):
                                    selected = prev_response.get("selected", "").lower()
                                    if selected == "option1":
                                        selected_audio_path = prev_paths[-2]
                                    elif selected == "option2":
                                        selected_audio_path = prev_paths[-1]
                                    else:
                                        selected_audio_path = prev_paths[-2]  # Fallback
                                else:
                                    selected_audio_path = prev_paths[-2]  # Fallback
                            else:
                                selected_audio_path = prev_paths[-2]  # Fallback

                    if selected_audio_path:
                        audio_paths_ordered.append(selected_audio_path)
                    if context_paths:
                        audio_paths_ordered.append(context_paths[0])  # Sentence 5
                    if option1_path:
                        audio_paths_ordered.append(option1_path)
                    if option2_path:
                        audio_paths_ordered.append(option2_path)
            
            with open(prompt_path, "a", encoding="utf-8") as f:
                f.write(f"\n{'='*70}\n")
                f.write(f"Batch {batch_idx} - Sentence {sentence_num} Processed Text (First Request)\n")
                f.write(f"{'='*70}\n")
                f.write(f"Example ID: {example_id}\n")
                f.write(f"Run Index: {run_idx}\n")
                f.write(f"\nAudio Files (in order as they appear in the prompt):\n{'-'*70}\n")
                for i, audio_path in enumerate(audio_paths_ordered, 1):
                    if isinstance(audio_path, str) and audio_path.startswith("["):
                        # Section marker
                        f.write(f"{audio_path}\n")
                    else:
                        f.write(f"  {i}. {audio_path}\n")
                f.write(f"{'-'*70}\n")
                f.write(f"\nProcessed Text (after chat template, before sending to Qwen):\n{'-'*70}\n")
                f.write(f"{first_processed_text}\n")
                f.write(f"{'-'*70}\n\n")
        
        # Map results back to all requests
        # Since we validate all inputs above, all should be valid and in order
        if len(generated_texts) != len(batch_requests):
            error_msg = f"ERROR: Result count mismatch: {len(generated_texts)} results for {len(batch_requests)} requests\n"
            print(error_msg)
            raise RuntimeError(error_msg)
        
        results = []
        for i, (request, decision_response) in enumerate(zip(batch_requests, generated_texts)):
            try:
                result = self._parse_qwen_response(decision_response)
                # Ensure raw_response is included
                if "raw_response" not in result:
                    result["raw_response"] = decision_response
                results.append(result)
            except Exception as e:
                error_msg = f"ERROR: Failed to parse response for request {i} (example_id: {request.example_id})\n"
                error_msg += f"  Error: {str(e)}\n"
                error_msg += f"  Response: {decision_response[:200] if decision_response else 'None'}...\n"
                print(error_msg)
                results.append({
                    "error": f"Failed to parse response: {str(e)}",
                    "raw_response": decision_response if decision_response else ""
                })
        
        return results
    
    def _evaluate_batch_with_transformers(self, batch_requests: List) -> List[Dict[str, Any]]:
        """Batch evaluation using transformers (multimodal batching).
        
        For transformers, we batch the processor and model.generate() calls.
        """
        # Prepare all conversations
        conversations = []
        for request in batch_requests:
            try:
                context_paths = request.audio_paths[:-2] if len(request.audio_paths) > 2 else []
                option1_path = request.audio_paths[-2] if len(request.audio_paths) >= 2 else None
                option2_path = request.audio_paths[-1] if len(request.audio_paths) >= 1 else None
                
                if not option1_path or not option2_path:
                    conversations.append(None)
                    continue
                
                qwen_prompt = self._build_qwen_evaluation_prompt(request.prompt, len(context_paths))
                content = [{"type": "text", "text": qwen_prompt}]
                
                for i, ctx_path in enumerate(context_paths, 1):
                    audio_file = self._load_audio(ctx_path)
                    content.append({"type": "audio", "audio": audio_file})
                    if len(context_paths) > 1:
                        content.append({"type": "text", "text": f"Context audio {i}."})
                
                audio1 = self._load_audio(option1_path)
                audio2 = self._load_audio(option2_path)
                content.append({"type": "audio", "audio": audio1})
                content.append({"type": "text", "text": "This is Option 1."})
                content.append({"type": "audio", "audio": audio2})
                content.append({"type": "text", "text": "This is Option 2. Which option is more appropriate?"})
                
                conversation = [{"role": "user", "content": content}]
                conversations.append(conversation)
            except Exception as e:
                conversations.append(None)
        
        # Process valid conversations
        results = []
        import torch
        import warnings
        import logging
        
        for i, conversation in enumerate(conversations):
            if conversation is None:
                results.append({"error": "Failed to prepare conversation"})
                continue
            
            try:
                # Apply chat template and process multimodal info
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*System prompt modified.*")
                    old_level = logging.root.level
                    logging.root.setLevel(logging.ERROR)
                    try:
                        text = self.processor.apply_chat_template(
                            conversation,
                            add_generation_prompt=True,
                            tokenize=False
                        )
                    finally:
                        logging.root.setLevel(old_level)
                
                audios, images, videos = self.process_mm_info(conversation, use_audio_in_video=True)
                
                # Prepare inputs
                inputs = self.processor(
                    text=text,
                    audio=audios,
                    images=images,
                    videos=videos,
                    return_tensors="pt",
                    padding=True,
                    use_audio_in_video=True
                )
                # Move to model device and dtype - handle vLLM case (self.model is None)
                if self._model_device is not None:
                    device = self._model_device
                    dtype = self._model_dtype
                elif self.model is not None:
                    device = self.model.device
                    dtype = self.model.dtype
                else:
                    # Fallback: use self.device and default dtype
                    import torch
                    device = torch.device(self.device)
                    dtype = torch.float16 if self.torch_dtype == "float16" else torch.float32
                inputs = inputs.to(device).to(dtype)
                
                # Generate - this method should only be called when not using vLLM
                if self.model is None:
                    raise RuntimeError("Model not initialized. This method should only be called when not using vLLM.")
                
                with torch.no_grad():
                    text_ids = self.model.generate(
                        **inputs,
                        use_audio_in_video=True,
                        max_new_tokens=1024,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=self.processor.tokenizer.eos_token_id,
                        return_audio=False
                    )
                
                # Decode
                output_text = self.processor.batch_decode(
                    text_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False
                )
                decision_response = output_text[0] if isinstance(output_text, list) else output_text
                result = self._parse_qwen_response(decision_response)
                # Ensure raw_response is included
                if "raw_response" not in result:
                    result["raw_response"] = decision_response
                results.append(result)
            except Exception as e:
                results.append({"error": str(e)})
        
        return results
    
    def evaluate_tone_batch(self, batch_requests: List, save_prompt_file: Optional[str] = None, batch_info: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """Evaluate tone matching in batch (for tone evaluation task).
        
        Similar to evaluate_audio_choice_batch but for tone evaluation:
        - Each request has 2 audio files (high and low EQ tones)
        - Uses tone prompts from tone_prompts.py
        - Returns raw responses for parsing (not parsed internally)
        
        Args:
            batch_requests: List of BatchRequest objects (each with 2 audio_paths)
            save_prompt_file: Optional file path to save processed prompts (first request only)
            batch_info: Optional dict with batch information
        
        Returns:
            List of result dictionaries with "raw_response" field
        """
        if self.processor is None:
            raise RuntimeError("Processor not initialized. Call _initialize_model() first.")
        if self.use_vllm and self.vllm_llm is None:
            raise RuntimeError("vLLM not initialized. Call _initialize_model() first.")
        if not self.use_vllm and self.model is None:
            raise RuntimeError("Model not initialized. Call _initialize_model() first.")
        
        if self.use_vllm and self.vllm_llm is not None:
            return self._evaluate_tone_batch_with_vllm(batch_requests, save_prompt_file, batch_info)
        else:
            return self._evaluate_tone_batch_with_transformers(batch_requests)
    
    def _evaluate_tone_batch_with_vllm(self, batch_requests: List, save_prompt_file: Optional[str] = None, batch_info: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """Batch tone evaluation using vLLM."""
        from src.prompts.tone_prompts import get_system_message
        
        batch_inputs = []
        first_processed_text = None
        
        for idx, request in enumerate(batch_requests):
            try:
                # Tone evaluation has exactly 2 audio files
                if len(request.audio_paths) != 2:
                    error_msg = f"ERROR: Tone evaluation requires exactly 2 audio files, got {len(request.audio_paths)} (request {idx}, example_id: {request.example_id})"
                    print(error_msg)
                    raise RuntimeError(error_msg)
                
                audio1_path = request.audio_paths[0]
                audio2_path = request.audio_paths[1]
                
                if not audio1_path or not audio2_path:
                    error_msg = f"ERROR: Missing audio files for tone evaluation (request {idx}, example_id: {request.example_id})"
                    print(error_msg)
                    raise RuntimeError(error_msg)
                
                # Build conversation for tone evaluation
                system_message = get_system_message(self.prompt_name)
                
                # Split prompt and interleave with audio
                content = []
                prompt_parts, pattern_used = self._split_by_audio_tokens(request.prompt)
                
                if len(prompt_parts) != 3:  # 2 audio tokens = 3 text parts
                    error_msg = f"ERROR: Tone prompt should have exactly 2 audio tokens, got {len(prompt_parts) - 1} (request {idx})"
                    print(error_msg)
                    raise RuntimeError(error_msg)
                
                # Interleave text and audio
                for i, part in enumerate(prompt_parts):
                    content.append({"type": "text", "text": part})
                    if i < len(prompt_parts) - 1:
                        # Insert audio
                        if i == 0:
                            audio_file = self._load_audio(audio1_path)
                        else:
                            audio_file = self._load_audio(audio2_path)
                        content.append({"type": "audio", "audio": audio_file})
                
                conversation = [
                    {"role": "system", "content": [{"type": "text", "text": system_message}]},
                    {"role": "user", "content": content}
                ]
                
                # Apply chat template
                try:
                    text = self.processor.apply_chat_template(
                        conversation, tokenize=False, add_generation_prompt=True
                    )
                except Exception as e:
                    error_msg = f"ERROR: Failed to apply chat template for tone evaluation (request {idx}, example_id: {request.example_id}): {e}"
                    print(error_msg)
                    raise RuntimeError(error_msg)
                
                if not text or not text.strip():
                    error_msg = f"ERROR: Empty processed text from chat template (request {idx}, example_id: {request.example_id})"
                    print(error_msg)
                    raise RuntimeError(error_msg)
                
                # Save first processed text for debugging
                if idx == 0 and save_prompt_file:
                    try:
                        with open(save_prompt_file, "w", encoding="utf-8") as f:
                            f.write(f"=== Tone Evaluation Prompt (Batch {batch_info.get('batch_idx', '?')}, Sentence {batch_info.get('sentence_num', '?')}) ===\n\n")
                            f.write(f"Example ID: {request.example_id}\n")
                            f.write(f"\nAudio Files (in order as they appear in the prompt):\n{'-'*70}\n")
                            f.write(f"  1. {audio1_path} (Audio [A])\n")
                            f.write(f"  2. {audio2_path} (Audio [B])\n")
                            f.write(f"{'-'*70}\n")
                            f.write(f"\nProcessed Text (after chat template, before sending to Qwen):\n{'-'*70}\n")
                            f.write(text)
                            f.write(f"\n{'-'*70}\n")
                    except Exception as e:
                        print(f"  ⚠ Warning: Could not save prompt to {save_prompt_file}: {e}")
                
                # Load audio for vLLM format
                audio1_data = self._load_audio_for_vllm(audio1_path)
                audio2_data = self._load_audio_for_vllm(audio2_path)
                
                # Count audio tokens in processed text (support both Qwen 2.5 and Qwen 3 formats)
                audio_token_count = self._count_audio_tokens(text)
                if audio_token_count != 2:
                    error_msg = f"ERROR: Processed text should have exactly 2 audio tokens, got {audio_token_count} (request {idx}, example_id: {request.example_id})"
                    print(error_msg)
                    raise RuntimeError(error_msg)
                
                batch_input = {
                    "prompt": text,
                    "multi_modal_data": {
                        "audio": [audio1_data, audio2_data]
                    }
                }
                
                batch_inputs.append(batch_input)
                
            except Exception as e:
                error_msg = f"ERROR: Failed to prepare tone evaluation request {idx} (example_id: {request.example_id if 'request' in locals() else 'unknown'}): {e}"
                print(error_msg)
                import traceback
                traceback.print_exc()
                raise RuntimeError(error_msg)
        
        # Generate with vLLM
        try:
            responses = self._generate_batch_with_vllm(batch_inputs, max_new_tokens=1024)
        except Exception as e:
            error_msg = f"ERROR: vLLM generation failed for tone evaluation batch: {e}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            raise RuntimeError(error_msg)
        
        # Return results with raw_response
        results = []
        for response in responses:
            results.append({
                "raw_response": response
            })
        
        return results
    
    def _evaluate_tone_batch_with_transformers(self, batch_requests: List) -> List[Dict[str, Any]]:
        """Batch tone evaluation using transformers (not vLLM)."""
        from src.prompts.tone_prompts import get_system_message
        
        results = []
        
        for request in batch_requests:
            try:
                if len(request.audio_paths) != 2:
                    results.append({"error": f"Tone evaluation requires exactly 2 audio files, got {len(request.audio_paths)}"})
                    continue
                
                audio1_path = request.audio_paths[0]
                audio2_path = request.audio_paths[1]
                
                # Build conversation
                system_message = get_system_message(self.prompt_name)
                content = []
                prompt_parts, pattern_used = self._split_by_audio_tokens(request.prompt)
                
                for i, part in enumerate(prompt_parts):
                    content.append({"type": "text", "text": part})
                    if i < len(prompt_parts) - 1:
                        if i == 0:
                            audio_file = self._load_audio(audio1_path)
                        else:
                            audio_file = self._load_audio(audio2_path)
                        content.append({"type": "audio", "audio": audio_file})
                
                conversation = [
                    {"role": "system", "content": [{"type": "text", "text": system_message}]},
                    {"role": "user", "content": content}
                ]
                
                # Process with transformers
                inputs = self.processor.apply_chat_template(
                    conversation, return_tensors="pt", add_generation_prompt=True
                ).to(self.model.device)
                
                mm_inputs = self.processor.process_mm_info(
                    conversation, self.model.config, inputs
                )
                
                # Generate
                text_ids = self.model.generate(
                        **inputs, 
                    **mm_inputs,
                    max_new_tokens=1024,
                        do_sample=False,
                        use_cache=True,
                    pad_token_id=self.processor.tokenizer.eos_token_id,
                    return_audio=False
                )
                
                # Decode
                output_text = self.processor.batch_decode(
                    text_ids, 
                    skip_special_tokens=True, 
                    clean_up_tokenization_spaces=False
                )
                response = output_text[0] if isinstance(output_text, list) else output_text
                
                results.append({
                    "raw_response": response
                })
            except Exception as e:
                results.append({"error": str(e)})
        
        return results
    
    def _generate_with_vllm(self, prompt: str, max_new_tokens: int = 1024) -> str:
        """Generate text using vLLM (single prompt).
        
        Args:
            prompt: Text prompt (already processed with chat template)
            max_new_tokens: Maximum number of tokens to generate
            
        Returns:
            Generated text response
        """
        return self._generate_batch_with_vllm([prompt], max_new_tokens)[0]

    def generate_text(self, prompt: str, max_new_tokens: int = 1024) -> str:
        """Generate text from a raw prompt (text-only, no audio).
        
        Uses the same model/processor as audio evaluation. Applies chat template
        and runs vLLM text-only generation. For use by text evaluator.
        
        Args:
            prompt: Raw text prompt (will be wrapped in chat template)
            max_new_tokens: Maximum tokens to generate
            
        Returns:
            Generated text response
        """
        if self.vllm_llm is None:
            raise RuntimeError("vLLM required for text-only generation. Use --use-vllm.")
        conversation = [
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        ]
        import warnings
        import logging
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*System prompt modified.*")
            old_level = logging.root.level
            logging.root.setLevel(logging.ERROR)
            try:
                text = self.processor.apply_chat_template(
                    conversation,
                    add_generation_prompt=True,
                    tokenize=False,
                )
            finally:
                logging.root.setLevel(old_level)
        return self._generate_batch_with_vllm([{"prompt": text}], max_new_tokens)[0]

    def generate_text_batch(self, prompts: List[str], max_new_tokens: int = 1024) -> List[str]:
        """Batch text generation - same as generate_text but for multiple prompts."""
        if self.vllm_llm is None:
            raise RuntimeError("vLLM required for text-only generation. Use --use-vllm.")
        if not prompts:
            return []
        import warnings
        import logging
        formatted = []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*System prompt modified.*")
            old_level = logging.root.level
            logging.root.setLevel(logging.ERROR)
            try:
                for prompt in prompts:
                    conversation = [
                        {"role": "user", "content": [{"type": "text", "text": prompt}]}
                    ]
                    text = self.processor.apply_chat_template(
                        conversation,
                        add_generation_prompt=True,
                        tokenize=False,
                    )
                    formatted.append({"prompt": text})
            finally:
                logging.root.setLevel(old_level)
        return self._generate_batch_with_vllm(formatted, max_new_tokens)
    
    def _generate_batch_with_vllm(self, inputs: list, max_new_tokens: int = 1024) -> list:
        """Generate text using vLLM with batching support and multimodal data.
        
        According to vLLM tutorial: https://docs.vllm.ai/en/v0.7.3/getting_started/examples/audio_language.html
        Format: inputs = {"prompt": prompt, "multi_modal_data": mm_data}
        where mm_data["audio"] is a list of (audio_array, sample_rate) tuples.
        
        Args:
            inputs: List of input dicts, each with format:
                {"prompt": str, "multi_modal_data": {"audio": ..., "image": ..., "video": ...}}
                or list of text prompts (for backward compatibility)
            max_new_tokens: Maximum number of tokens to generate
            
        Returns:
            List of generated text responses
        """
        if self.vllm_llm is None:
            raise RuntimeError("vLLM not initialized")
        
        try:
            # Import SamplingParams from vllm
            from vllm import SamplingParams
            
            # Create SamplingParams object (not dict)
            sampling_params = SamplingParams(
                max_tokens=max_new_tokens,
                temperature=0.8,  # Greedy decoding
                stop=None
            )
            
            # Check if inputs are in the new format (dict with prompt and optionally multi_modal_data)
            # or old format (just text prompts)
            if inputs and isinstance(inputs[0], dict) and "prompt" in inputs[0]:
                # New format: inputs with prompt and optionally multi_modal_data
                # According to vLLM docs: https://docs.vllm.ai/en/v0.7.3/getting_started/examples/audio_language.html
                # Format: list of {"prompt": prompt, "multi_modal_data": mm_data} dicts
                # where mm_data["audio"] is a list of (audio_array, sample_rate) tuples
                # Note: multi_modal_data is optional - only include if present
                
                # Validate and clean inputs before passing to vLLM
                cleaned_inputs = []
                for inp in inputs:
                    if not isinstance(inp, dict) or "prompt" not in inp:
                        raise ValueError(f"Invalid input format: expected dict with 'prompt' key, got {type(inp)}")
                    
                    cleaned_inp = {"prompt": inp["prompt"]}
                    
                    # Only include multi_modal_data if it exists and is not empty
                    if "multi_modal_data" in inp and inp["multi_modal_data"]:
                        mm_data = inp["multi_modal_data"]
                        
                        # Check that mm_data has audio - this is required for multimodal evaluation
                        if "audio" not in mm_data or not mm_data["audio"]:
                            raise ValueError(
                                f"multi_modal_data must contain 'audio' with non-empty list. "
                                f"Got mm_data keys: {list(mm_data.keys())}, "
                                f"audio present: {'audio' in mm_data}, "
                                f"audio value: {mm_data.get('audio', 'N/A')}"
                            )
                        
                        # Ensure audio is a list of tuples
                        if not isinstance(mm_data["audio"], list):
                            raise ValueError(f"multi_modal_data['audio'] must be a list, got {type(mm_data['audio'])}")
                        
                        if len(mm_data["audio"]) == 0:
                            raise ValueError(
                                f"multi_modal_data['audio'] is empty. "
                                f"Expected list of (audio_array, sample_rate) tuples, got empty list."
                            )
                        
                        # Filter out None or invalid entries and validate format
                        valid_audio = []
                        for i, audio_item in enumerate(mm_data["audio"]):
                            if audio_item is None:
                                raise ValueError(f"None audio entry at index {i} in multi_modal_data['audio']")
                            if not isinstance(audio_item, (tuple, list)) or len(audio_item) != 2:
                                raise ValueError(
                                    f"Invalid audio format at index {i}. "
                                    f"Expected (audio_array, sample_rate) tuple, got {type(audio_item)} with length {len(audio_item) if hasattr(audio_item, '__len__') else 'N/A'}"
                                )
                            audio_array, sample_rate = audio_item
                            if audio_array is None or (hasattr(audio_array, '__len__') and len(audio_array) == 0):
                                raise ValueError(f"Empty or None audio array at index {i} in multi_modal_data['audio']")
                            valid_audio.append(audio_item)
                        
                        # Update with validated audio list
                        mm_data["audio"] = valid_audio
                        cleaned_inp["multi_modal_data"] = mm_data
                    
                    cleaned_inputs.append(cleaned_inp)
                
                # According to vLLM docs, pass inputs as positional argument for multimodal
                # Format from tutorial: inputs = {"prompt": prompt, "multi_modal_data": mm_data}
                # For batch: inputs = [inputs] * args.num_prompts
                # Then: outputs = llm.generate(inputs, sampling_params=sampling_params)
                try:
                    outputs = self.vllm_llm.generate(
                        cleaned_inputs,  # Positional argument as per vLLM example
                        sampling_params=sampling_params
                    )
                except TypeError:
                    # Fallback: try with prompts= keyword if positional doesn't work
                    outputs = self.vllm_llm.generate(
                        prompts=cleaned_inputs,
                        sampling_params=sampling_params
                    )
                
                # Extract generated text for all prompts
                generated_texts = [output.outputs[0].text for output in outputs]
                return generated_texts
            else:
                # Old format: just text prompts (for backward compatibility)
                prompts = inputs if isinstance(inputs[0], str) else [inp["prompt"] for inp in inputs]
            outputs = self.vllm_llm.generate(
                prompts=prompts,
                sampling_params=sampling_params
            )
            
            # Extract generated text for all prompts
            generated_texts = [output.outputs[0].text for output in outputs]
            return generated_texts
        except Exception as e:
            error_str = str(e)
            # Check for multimodal/audio-related errors in vLLM
            # vLLM may not properly support Qwen2.5-Omni multimodal inputs
            if ("audio" in error_str.lower() or "IndexError" in error_str or "list index out of range" in error_str or 
                "mrope" in error_str.lower() or "assertion failed" in error_str.lower() or "Aborted" in error_str or
                "router.cpp" in error_str.lower()):
                print(f"⚠ vLLM batch generation failed with error: {e}")
                print(f"  vLLM may not properly support Qwen2.5-Omni multimodal inputs")
                print(f"  Falling back to transformers for this batch")
                raise RuntimeError(f"vLLM multimodal/assertion error: {e}")
            else:
                print(f"⚠ vLLM batch generation failed: {e}, falling back to transformers")
                raise RuntimeError(f"vLLM batch generation failed: {e}")
    
    def _build_qwen_evaluation_prompt(
        self,
        base_prompt: str,
        num_context_audio: int,
        sentence_num: int = 4,
        context: str = "",
        situation: str = "",
        use_s6_shortened: bool = False,
        use_s6_multiturn_factor: bool = False,
    ) -> str:
        """Build Qwen-specific evaluation prompt with proper formatting.

        Returns the user message content (text part) for the conversation.
        The system message and audio tokens are added separately.

        Uses the prompt library to get the prompt based on self.prompt_name.
        """
        from src.prompts.qwen_prompts import get_prompt
        return get_prompt(
            prompt_name=self.prompt_name,
            sentence_num=sentence_num,
            context=context,
            situation=situation,
            use_s6_shortened=use_s6_shortened,
            use_s6_multiturn_factor=use_s6_multiturn_factor,
        )
#         prompt = f"""{base_prompt}

# You will be provided with:
# 1. {num_context_audio} audio file(s) containing the conversation context
# 2. Option 1 audio file
# 3. Option 2 audio file

# Your task:
# - Listen carefully to all the audio files
# - Analyze the emotional tone, appropriateness, and context
# - Determine which option (Option 1 or Option 2) is more appropriate for this situation
# - Consider factors such as emotional intelligence, tone, and situational appropriateness

# You must respond in valid JSON format:
# {{
#   "selected": "option1" or "option2",
#   "reasoning": "Your detailed explanation of why you chose this option"
# }}

# Important: Your response must be valid JSON. Do not include any text outside the JSON object."""
        return prompt
    
    def _parse_qwen_response(self, response: str) -> Dict[str, Any]:
        """Parse Qwen's response to extract decision (delegates to shared parser)."""
        return parse_mcq_response(response)

    def _parse_qwen_response_legacy(self, response: str) -> Dict[str, Any]:
        """Legacy in-class parser kept for reference; superseded by ``parse_mcq_response``."""
        import json
        import re
        from typing import Optional
        
        def normalize_selected(selected_str: str) -> Optional[str]:
            """Normalize selected string to 'option1' or 'option2'.
            
            Returns None if not a valid option.
            Only accepts clear, unambiguous selections.
            """
            if not selected_str:
                return None
            
            selected = selected_str.strip().lower()
            
            # Check for ambiguous cases FIRST - if both "option 1" and "option 2" appear, reject
            # This prevents matching the wrong option when both are mentioned
            option1_mentions = list(re.finditer(r'\boption\s*[:\-_\s]*1\b', selected, re.IGNORECASE))
            option2_mentions = list(re.finditer(r'\boption\s*[:\-_\s]*2\b', selected, re.IGNORECASE))
            if len(option1_mentions) > 0 and len(option2_mentions) > 0:
                # Ambiguous - both options mentioned, reject
                return None
            
            # Direct exact matches (most reliable)
            if selected in ["option1", "option 1", "option-1", "option_1", "option1.", "option 1."]:
                return "option1"
            if selected in ["option2", "option 2", "option-2", "option_2", "option2.", "option 2."]:
                return "option2"
            
            # Match "option" followed by whitespace/punctuation and then 1 or 2
            # Must be at word boundary and not part of a larger number
            # Find ALL matches and use the last one (most recent)
            option_matches = list(re.finditer(r'\boption\s*[:\-_\s]*([12])(?:\s|$|[^\d])', selected, re.IGNORECASE))
            if option_matches:
                # Use the last match (most recent mention)
                last_match = option_matches[-1]
                num = last_match.group(1)
                # Verify it's not part of a larger number (e.g., "option 12")
                after_match = selected[last_match.end():]
                if not after_match or not after_match[0].isdigit():
                    return f"option{num}"
            
            # Match just "1" or "2" as standalone - only if it's the entire string
            # This is less reliable, so be strict
            standalone_num = re.match(r'^\s*([12])\s*\.?\s*$', selected)
            if standalone_num:
                num = standalone_num.group(1)
                return f"option{num}"
            
            return None
        
        # Step 1: Try to find and parse JSON with "selected" field
        # Look for JSON objects with "selected" field - try to find the LAST valid one
        # Qwen outputs full conversation history, so we need the most recent response
        
        # First, try to find JSON objects by looking for balanced braces
        # This is more robust than regex patterns
        all_json_candidates = []
        brace_count = 0
        json_start = -1
        
        for i, char in enumerate(response):
            if char == '{':
                if brace_count == 0:
                    json_start = i
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0 and json_start >= 0:
                    # Found a complete JSON object
                    try:
                        json_str = response[json_start:i+1]
                        decision = json.loads(json_str)
                        if "selected" in decision:
                            # Store position and decision
                            all_json_candidates.append((json_start, decision))
                    except json.JSONDecodeError:
                        pass
                    json_start = -1
        
        # If we didn't find any complete JSON objects, try regex patterns as fallback
        if not all_json_candidates:
            json_patterns = [
                r'\{[^{}]*(?:"selected"[^{}]*"reasoning"|"reasoning"[^{}]*"selected")[^{}]*\}',
                r'\{[^{}]*"selected"[^{}]*\}',
            ]
            
            for pattern in json_patterns:
                matches = list(re.finditer(pattern, response, re.DOTALL))
                for match in matches:
                    try:
                        json_str = match.group()
                        decision = json.loads(json_str)
                        if "selected" in decision:
                            all_json_candidates.append((match.start(), decision))
                    except (json.JSONDecodeError, Exception):
                        continue
        
        # Process candidates from last to first (most recent first)
        all_json_candidates.sort(key=lambda x: x[0], reverse=True)
        
        found_json_with_selected = False
        for pos, decision in all_json_candidates:
            selected_raw = decision.get("selected", "")
            reasoning = decision.get("reasoning", "").strip()
            
            if selected_raw:  # If "selected" field exists
                found_json_with_selected = True
                selected_normalized = normalize_selected(selected_raw)
                if selected_normalized:
                    # Valid selection found
                    return {
                        "selected": selected_normalized,
                        "reasoning": reasoning,
                        "raw_response": response
                    }
                # If normalize_selected returned None, it means ambiguous/invalid
                # Don't fall through to reasoning - mark as error
                return {
                    "selected": "ERROR",
                    "reasoning": reasoning if reasoning else selected_raw,
                    "raw_response": response,
                    "error": f"Ambiguous or invalid selection in 'selected' field: '{selected_raw}'"
                }
        
        # Only use reasoning fallback if NO JSON with "selected" field was found
        if found_json_with_selected:
            # We already handled it above (should have returned)
            # This shouldn't happen, but just in case
                return {
                "selected": "ERROR",
                "reasoning": response[-1000:],
                "raw_response": response,
                "error": "Found JSON with 'selected' field but could not parse it"
            }
        
        # Step 2: If no valid "selected" field found, look in reasoning text
        # But be VERY careful - only use this if we're confident
        reasoning_text = ""
        reasoning_patterns = [
            r'"reasoning"\s*:\s*"([^"]*)"',  # JSON string value
            r'"reasoning"\s*:\s*\'([^\']*)\'',  # JSON single-quoted string
            r'reasoning[:\s]+([^\n}]+)',  # Text after "reasoning:"
        ]
        for pattern in reasoning_patterns:
            reasoning_matches = list(re.finditer(pattern, response, re.IGNORECASE | re.DOTALL))
            if reasoning_matches:
                reasoning_text = reasoning_matches[-1].group(1).strip()
                break
        
        if not reasoning_text:
            reasoning_text = response[-1000:].strip()
        
        # Search reasoning text for option mentions - use strict patterns
        reasoning_lower = reasoning_text.lower()
        
        # Look for explicit selection statements - be very strict
        # Pattern: "I select option 2" or "choose option 1" etc.
        explicit_selection_patterns = [
            (r'\b(?:select|choose|pick|prefer|decide\s+on)\s+option\s*[:\-_\s]*([12])\b', 'explicit'),
            (r'\boption\s*[:\-_\s]*([12])\s+(?:is|seems|appears|would\s+be|should\s+be)\s+(?:better|more|appropriate|suitable)', 'comparison'),
            (r'\b(?:better|more|appropriate|suitable)\s+option\s*[:\-_\s]*([12])\b', 'comparison_reverse'),
        ]
        
        # Check for explicit selections first (most reliable)
        for pattern, pattern_type in explicit_selection_patterns:
            matches = list(re.finditer(pattern, reasoning_lower, re.IGNORECASE))
            if matches:
                # Use the LAST match (most recent decision)
                last_match = matches[-1]
                num = last_match.group(1)
                if num in ["1", "2"]:
                    return {
                        "selected": f"option{num}",
                        "reasoning": reasoning_text,
                        "raw_response": response
                    }
        
        # Step 3: Final fallback - look for simple mentions in last part of response
        # Only use this if we find a clear mention
        response_tail = response[-500:].lower()
        
        # Look for "option 1" or "option 2" as standalone mentions
        # Check option 2 first to avoid false matches
        option2_mentions = list(re.finditer(r'\boption\s*[:\-_\s]*2\b', response_tail, re.IGNORECASE))
        option1_mentions = list(re.finditer(r'\boption\s*[:\-_\s]*1\b', response_tail, re.IGNORECASE))
        
        # Only use if we find option mentions and they're clearly the selection
        # Prefer the last mention
        if option2_mentions and (not option1_mentions or option2_mentions[-1].start() > option1_mentions[-1].start()):
            return {
                "selected": "option2",
                "reasoning": reasoning_text if reasoning_text else response[-500:],
                "raw_response": response
            }
        elif option1_mentions:
            return {
                "selected": "option1",
                "reasoning": reasoning_text if reasoning_text else response[-500:],
                "raw_response": response
            }
        
        # If we can't parse, return error
        return {
            "selected": "ERROR",
            "reasoning": reasoning_text if reasoning_text else response,
            "raw_response": response,
            "error": "Could not parse response - no valid option selection found"
        }


class OpenAIAudioProvider(AudioModelProvider):
    """OpenAI GPT-4o audio API provider for MCQ evaluation (audio-only; no LLM text path)."""

    def __init__(self, model: str = "gpt-4o-audio-preview", model_name: Optional[str] = None,
                 temperature: float = 0.8, max_tokens: int = 1000, **kwargs: Any):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        from openai import OpenAI
        self._client = OpenAI(api_key=api_key)
        resolved_model = model or model_name or "gpt-4o-audio-preview"
        self._model = resolved_model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self.model_name = model_name or resolved_model

    def _call_gpt4o_audio(self, prompt: str, audio_file_paths: List[str], model: Optional[str] = None) -> str:
        """Call GPT-4o audio API with text-only output (audio in, text out)."""
        model = model or self._model
        content = [{"type": "text", "text": prompt}]
        for audio_file in audio_file_paths:
            audio_path = Path(audio_file)
            if not audio_path.exists():
                raise FileNotFoundError(f"Audio file not found: {audio_path}")
            with open(audio_path, "rb") as f:
                audio_data = f.read()
            ext = audio_path.suffix.lower()
            file_format = "mp3" if ext == ".mp3" else "wav" if ext == ".wav" else "m4a" if ext == ".m4a" else "wav"
            audio_b64 = base64.b64encode(audio_data).decode("utf-8")
            content.append({
                "type": "input_audio",
                "input_audio": {"data": audio_b64, "format": file_format}
            })
        messages = [{"role": "user", "content": content}]
        from src.utils.api_retry import call_with_api_retries

        response = call_with_api_retries(
            lambda: self._client.chat.completions.create(
                model=model,
                modalities=["text"],
                messages=messages,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            ),
            operation="OpenAI audio API",
        )
        if not response or not response.choices:
            raise ValueError("API returned empty response")
        message = response.choices[0].message
        if hasattr(message, "content") and message.content:
            return message.content
        raise ValueError("API returned response but no text content found.")

    def analyze_audio(self, audio_path: str, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("OpenAI audio provider is for MCQ evaluation only; use evaluate_audio_choice.")

    def compare_tones(self, audio_paths: List[str], **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("OpenAI audio provider is for MCQ evaluation only; use evaluate_audio_choice.")

    def evaluate_audio_choice(self, prompt: str, audio_paths: List[Any], **kwargs: Any) -> Optional[Dict[str, Any]]:
        """Call GPT-4o audio API and return parsed decision (selected, reasoning)."""
        import tempfile
        import numpy as np
        try:
            import soundfile as sf
        except ImportError:
            sf = None
        paths_for_api: List[str] = []
        temp_files: List[str] = []
        for audio_input in audio_paths:
            if isinstance(audio_input, (str, Path)):
                paths_for_api.append(str(audio_input))
            elif isinstance(audio_input, (np.ndarray, list, tuple)):
                if sf is None:
                    raise RuntimeError("soundfile is required to convert array audio for OpenAI API")
                audio_array = np.array(audio_input)
                if len(audio_array.shape) > 1:
                    audio_array = audio_array[:, 0] if audio_array.shape[1] > 0 else audio_array.flatten()
                f = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                temp_path = f.name
                f.close()
                sf.write(temp_path, audio_array, 16000)
                paths_for_api.append(temp_path)
                temp_files.append(temp_path)
            else:
                paths_for_api.append(str(audio_input))
        try:
            response = self._call_gpt4o_audio(
                prompt, paths_for_api, model=kwargs.get("model", self._model)
            )
            if not response:
                return None
            decision = extract_json_from_response(response)
            if decision and "selected" in decision:
                return {"selected": decision["selected"], "reasoning": decision.get("reasoning", ""), "raw_response": response}
            r = response.lower()
            if "option1" in r or "option 1" in r or "first" in r:
                return {"selected": "option1", "reasoning": response, "raw_response": response}
            if "option2" in r or "option 2" in r or "second" in r:
                return {"selected": "option2", "reasoning": response, "raw_response": response}
            return None
        finally:
            for p in temp_files:
                try:
                    os.unlink(p)
                except OSError:
                    pass


def _audio_path_to_mime(audio_path: Path) -> str:
    """Map audio file extension to MIME type for Portkey/Gemini data URIs."""
    ext = audio_path.suffix.lower()
    if ext == ".mp3":
        return "audio/mp3"
    if ext == ".wav":
        return "audio/wav"
    if ext == ".m4a":
        return "audio/m4a"
    return "audio/wav"


def _prepare_audio_paths_for_api(
    audio_paths: List[Any],
) -> tuple[List[str], List[str]]:
    """Normalize audio inputs to file paths; write temp wav files for arrays."""
    import tempfile
    import numpy as np
    try:
        import soundfile as sf
    except ImportError:
        sf = None

    paths_for_api: List[str] = []
    temp_files: List[str] = []
    for audio_input in audio_paths:
        if isinstance(audio_input, (str, Path)):
            paths_for_api.append(str(audio_input))
        elif isinstance(audio_input, (np.ndarray, list, tuple)):
            if sf is None:
                raise RuntimeError("soundfile is required to convert array audio for API providers")
            audio_array = np.array(audio_input)
            if len(audio_array.shape) > 1:
                audio_array = audio_array[:, 0] if audio_array.shape[1] > 0 else audio_array.flatten()
            f = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            temp_path = f.name
            f.close()
            sf.write(temp_path, audio_array, 16000)
            paths_for_api.append(temp_path)
            temp_files.append(temp_path)
        else:
            paths_for_api.append(str(audio_input))
    return paths_for_api, temp_files


def _parse_mcq_audio_response(response: str) -> Optional[Dict[str, Any]]:
    """Parse MCQ JSON decision from model response text."""
    if not response:
        return None
    decision = extract_json_from_response(response)
    if decision and "selected" in decision:
        return {
            "selected": decision["selected"],
            "reasoning": decision.get("reasoning", ""),
            "raw_response": response,
        }
    r = response.lower()
    if "option1" in r or "option 1" in r or "first" in r:
        return {"selected": "option1", "reasoning": response, "raw_response": response}
    if "option2" in r or "option 2" in r or "second" in r:
        return {"selected": "option2", "reasoning": response, "raw_response": response}
    return None


class GeminiPortkeyAudioProvider(AudioModelProvider):
    """Gemini via Portkey gateway for MCQ evaluation (audio in, text out)."""

    def __init__(
        self,
        model: str = "@YOUR_PORTKEY_VIRTUAL_KEY/gemini-2.5-pro",
        model_name: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        **kwargs: Any,
    ):
        from src.models.portkey_client import create_portkey_client

        self._client = create_portkey_client(kwargs)
        resolved_model = model or model_name or "@YOUR_PORTKEY_VIRTUAL_KEY/gemini-2.5-pro"
        self._model = resolved_model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self.model_name = model_name or resolved_model

    def _call_gemini_audio(self, prompt: str, audio_file_paths: List[str], model: Optional[str] = None) -> str:
        """Call Gemini via Portkey with audio data URIs (image_url format)."""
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
        from src.utils.api_retry import call_with_api_retries

        response = call_with_api_retries(
            lambda: self._client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            ),
            operation="Gemini Portkey API",
        )
        if not response or not response.choices:
            raise ValueError("API returned empty response")
        message = response.choices[0].message
        if hasattr(message, "content") and message.content:
            return message.content
        raise ValueError("API returned response but no text content found.")

    def analyze_audio(self, audio_path: str, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("Gemini Portkey provider is for MCQ evaluation only; use evaluate_audio_choice.")

    def compare_tones(self, audio_paths: List[str], **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("Gemini Portkey provider is for MCQ evaluation only; use evaluate_audio_choice.")

    def evaluate_audio_choice(self, prompt: str, audio_paths: List[Any], **kwargs: Any) -> Optional[Dict[str, Any]]:
        """Call Gemini via Portkey and return parsed decision (selected, reasoning)."""
        paths_for_api, temp_files = _prepare_audio_paths_for_api(audio_paths)
        try:
            response = self._call_gemini_audio(
                prompt, paths_for_api, model=kwargs.get("model", self._model)
            )
            return _parse_mcq_audio_response(response)
        finally:
            for p in temp_files:
                try:
                    os.unlink(p)
                except OSError:
                    pass


def _extract_context_situation(prompt: str) -> Tuple[str, str]:
    """Parse 'Context:' and 'Situation:' lines from the MCQEvaluator-built prompt.

    Returns ("", "") if not found.
    """
    context, situation = "", ""
    if not prompt:
        return context, situation
    context_match = re.search(r'Context:\s*(.+?)(?:\n|$)', prompt, re.MULTILINE)
    situation_match = re.search(r'Situation:\s*(.+?)(?:\n|$)', prompt, re.MULTILINE)
    if context_match:
        context = context_match.group(1).strip()
    if situation_match:
        situation = situation_match.group(1).strip()
    return context, situation


def _build_audio_guide_text(audio_count: int, sentence_num: int, use_s6_multiturn_factor: bool = False) -> str:
    """Human-readable guide describing each numbered audio slot in a concatenated audio."""
    lines = ["Audio segments (concatenated in order, separated by short silence):"]
    if sentence_num == 4:
        # S4: 3 context audios + 2 option audios
        if audio_count >= 5:
            lines.append("  - Audio 1: Speaker 1, Sentence 1 (context)")
            lines.append("  - Audio 2: Speaker 2, Sentence 2 (context)")
            lines.append("  - Audio 3: Speaker 1, Sentence 3 (context)")
            lines.append("  - Audio 4: Option 1 candidate for Speaker 2's Sentence 4 response")
            lines.append("  - Audio 5: Option 2 candidate for Speaker 2's Sentence 4 response")
        else:
            for i in range(1, audio_count + 1):
                lines.append(f"  - Audio {i}")
    else:  # sentence_num == 6
        if use_s6_multiturn_factor and audio_count >= 7:
            lines.append("  - Audio 1: Speaker 1, Sentence 1 (context)")
            lines.append("  - Audio 2: Speaker 2, Sentence 2 (context)")
            lines.append("  - Audio 3: Speaker 1, Sentence 3 (context)")
            lines.append("  - Audio 4: Speaker 2, Sentence 4 (correct high-EQ response)")
            lines.append("  - Audio 5: Speaker 1, Sentence 5 (context)")
            lines.append("  - Audio 6: Option 1 candidate for Speaker 2's Sentence 6 response")
            lines.append("  - Audio 7: Option 2 candidate for Speaker 2's Sentence 6 response")
        elif audio_count >= 3:
            lines.append("  - Audio 1: Speaker 1, Sentence 5 (context)")
            lines.append("  - Audio 2: Option 1 candidate for Speaker 2's Sentence 6 response")
            lines.append("  - Audio 3: Option 2 candidate for Speaker 2's Sentence 6 response")
        else:
            for i in range(1, audio_count + 1):
                lines.append(f"  - Audio {i}")
    return "\n".join(lines)


def _strip_qwen_audio_tokens(text: str) -> str:
    """Remove all Qwen audio placeholders from a prompt string."""
    out = text.replace(QWEN_AUDIO_PATTERN_25, "").replace(QWEN_AUDIO_PATTERN_3, "")
    # Collapse runs of >2 blank lines.
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out


class MiMoAudioProvider(AudioModelProvider):
    """MiMo-Audio (XiaomiMiMo) provider for on-device MCQ evaluation.

    Two backends:

    1. **Transformers (default).** Uses the ``MimoAudio`` class from the upstream
       MiMo-Audio repo. MiMo's SFT API only supports single-audio per user turn,
       so we concatenate all SpeechEQ audios (context + options) into one wav with
       300 ms silence separators and ask the model a single question that labels
       each numbered segment. Multi-turn S6: when ``previous_conversations[idx]``
       is populated, we feed a two-turn dialogue (user S1-S3 audio + assistant S4
       JSON + user S5/options audio) via ``speech2text_dialogue_sft_multiturn``.

    2. **vllm-omni offline inference (opt-in via ``use_vllm=True``).** Uses
       in-process ``vllm_omni.entrypoints.omni.Omni.generate()`` with batched
       prompts built via the official ``message_convert`` helpers. Requires the
       `vllm-omni` package (https://github.com/vllm-project/vllm-omni).

       On init failure the run transparently falls back to the transformers
       backend unless ``require_vllm=True``.

    Install: see ``evaluation.md`` (MiMo-Audio install notes) — covers both
    backends.
    """

    is_on_device = True

    def __init__(
        self,
        model_path: str = "XiaomiMiMo/MiMo-Audio-7B-Instruct",
        tokenizer_path: str = "XiaomiMiMo/MiMo-Audio-Tokenizer",
        device: str = "cuda",
        thinking: bool = False,
        prompt_name: str = "base",
        sample_rate: int = 16000,
        silence_seconds: float = 0.3,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        # vllm-omni offline settings ---------------------------------------
        use_vllm: bool = False,
        require_vllm: bool = False,
        vllm_omni_repo_path: Optional[str] = None,
        vllm_omni_deploy_config: Optional[str] = None,
        vllm_omni_max_num_seqs: int = 40,
        vllm_omni_max_num_batched_tokens: Optional[int] = 8192,
        vllm_omni_max_model_len: int = 8192,
        vllm_omni_init_timeout: int = 5000,
        vllm_omni_init_sleep_seconds: int = 20,
        vllm_omni_batch_timeout: int = 5,
        vllm_omni_shm_threshold_bytes: int = 65536,
        model_name: Optional[str] = None,
        **_: Any,
    ) -> None:
        # `--model-name` from the CLI is routed to `model_name` in the config; map to model_path.
        if model_name:
            model_path = model_name
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.device = device
        self.thinking = thinking
        self.prompt_name = prompt_name
        self.sample_rate = sample_rate
        self.silence_seconds = silence_seconds
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.use_vllm = use_vllm
        self.require_vllm = require_vllm
        self.vllm_omni_repo_path = vllm_omni_repo_path
        self.vllm_omni_deploy_config = vllm_omni_deploy_config
        self.vllm_omni_max_num_seqs = vllm_omni_max_num_seqs
        self.vllm_omni_max_num_batched_tokens = vllm_omni_max_num_batched_tokens
        self.vllm_omni_max_model_len = vllm_omni_max_model_len
        self.vllm_omni_init_timeout = vllm_omni_init_timeout
        self.vllm_omni_init_sleep_seconds = vllm_omni_init_sleep_seconds
        self.vllm_omni_batch_timeout = vllm_omni_batch_timeout
        self.vllm_omni_shm_threshold_bytes = vllm_omni_shm_threshold_bytes
        # Runtime state.
        self.model = None
        self._omni: Any = None
        self._resolved_tokenizer_path: Optional[str] = None
        self._omni_sampling_params: Optional[List[Any]] = None
        self._concat_wav_cache: Dict[str, str] = {}
        self._temp_files: List[str] = []
        self._initialize()

    # ------------------------------------------------------------------
    # Backend initialization
    # ------------------------------------------------------------------
    def _initialize(self) -> None:
        if self.use_vllm:
            try:
                self._initialize_vllm_omni_offline()
            except Exception as e:
                if self.require_vllm:
                    raise
                print(f"⚠ MiMo vllm-omni offline init failed: {e}\n  Falling back to transformers MimoAudio.")
                self._cleanup_vllm_omni()
        if self._omni is None:
            self._initialize_transformers()

    def _initialize_transformers(self) -> None:
        try:
            from src.mimo_audio.mimo_audio import MimoAudio  # type: ignore
        except ImportError as e:
            if self._omni is not None:
                return
            raise ImportError(
                "Could not import MimoAudio. MiMo-Audio has no setup.py / pyproject.toml, "
                "so `pip install -e` does not work. Recommended setup:\n"
                "  git clone https://github.com/XiaomiMiMo/MiMo-Audio.git\n"
                "  cd MiMo-Audio && pip install -r requirements.txt && pip install flash-attn==2.7.4.post1\n"
                "Then expose its `mimo_audio` package as a sub-package of SpeechEQ's `src/`:\n"
                "  ln -s /abs/path/to/MiMo-Audio/src/mimo_audio /abs/path/to/SpeechEQ/src/mimo_audio\n"
                "See evaluation.md (MiMo-Audio install notes) for the full recipe.\n"
                f"Underlying error: {e}"
            ) from e
        print(f"Loading MiMo-Audio: {self.model_path}")
        print(f"  Tokenizer: {self.tokenizer_path}, device: {self.device}, thinking: {self.thinking}")
        self.model = MimoAudio(model_path=self.model_path, tokenizer_path=self.tokenizer_path)
        print("✓ MiMo-Audio loaded (transformers backend)")

    def _initialize_vllm_omni_offline(self) -> None:
        """Load in-process vLLM-Omni ``Omni`` for offline batched generation."""
        from src.models.mimo_omni_offline import (
            ensure_audio_tokenizer_path,
            make_sampling_params_list,
            resolve_deploy_config,
        )

        try:
            from vllm_omni.entrypoints.omni import Omni  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "vllm-omni is not installed.\n"
                "Install it: git clone https://github.com/vllm-project/vllm-omni && "
                "cd vllm-omni && pip install -e ."
            ) from e

        self._resolved_tokenizer_path = ensure_audio_tokenizer_path(self.tokenizer_path)
        deploy_config = resolve_deploy_config(
            deploy_override=self.vllm_omni_deploy_config,
            vllm_omni_repo_path=self.vllm_omni_repo_path,
            max_num_seqs=self.vllm_omni_max_num_seqs,
            max_num_batched_tokens=self.vllm_omni_max_num_batched_tokens,
            max_model_len=self.vllm_omni_max_model_len,
        )
        print(f"Initializing MiMo vllm-omni offline: {self.model_path}")
        print(f"  deploy_config={deploy_config}")
        print(
            f"  max_num_seqs={self.vllm_omni_max_num_seqs}, "
            f"max_num_batched_tokens={self.vllm_omni_max_num_batched_tokens}, "
            f"max_model_len={self.vllm_omni_max_model_len}"
        )
        print(f"  MIMO_AUDIO_TOKENIZER_PATH={self._resolved_tokenizer_path}")

        self._omni = Omni(
            model=self.model_path,
            deploy_config=deploy_config,
            init_timeout=self.vllm_omni_init_timeout,
            init_sleep_seconds=self.vllm_omni_init_sleep_seconds,
            batch_timeout=self.vllm_omni_batch_timeout,
            shm_threshold_bytes=self.vllm_omni_shm_threshold_bytes,
            # MCQ only needs stage-0 text; skip code2wav to reduce load and orchestrator races.
            output_modalities=["text"],
        )
        self._omni_sampling_params = make_sampling_params_list(self.max_new_tokens)
        print("✓ MiMo vllm-omni offline Omni loaded")

        import atexit
        atexit.register(self._cleanup_vllm_omni)

    def _cleanup_vllm_omni(self) -> None:
        omni = self._omni
        if omni is None:
            return
        try:
            omni.close()
        except Exception as e:  # noqa: BLE001
            print(f"⚠ Failed to close vllm-omni Omni: {e}")
        finally:
            self._omni = None
            self._omni_sampling_params = None

    def __del__(self) -> None:
        try:
            self._cleanup_vllm_omni()
        except Exception:
            pass

    def analyze_audio(self, audio_path: str, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("MiMoAudioProvider supports MCQ evaluation only; use evaluate_audio_choice.")

    def compare_tones(self, audio_paths: List[str], **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("MiMoAudioProvider supports MCQ evaluation only; use evaluate_audio_choice.")

    def cleanup_temp_files(self) -> None:
        for p in list(self._temp_files):
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass
        self._temp_files.clear()

    def _save_concat_wav(self, audio_inputs: List[Any]) -> str:
        """Concatenate audios with silence and save to a temp wav file. Returns the path."""
        import tempfile
        import soundfile as sf
        arr, sr = concatenate_audio_with_silence(
            audio_inputs, silence_seconds=self.silence_seconds, target_sr=self.sample_rate
        )
        f = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        path = f.name
        f.close()
        sf.write(path, arr, sr)
        self._temp_files.append(path)
        return path

    def _build_question_text(
        self,
        prompt: str,
        sentence_num: int,
        audio_count: int,
        use_s6_multiturn_factor: bool = False,
        use_s6_shortened: bool = False,
    ) -> str:
        """Build the textual question (Qwen prompt with audio tokens stripped + audio guide)."""
        try:
            from src.prompts.qwen_prompts import get_prompt
            context, situation = _extract_context_situation(prompt)
            qwen_prompt = get_prompt(
                prompt_name=self.prompt_name,
                sentence_num=sentence_num,
                context=context,
                situation=situation,
                use_s6_shortened=use_s6_shortened,
                use_s6_multiturn_factor=use_s6_multiturn_factor,
            )
            base_text = _strip_qwen_audio_tokens(qwen_prompt)
        except Exception:
            # Fall back to the request prompt as-is if get_prompt fails.
            base_text = _strip_qwen_audio_tokens(prompt or "")
        guide = _build_audio_guide_text(
            audio_count=audio_count,
            sentence_num=sentence_num,
            use_s6_multiturn_factor=use_s6_multiturn_factor,
        )
        return f"{guide}\n\n{base_text}"

    def _audio_paths_cache_key(self, audio_inputs: List[Any]) -> str:
        """Stable cache key for concatenated-audio temp WAV paths."""
        parts: List[str] = []
        for item in audio_inputs:
            if isinstance(item, (str, os.PathLike)):
                parts.append(os.path.abspath(str(item)))
            else:
                parts.append(repr(type(item)))
        return "\x1e".join(parts)

    def _get_concat_wav(self, audio_inputs: List[Any]) -> str:
        cache_key = self._audio_paths_cache_key(audio_inputs)
        cached = self._concat_wav_cache.get(cache_key)
        if cached is not None and os.path.isfile(cached):
            return cached
        path = self._save_concat_wav(audio_inputs)
        self._concat_wav_cache[cache_key] = path
        return path

    def _build_omni_prompt_for_request(
        self,
        request: Any,
        audio_paths: List[Any],
        prev_resp: Any = None,
        prev_audio: Optional[List[Any]] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[str, List[Any]]]]:
        """Build one vLLM-Omni offline prompt dict for an MCQ batch request."""
        from src.models.mimo_omni_offline import (
            assistant_text_from_prev_response,
            build_audio_understanding_prompt,
            build_s2t_multiturn_prompt,
        )

        sentence_num = getattr(request, "sentence_num", 4)
        use_s6_mtf = bool(getattr(request, "use_s6_multiturn_factor", False))
        use_s6_short = bool(getattr(request, "use_s6_shortened", False))

        if sentence_num == 6 and prev_audio:
            turn1_wav = self._get_concat_wav(prev_audio)
            turn2_wav = self._get_concat_wav(audio_paths)
            turn2_text = self._build_question_text(
                request.prompt,
                sentence_num=6,
                audio_count=len(audio_paths),
                use_s6_multiturn_factor=use_s6_mtf,
                use_s6_shortened=use_s6_short,
            )
            assistant_text = assistant_text_from_prev_response(prev_resp)
            message_list = [
                {"role": "user", "content": turn1_wav},
                {"role": "assistant", "content": assistant_text},
                {"role": "user", "content": turn2_wav},
                {"role": "user", "content": turn2_text},
            ]
            prompt_dict = build_s2t_multiturn_prompt(
                message_list,
                [turn1_wav, turn2_wav],
                thinking=self.thinking,
                tokenizer_path=self._resolved_tokenizer_path or self.tokenizer_path,
                vllm_omni_repo_path=self.vllm_omni_repo_path,
            )
            return prompt_dict, (turn2_text, audio_paths)

        concat_wav = self._get_concat_wav(audio_paths)
        question_text = self._build_question_text(
            request.prompt,
            sentence_num=sentence_num,
            audio_count=len(audio_paths),
            use_s6_multiturn_factor=use_s6_mtf,
            use_s6_shortened=use_s6_short,
        )
        prompt_dict = build_audio_understanding_prompt(
            concat_wav,
            question_text,
            thinking=self.thinking,
            tokenizer_path=self._resolved_tokenizer_path or self.tokenizer_path,
            vllm_omni_repo_path=self.vllm_omni_repo_path,
        )
        return prompt_dict, (question_text, audio_paths)

    def _omni_generate_text_batch(self, prompts: List[Dict[str, Any]]) -> List[str]:
        """Run ``Omni.generate`` on up to ``vllm_omni_max_num_seqs`` prompts; retry empties once."""
        from src.models.mimo_omni_offline import parse_omni_text_outputs

        if not prompts:
            return []

        omni_outputs = self._omni.generate(
            prompts,
            self._omni_sampling_params,
            use_tqdm=False,
        )
        raws = parse_omni_text_outputs(omni_outputs, len(prompts))

        empty_indices = [i for i, text in enumerate(raws) if not (text or "").strip()]
        if not empty_indices:
            return raws

        print(f"  MiMo vllm-omni: retrying {len(empty_indices)} empty output(s) individually ...")
        for i in empty_indices:
            try:
                retry_outputs = self._omni.generate(
                    [prompts[i]],
                    self._omni_sampling_params,
                    use_tqdm=False,
                )
                retry_raws = parse_omni_text_outputs(retry_outputs, 1)
                if retry_raws and (retry_raws[0] or "").strip():
                    raws[i] = retry_raws[0]
            except Exception as e:
                print(f"⚠ MiMo vllm-omni retry failed for prompt index {i}: {e}")
        return raws

    def _omni_offline_batch_generate(
        self,
        batch_requests: List,
        previous_responses: Optional[List] = None,
        previous_audio_paths: Optional[List] = None,
    ) -> Tuple[List[str], Optional[Tuple[str, List[Any]]]]:
        """Run ``Omni.generate()`` in chunks of ``vllm_omni_max_num_seqs`` prompts."""
        n = len(batch_requests)
        chunk_size = max(1, int(self.vllm_omni_max_num_seqs))
        print(f"  MiMo vllm-omni offline: building up to {n} prompt(s) ...")

        prompts: List[Optional[Dict[str, Any]]] = [None] * n
        request_indices: List[int] = []
        first_processed: Optional[Tuple[str, List[Any]]] = None

        for idx, request in enumerate(batch_requests):
            audio_paths = list(request.audio_paths) if request.audio_paths else []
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
                prompt_dict, sample = self._build_omni_prompt_for_request(
                    request, audio_paths, prev_resp=prev_resp, prev_audio=prev_audio
                )
            except Exception as e:
                print(f"⚠ MiMo vllm-omni prompt build failed for request {idx}: {e}")
                continue
            prompts[idx] = prompt_dict
            request_indices.append(idx)
            if first_processed is None and sample is not None:
                first_processed = sample

        valid_prompts = [prompts[i] for i in request_indices]
        if not valid_prompts:
            return [""] * n, first_processed

        num_chunks = (len(valid_prompts) + chunk_size - 1) // chunk_size
        print(
            f"  MiMo vllm-omni offline: {len(valid_prompts)} prompt(s) -> "
            f"{num_chunks} Omni.generate chunk(s) of up to {chunk_size}"
        )

        if self._concat_wav_cache:
            print(f"  MiMo vllm-omni: {len(self._concat_wav_cache)} unique concat WAV(s) cached")

        partial_raws: List[str] = [""] * len(valid_prompts)
        for chunk_start in range(0, len(valid_prompts), chunk_size):
            chunk_end = min(chunk_start + chunk_size, len(valid_prompts))
            chunk_prompts = valid_prompts[chunk_start:chunk_end]
            chunk_idx = chunk_start // chunk_size + 1
            print(
                f"  MiMo vllm-omni offline: chunk {chunk_idx}/{num_chunks} "
                f"omni.generate({len(chunk_prompts)} prompts) ..."
            )
            chunk_raws = self._omni_generate_text_batch(chunk_prompts)
            for i, raw in enumerate(chunk_raws):
                partial_raws[chunk_start + i] = raw

        filled = sum(1 for r in partial_raws if (r or "").strip())
        print(f"  MiMo vllm-omni offline: {filled}/{len(valid_prompts)} non-empty text output(s)")

        raws = [""] * n
        for local_idx, batch_idx in enumerate(request_indices):
            if local_idx < len(partial_raws):
                raws[batch_idx] = partial_raws[local_idx]
        return raws, first_processed

    def evaluate_audio_choice(self, prompt: str, audio_paths: List[Any], **kwargs: Any) -> Dict[str, Any]:
        from dataclasses import dataclass

        @dataclass
        class _Req:
            prompt: str
            audio_paths: List[Any]
            example_id: str = ""
            run_idx: int = 0
            sentence_num: int = 4
            high_eq_option: str = "option1"
            use_s6_shortened: bool = False
            use_s6_multiturn_factor: bool = False

        results = self.evaluate_audio_choice_batch([_Req(prompt=prompt, audio_paths=audio_paths)])
        return results[0] if results else {"error": "No result"}

    def evaluate_audio_choice_batch(
        self,
        batch_requests: List,
        previous_conversations: Optional[List] = None,
        previous_responses: Optional[List] = None,
        previous_audio_paths: Optional[List] = None,
        save_prompt_file: Optional[str] = None,
        batch_info: Optional[Dict] = None,
    ) -> List[Dict[str, Any]]:
        if self.model is None and self._omni is None:
            raise RuntimeError("MiMo-Audio not initialized (no transformers model and no vllm-omni Omni).")

        results: List[Optional[Dict[str, Any]]] = [None] * len(batch_requests)
        first_processed: Optional[Tuple[str, List[Any]]] = None  # (question_text, audio_files)
        backend_used = "transformers" if self._omni is None else "vllm-omni-offline"

        # --- Fast path: vllm-omni offline, one Omni.generate() per evaluate batch ---
        if self._omni is not None:
            try:
                raws, omni_first = self._omni_offline_batch_generate(
                    batch_requests,
                    previous_responses=previous_responses,
                    previous_audio_paths=previous_audio_paths,
                )
                if omni_first is not None:
                    first_processed = omni_first
                for idx, raw in enumerate(raws):
                    audio_paths = list(batch_requests[idx].audio_paths) if batch_requests[idx].audio_paths else []
                    if not audio_paths:
                        results[idx] = {"error": "No audio paths"}
                        continue
                    if not raw:
                        results[idx] = {
                            "error": "MiMo vllm-omni returned empty output",
                            "raw_response": "",
                        }
                        continue
                    cleaned = truncate_to_first_json(raw)
                    parsed = parse_mcq_response(cleaned)
                    parsed["raw_response"] = cleaned
                    results[idx] = parsed
            except Exception as e:
                print(f"⚠ MiMo vllm-omni offline batch failed entirely ({e}); "
                      f"routing remaining requests to transformers (if available).")

        # --- Slow path: transformers per request (also fallback for any holes) ---
        for idx, request in enumerate(batch_requests):
            if results[idx] is not None:
                continue
            try:
                sentence_num = getattr(request, "sentence_num", 4)
                use_s6_mtf = bool(getattr(request, "use_s6_multiturn_factor", False))
                use_s6_short = bool(getattr(request, "use_s6_shortened", False))
                audio_paths = list(request.audio_paths) if request.audio_paths else []
                if not audio_paths:
                    results[idx] = {"error": "No audio paths"}
                    continue
                if self.model is None:
                    # vLLM produced an empty/missing result and we don't have transformers loaded.
                    results[idx] = {
                        "error": "MiMo vllm-omni offline produced no output and transformers fallback is unavailable.",
                        "raw_response": "",
                    }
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

                if sentence_num == 6 and prev_audio:
                    # Multi-turn S6: feed S1-S3 + options-of-S4 as turn 1, S5+S6 options as turn 2.
                    turn1_wav = self._save_concat_wav(prev_audio)
                    turn2_wav = self._save_concat_wav(audio_paths)
                    turn1_text = self._build_question_text(
                        request.prompt, sentence_num=4, audio_count=len(prev_audio)
                    )
                    turn2_text = self._build_question_text(
                        request.prompt, sentence_num=6, audio_count=len(audio_paths),
                        use_s6_multiturn_factor=use_s6_mtf, use_s6_shortened=use_s6_short,
                    )
                    assistant_text = ""
                    if isinstance(prev_resp, dict):
                        selected = prev_resp.get("selected_option") or prev_resp.get("selected") or ""
                        reasoning = prev_resp.get("reasoning", "")
                        assistant_text = json.dumps(
                            {"selected": selected, "reasoning": reasoning}, ensure_ascii=False
                        )
                    elif isinstance(prev_resp, str):
                        assistant_text = prev_resp
                    message_list = [
                        {"role": "user", "content": turn1_wav},
                        {"role": "assistant", "content": assistant_text or "{\"selected\": \"option1\", \"reasoning\": \"\"}"},
                        {"role": "user", "content": turn2_wav},
                    ]
                    # MiMo's speech2text dialogue API treats text-content user turns as text and
                    # path-content turns as audio. We need a final text instruction; emulate it by
                    # appending a text user turn.
                    message_list.append({"role": "user", "content": turn2_text})
                    try:
                        raw = self.model.speech2text_dialogue_sft_multiturn(
                            message_list, thinking=self.thinking
                        )
                    except TypeError:
                        # Older MiMo API doesn't accept `thinking` kwarg.
                        raw = self.model.speech2text_dialogue_sft_multiturn(message_list)
                else:
                    concat_wav = self._save_concat_wav(audio_paths)
                    question_text = self._build_question_text(
                        request.prompt,
                        sentence_num=sentence_num,
                        audio_count=len(audio_paths),
                        use_s6_multiturn_factor=use_s6_mtf,
                        use_s6_shortened=use_s6_short,
                    )
                    if first_processed is None:
                        first_processed = (question_text, audio_paths)
                    try:
                        raw = self.model.audio_understanding_sft(
                            concat_wav, question_text, thinking=self.thinking
                        )
                    except TypeError:
                        raw = self.model.audio_understanding_sft(concat_wav, question_text)

                if isinstance(raw, (list, tuple)) and raw:
                    raw = raw[0]
                if not isinstance(raw, str):
                    raw = str(raw)
                cleaned = truncate_to_first_json(raw)
                parsed = parse_mcq_response(cleaned)
                parsed["raw_response"] = cleaned
                results[idx] = parsed
            except Exception as e:
                import traceback
                results[idx] = {
                    "error": f"MiMoAudio request {idx} failed: {e}",
                    "raw_response": "",
                    "traceback": traceback.format_exc(),
                }
            finally:
                # Best-effort temp cleanup between requests to limit disk usage.
                self.cleanup_temp_files()

        if first_processed is not None and save_prompt_file:
            try:
                from pathlib import Path
                p = Path(save_prompt_file)
                p.parent.mkdir(parents=True, exist_ok=True)
                with open(p, "a", encoding="utf-8") as f:
                    f.write("\n" + "=" * 70 + "\n")
                    f.write(f"MiMoAudio prompt sample ({backend_used}, batch "
                            f"{batch_info.get('batch_idx') if batch_info else '?'}, "
                            f"sentence {batch_info.get('sentence_num') if batch_info else '?'})\n")
                    f.write("=" * 70 + "\n")
                    f.write("Audio files (concatenated with silence in order):\n")
                    for i, ap in enumerate(first_processed[1], 1):
                        f.write(f"  {i}. {ap}\n")
                    f.write("\nQuestion text:\n")
                    f.write(first_processed[0] + "\n")
            except Exception:
                pass

        return [
            r if r is not None else {"error": "MiMo produced no result", "raw_response": ""}
            for r in results
        ]


# ---------------------------------------------------------------------------
# Kimi-Audio vLLM prompt constants (mirrors vLLM upstream)
# ---------------------------------------------------------------------------
# vLLM's ``KimiAudioForConditionalGeneration`` (see
# ``vllm/model_executor/models/kimi_audio.py``) builds prompts with the *kimia*
# special-token names, NOT the generic ``<|im_user_msg_start|>`` /
# ``<|im_assistant_msg_start|>`` strings from ``tokenizer_config.json``.
# The vLLM path uses ``LLM.generate({"prompt": ..., "multi_modal_data": ...})``
# so ``KimiAudioTokenizer.encode`` can allow-list these tokens — do NOT route
# through ``LLM.chat()`` + a hand-rolled Jinja template.
_KIMI_VLLM_AUDIO_PLACEHOLDER = "<|im_media_begin|><|im_kimia_text_blank|><|im_media_end|>"
_KIMI_VLLM_USER_START = "<|im_kimia_user_msg_start|>"
_KIMI_VLLM_ASSISTANT_START = "<|im_kimia_assistant_msg_start|>"
_KIMI_VLLM_MSG_END = "<|im_msg_end|>"


class KimiAudioProvider(AudioModelProvider):
    """Kimi-Audio (MoonshotAI) provider.

    Default backend is the official ``kimia_infer.api.kimia.KimiAudio`` class,
    which natively supports a list of messages with ``message_type: 'text'|'audio'``.

    Set ``use_vllm=True`` to use mainline vLLM (``LLM.generate`` with batched
    ``{prompt, multi_modal_data}`` inputs). **Requires vLLM >= 0.20.1** with
    ``KimiAudioForConditionalGeneration`` and ``KimiAudioTokenizer`` registered.
    When init fails we surface a clear error and (unless ``require_vllm=True``)
    fall back transparently to ``kimia_infer``.

    The vLLM prompt format follows upstream ``kimi_audio.py`` exactly::

        <|im_kimia_user_msg_start|>{instruction}\\n<|im_media_begin|><|im_kimia_text_blank|><|im_media_end|><|im_msg_end|><|im_kimia_assistant_msg_start|>

    vLLM caps each prompt at **1 audio**; when a request has multiple clips we
    concatenate them (``silence_seconds`` gap) and label segments in the text.

    Batched ``LLM.generate`` follows ``KimiAudioMultiModalProcessor``: waveforms
    in each batch are zero-padded to a shared hop-aligned length so
    ``whisper_input_features`` stacks under ``MultiModalFieldConfig.batched``.

    Install (kimia_infer): see ``evaluation.md`` (Kimi-Audio install notes).
    """

    is_on_device = True

    def __init__(
        self,
        model_path: str = "moonshotai/Kimi-Audio-7B-Instruct",
        device: str = "cuda",
        use_vllm: bool = False,
        require_vllm: bool = False,
        load_detokenizer: bool = False,
        prompt_name: str = "base",
        sample_rate: int = 16000,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        text_repetition_penalty: float = 1.1,
        text_top_k: int = 1,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 8192,
        # Mainline vLLM's KimiAudioForConditionalGeneration currently caps each
        # prompt at 1 audio ("At most 1 audio(s) may be provided in one prompt").
        # When the per-request audio count exceeds this cap, the vLLM path
        # concatenates all audios into a single WAV with `silence_seconds` of
        # silence between segments (same trick the MiMo provider uses) and rewrites
        # the textual prompt to describe each numbered segment. Bump this number
        # if a future vLLM release lifts the cap.
        kimi_vllm_max_audios_per_prompt: int = 1,
        silence_seconds: float = 0.3,
        model_name: Optional[str] = None,
        **_: Any,
    ) -> None:
        if model_name:
            model_path = model_name
        self.model_path = model_path
        self.device = device
        self.use_vllm = use_vllm
        self.require_vllm = require_vllm
        self.load_detokenizer = load_detokenizer
        self.prompt_name = prompt_name
        self.sample_rate = sample_rate
        # Generation defaults tuned for MCQ JSON output. With `temperature=0.0` and
        # `text_top_k=1` we get greedy decoding, which (together with a small repetition
        # penalty) prevents the upstream kimia_infer text head from looping `<|im_msg_end|>`
        # tokens once it has finished emitting the JSON object. `max_new_tokens=512` is
        # roughly 3x the longest legitimate JSON answer; the upstream default (-1 -> 7500)
        # is what was causing 1k+ token tails of repeated JSON in earlier runs.
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.text_repetition_penalty = text_repetition_penalty
        self.text_top_k = text_top_k
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.kimi_vllm_max_audios_per_prompt = max(1, int(kimi_vllm_max_audios_per_prompt))
        self.silence_seconds = float(silence_seconds)
        self._kimia = None  # kimia_infer.api.kimia.KimiAudio
        self._vllm_llm = None
        self._temp_files: List[str] = []
        self._initialize()

    def _initialize_vllm(self) -> bool:
        try:
            from vllm import LLM  # type: ignore
            try:
                import vllm as _vllm  # type: ignore
                vllm_version = getattr(_vllm, "__version__", "unknown")
            except Exception:
                vllm_version = "unknown"
            print(f"Initializing vLLM for Kimi-Audio (vllm=={vllm_version}): {self.model_path}")
            # vLLM Kimi-Audio currently caps audios at 1/prompt. Asking for more
            # is harmless when the cap matches `kimi_vllm_max_audios_per_prompt`,
            # but it lets users bump both knobs in lock-step if vLLM lifts the cap.
            limit_audio = self.kimi_vllm_max_audios_per_prompt
            self._vllm_llm = LLM(
                model=self.model_path,
                trust_remote_code=True,
                limit_mm_per_prompt={"audio": limit_audio},
                dtype="bfloat16",
                gpu_memory_utilization=self.gpu_memory_utilization,
                max_model_len=self.max_model_len,
                enforce_eager=True,
            )
            print(f"✓ vLLM Kimi-Audio initialised (limit_mm_per_prompt={{audio: {limit_audio}}}, "
                  f"batched generate path enabled)")
            return True
        except Exception as e:
            err_text = str(e)
            # Mainline vLLM added a Kimi-Audio-specific tokenizer (vllm.tokenizers.kimi_audio.KimiAudioTokenizer)
            # that exposes `all_special_ids`. Older vLLM falls through to the generic TikTokenTokenizer path,
            # which doesn't have that attribute and crashes init. Surface a clear, actionable message.
            tokenizer_signature = (
                "TikTokenTokenizer has no attribute all_special_ids"
                in err_text
                or "all_special_ids" in err_text
                and "TikToken" in err_text
            )
            if tokenizer_signature:
                hint = (
                    "vLLM Kimi-Audio support requires vLLM >= 0.20.1 (which registers the dedicated\n"
                    "`vllm.tokenizers.kimi_audio.KimiAudioTokenizer`). Your installed vLLM is falling back to\n"
                    "the generic TikToken tokenizer, which doesn't expose `all_special_ids` and so init fails.\n"
                    "Fix options:\n"
                    "  1) Upgrade vLLM:  pip install --upgrade 'vllm>=0.20.1'  (then rerun with --use-vllm)\n"
                    "  2) Drop --use-vllm and rely on the kimia_infer transformers path (the default).\n"
                    "     With the recent sampling tweaks (greedy + max_new_tokens=512) this path is roughly\n"
                    "     50-60 s/example on a 7B GPU, ~12x faster than the previous default.\n"
                )
                msg = f"vLLM Kimi-Audio init failed (incompatible vLLM version): {e}\n\n{hint}"
            else:
                msg = f"vLLM Kimi-Audio init failed: {e}"
            if self.require_vllm:
                raise RuntimeError(msg) from e
            print(f"⚠ {msg}\n  Falling back to kimia_infer.")
            self._vllm_llm = None
            return False

    def _initialize_kimia(self) -> None:
        try:
            from kimia_infer.api.kimia import KimiAudio  # type: ignore
        except ImportError as e:
            raise ImportError(
                "Could not import kimia_infer. Install Kimi-Audio with one of:\n"
                "  # A) Recommended: pip install straight from GitHub\n"
                "  pip install torch && pip install git+https://github.com/MoonshotAI/Kimi-Audio.git\n"
                "  # B) Clone + requirements\n"
                "  git clone https://github.com/MoonshotAI/Kimi-Audio.git\n"
                "  cd Kimi-Audio && git submodule update --init --recursive && pip install -r requirements.txt\n"
                f"Underlying error: {e}"
            ) from e
        print(f"Loading Kimi-Audio (kimia_infer): {self.model_path}")
        self._kimia = KimiAudio(model_path=self.model_path, load_detokenizer=self.load_detokenizer)
        print("✓ Kimi-Audio loaded")

    def _initialize(self) -> None:
        ok = False
        if self.use_vllm:
            ok = self._initialize_vllm()
        if not ok:
            self._initialize_kimia()

    def analyze_audio(self, audio_path: str, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("KimiAudioProvider supports MCQ evaluation only; use evaluate_audio_choice.")

    def compare_tones(self, audio_paths: List[str], **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("KimiAudioProvider supports MCQ evaluation only; use evaluate_audio_choice.")

    def cleanup_temp_files(self) -> None:
        for p in list(self._temp_files):
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass
        self._temp_files.clear()

    def _materialize_audio_path(self, audio_input: Any) -> str:
        """Return a file path that Kimi can read; writes a temp wav for arrays/Audio dicts."""
        import tempfile
        import soundfile as sf
        if isinstance(audio_input, (str, Path)):
            return str(audio_input)
        arr, sr = load_audio_as_array(audio_input, default_sr=self.sample_rate)
        f = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        path = f.name
        f.close()
        sf.write(path, arr, sr)
        self._temp_files.append(path)
        return path

    def _build_qwen_prompt(self, request: Any) -> str:
        from src.prompts.qwen_prompts import get_prompt
        context, situation = _extract_context_situation(getattr(request, "prompt", ""))
        return get_prompt(
            prompt_name=self.prompt_name,
            sentence_num=getattr(request, "sentence_num", 4),
            context=context,
            situation=situation,
            use_s6_shortened=bool(getattr(request, "use_s6_shortened", False)),
            use_s6_multiturn_factor=bool(getattr(request, "use_s6_multiturn_factor", False)),
        )

    def _kimia_messages_for_request(self, request: Any, audio_paths: List[Any]) -> List[Dict[str, Any]]:
        """Map a Qwen-style prompt with N audio placeholders into a Kimi message list.

        Resulting structure: alternating text/audio user messages corresponding to
        each placeholder, followed by a final text instruction message.
        """
        qwen_prompt = self._build_qwen_prompt(request)
        parts, _ = split_qwen_audio_tokens(qwen_prompt)
        if len(parts) - 1 != len(audio_paths):
            # Fallback to a single text + grouped audios when token count doesn't match.
            cleaned = _strip_qwen_audio_tokens(qwen_prompt)
            guide = _build_audio_guide_text(
                audio_count=len(audio_paths),
                sentence_num=getattr(request, "sentence_num", 4),
                use_s6_multiturn_factor=bool(getattr(request, "use_s6_multiturn_factor", False)),
            )
            messages: List[Dict[str, Any]] = [
                {"role": "user", "message_type": "text", "content": guide + "\n\n" + cleaned},
            ]
            for ap in audio_paths:
                messages.append({"role": "user", "message_type": "audio", "content": self._materialize_audio_path(ap)})
            return messages

        messages = []
        for i, part in enumerate(parts):
            stripped = part.strip()
            if stripped:
                messages.append({"role": "user", "message_type": "text", "content": stripped})
            if i < len(parts) - 1:
                messages.append({
                    "role": "user",
                    "message_type": "audio",
                    "content": self._materialize_audio_path(audio_paths[i]),
                })
        return messages

    def _kimia_generate(self, messages: List[Dict[str, Any]]) -> str:
        # Greedy / low-temp decoding + repetition penalty drastically reduces the
        # "model finishes JSON, then loops `<|im_msg_end|>` and re-emits JSON" tail we saw
        # with the upstream defaults. We also pass an explicit `max_new_tokens` because
        # kimia_infer.api.kimia.KimiAudio.generate defaults to -1 -> 7500 - prompt_len.
        sampling_params = {
            "audio_temperature": 0.0,
            "audio_top_k": 1,
            "text_temperature": self.temperature,
            "text_top_k": self.text_top_k,
            "audio_repetition_penalty": 1.0,
            "audio_repetition_window_size": 64,
            "text_repetition_penalty": self.text_repetition_penalty,
            "text_repetition_window_size": 16,
            "max_new_tokens": int(self.max_new_tokens),
        }
        try:
            wav, text = self._kimia.generate(messages, **sampling_params, output_type="text")
        except TypeError:
            # Older Kimi releases use positional sampling_params and may not accept some kwargs.
            fallback_params = {k: v for k, v in sampling_params.items() if k != "max_new_tokens"}
            try:
                wav, text = self._kimia.generate(
                    messages, **fallback_params, max_new_tokens=int(self.max_new_tokens),
                    output_type="text",
                )
            except TypeError:
                result = self._kimia.generate(messages, fallback_params, output_type="text")
                if isinstance(result, tuple) and len(result) == 2:
                    _, text = result
                else:
                    text = result
        if isinstance(text, (list, tuple)) and text:
            text = text[0]
        return str(text)

    def _build_vllm_generate_input(
        self,
        request: Any,
        audio_paths: List[Any],
        prev_resp: Any = None,
        prev_audio: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        """Build one ``LLM.generate({"prompt", "multi_modal_data"})`` entry.

        Follows vLLM upstream ``KimiAudioForConditionalGeneration.get_generation_prompt``:
        the prompt string uses ``<|im_kimia_user_msg_start|>`` / ``<|im_kimia_assistant_msg_start|>``
        (NOT ``<|im_user_msg_start|>`` / ``<|im_assistant_msg_start|>``) and a single
        ``<|im_media_begin|><|im_kimia_text_blank|><|im_media_end|>`` audio placeholder.
        vLLM's ``KimiAudioTokenizer.encode`` allow-lists those tokens; embedding them via
        ``LLM.chat()`` + Jinja produces "disallowed special token" errors.

        vLLM caps at 1 audio per prompt, so multiple clips are concatenated with
        ``silence_seconds`` gaps (same as MiMo). Multi-turn S6: previous-turn audios
        are prepended to the concat and the prior assistant JSON is inlined in text.
        """
        import numpy as np

        audio_inputs = list(audio_paths)
        text_blocks: List[str] = []

        if prev_resp is not None and prev_audio:
            audio_inputs = list(prev_audio) + audio_inputs
            if isinstance(prev_resp, dict):
                prev_json = json.dumps(
                    {
                        "selected": prev_resp.get("selected_option")
                        or prev_resp.get("selected", ""),
                        "reasoning": prev_resp.get("reasoning", ""),
                    },
                    ensure_ascii=False,
                )
            else:
                prev_json = str(prev_resp)
            text_blocks.append(f"Previous turn assistant answer: {prev_json}")

        qwen_prompt = self._build_qwen_prompt(request)
        cleaned = _strip_qwen_audio_tokens(qwen_prompt)
        guide = _build_audio_guide_text(
            audio_count=len(audio_inputs),
            sentence_num=getattr(request, "sentence_num", 4),
            use_s6_multiturn_factor=bool(getattr(request, "use_s6_multiturn_factor", False)),
        )
        if len(audio_inputs) > 1:
            text_blocks.append(
                f"The audio below concatenates {len(audio_inputs)} segments "
                f"separated by ~{self.silence_seconds:g} s of silence."
            )
        text_blocks.extend([guide, cleaned])
        user_content = "\n\n".join(text_blocks) + "\n" + _KIMI_VLLM_AUDIO_PLACEHOLDER

        prompt = (
            f"{_KIMI_VLLM_USER_START}{user_content}"
            f"{_KIMI_VLLM_MSG_END}{_KIMI_VLLM_ASSISTANT_START}"
        )

        if len(audio_inputs) == 1:
            arr, sr = load_audio_as_array(audio_inputs[0], default_sr=self.sample_rate)
        else:
            arr, sr = concatenate_audio_with_silence(
                audio_inputs, silence_seconds=self.silence_seconds, target_sr=self.sample_rate
            )

        return {
            "prompt": prompt,
            "multi_modal_data": {"audio": [(arr.astype(np.float32), sr)]},
        }

    def _vllm_batch_generate(
        self,
        batch_requests: List,
        all_audio_paths: List[List[Any]],
        previous_responses: Optional[List] = None,
        previous_audio_paths: Optional[List] = None,
    ) -> List[str]:
        """Run vLLM ``LLM.generate(inputs, sampling_params)`` over the whole batch.

        Uses ``KimiAudioMultiModalProcessor`` batching: pad waveforms to a common
        hop-aligned length so ``MultiModalFieldConfig.batched`` can stack
        ``whisper_input_features`` instead of passing a bare Python list.
        """
        from vllm import SamplingParams  # type: ignore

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
        if len(inputs) > 1:
            print(f"  Kimi vLLM batched generate ({len(inputs)} requests, padded audio)")
        try:
            outputs = self._vllm_llm.generate(inputs, sampling_params=sampling)
        except TypeError:
            outputs = self._vllm_llm.generate(prompts=inputs, sampling_params=sampling)
        except Exception as e:
            print(f"⚠ vLLM Kimi batched generate failed ({e}); falling back per-request.")
            outputs = []
            for inp in inputs:
                try:
                    out = self._vllm_llm.generate([inp], sampling_params=sampling)
                    outputs.append(out[0] if out else None)
                except TypeError:
                    out = self._vllm_llm.generate(prompts=[inp], sampling_params=sampling)
                    outputs.append(out[0] if out else None)
                except Exception as e2:
                    print(f"⚠ vLLM Kimi per-request generate also failed: {e2}")
                    outputs.append(None)

        for output, req_idx in zip(outputs, per_request_indices):
            if output is None:
                results_by_idx[req_idx] = ""
                continue
            try:
                results_by_idx[req_idx] = output.outputs[0].text  # type: ignore[attr-defined]
            except Exception:
                results_by_idx[req_idx] = ""

        return [results_by_idx.get(i, "") for i in range(len(batch_requests))]

    def evaluate_audio_choice(self, prompt: str, audio_paths: List[Any], **kwargs: Any) -> Dict[str, Any]:
        from dataclasses import dataclass

        @dataclass
        class _Req:
            prompt: str
            audio_paths: List[Any]
            example_id: str = ""
            run_idx: int = 0
            sentence_num: int = 4
            high_eq_option: str = "option1"
            use_s6_shortened: bool = False
            use_s6_multiturn_factor: bool = False

        return self.evaluate_audio_choice_batch([_Req(prompt=prompt, audio_paths=audio_paths)])[0]

    def _ingest_prev_turn(
        self,
        request: Any,
        messages: List[Dict[str, Any]],
        prev_resp: Any,
        prev_audio: Any,
    ) -> List[Dict[str, Any]]:
        """Splice a previous user/assistant turn before the current `messages` (kimia path)."""
        if prev_resp is None or not prev_audio:
            return messages
        prev_msgs = self._kimia_messages_for_request(request, prev_audio)
        if isinstance(prev_resp, dict):
            assistant_text = json.dumps(
                {
                    "selected": prev_resp.get("selected_option") or prev_resp.get("selected", ""),
                    "reasoning": prev_resp.get("reasoning", ""),
                },
                ensure_ascii=False,
            )
        else:
            assistant_text = str(prev_resp)
        return (
            prev_msgs
            + [{"role": "assistant", "message_type": "text", "content": assistant_text}]
            + messages
        )

    def evaluate_audio_choice_batch(
        self,
        batch_requests: List,
        previous_conversations: Optional[List] = None,
        previous_responses: Optional[List] = None,
        previous_audio_paths: Optional[List] = None,
        save_prompt_file: Optional[str] = None,
        batch_info: Optional[Dict] = None,
    ) -> List[Dict[str, Any]]:
        if self._kimia is None and self._vllm_llm is None:
            raise RuntimeError("Kimi-Audio not initialized.")
        results: List[Optional[Dict[str, Any]]] = [None] * len(batch_requests)
        first_messages_repr: Optional[str] = None

        all_audio_paths: List[List[Any]] = []
        for request in batch_requests:
            all_audio_paths.append(list(request.audio_paths) if request.audio_paths else [])

        # --- Fast path: vLLM batched generate over the entire batch ---
        if self._vllm_llm is not None:
            try:
                raws = self._vllm_batch_generate(
                    batch_requests,
                    all_audio_paths,
                    previous_responses=previous_responses,
                    previous_audio_paths=previous_audio_paths,
                )
                for idx, raw in enumerate(raws):
                    if not all_audio_paths[idx]:
                        results[idx] = {"error": "No audio paths"}
                        continue
                    if not raw:
                        # Empty result → leave as None so the kimia_infer fallback below tries it.
                        continue
                    cleaned = truncate_to_first_json(raw)
                    parsed = parse_mcq_response(cleaned)
                    parsed["raw_response"] = cleaned
                    results[idx] = parsed
            except Exception as e:
                print(f"⚠ vLLM batched generation failed entirely ({e}); routing all to kimia_infer.")

        # --- Slow path: kimia_infer per request (also serves as fallback for any holes) ---
        for idx, request in enumerate(batch_requests):
            if results[idx] is not None:
                continue
            try:
                audio_paths = all_audio_paths[idx]
                if not audio_paths:
                    results[idx] = {"error": "No audio paths"}
                    continue

                prev_resp = (
                    previous_responses[idx]
                    if previous_responses and idx < len(previous_responses)
                    else None
                )
                prev_audio_for_idx = (
                    previous_audio_paths[idx]
                    if previous_audio_paths and idx < len(previous_audio_paths)
                    else None
                )

                if self._kimia is None:
                    results[idx] = {
                        "error": "Kimi vLLM batch produced no output and kimia_infer fallback is unavailable.",
                        "raw_response": "",
                    }
                    continue

                messages = self._kimia_messages_for_request(request, audio_paths)
                messages = self._ingest_prev_turn(request, messages, prev_resp, prev_audio_for_idx)
                if first_messages_repr is None:
                    first_messages_repr = json.dumps(
                        [
                            {k: (v if k != "content" or m.get("message_type") != "audio" else "<audio:%s>" % v)
                             for k, v in m.items()}
                            for m in messages
                        ],
                        ensure_ascii=False,
                        indent=2,
                    )
                raw = self._kimia_generate(messages)
                if not isinstance(raw, str):
                    raw = str(raw)
                cleaned = truncate_to_first_json(raw)
                parsed = parse_mcq_response(cleaned)
                parsed["raw_response"] = cleaned
                results[idx] = parsed
            except Exception as e:
                import traceback
                results[idx] = {
                    "error": f"Kimi request {idx} failed: {e}",
                    "raw_response": "",
                    "traceback": traceback.format_exc(),
                }
            finally:
                self.cleanup_temp_files()

        if first_messages_repr is not None and save_prompt_file:
            try:
                from pathlib import Path
                p = Path(save_prompt_file)
                p.parent.mkdir(parents=True, exist_ok=True)
                with open(p, "a", encoding="utf-8") as f:
                    f.write("\n" + "=" * 70 + "\n")
                    f.write(f"KimiAudio kimia_infer messages sample "
                            f"(batch {batch_info.get('batch_idx') if batch_info else '?'}, "
                            f"sentence {batch_info.get('sentence_num') if batch_info else '?'})\n")
                    f.write("=" * 70 + "\n")
                    f.write(first_messages_repr + "\n")
            except Exception:
                pass

        # Replace any leftover Nones with explicit errors so the downstream pipeline never sees None.
        return [
            r if r is not None else {"error": "Kimi produced no result", "raw_response": ""}
            for r in results
        ]


class FunAudioChatProvider(AudioModelProvider):
    """Fun-Audio-Chat (FunAudioLLM / Alibaba) provider.

    Two backends:

    1. **Mainline vLLM (opt-in via ``use_vllm=True``).** Requires a vLLM build that
       ships ``FunAudioChatForConditionalGeneration`` (see
       https://docs.vllm.ai/en/stable/api/vllm/model_executor/models/funaudiochat/).
       We feed ``LLM.generate(list_of_{prompt, multi_modal_data})`` in a single
       batched call. Prompts are built from inlined constants + a hand-rolled ChatML
       template — **no Fun-Audio-Chat GitHub repo clone is needed** when vLLM init
       succeeds (same pattern as ``KimiAudioProvider``).

    2. **Transformers (default / vLLM fallback).** ``register_funaudiochat()`` +
       ``AutoModelForSeq2SeqLM`` + ``AutoProcessor``. Requires the upstream repo on
       ``PYTHONPATH`` (see ``evaluation.md``).

    On vLLM init failure the run transparently falls back to transformers unless
    ``require_vllm=True``.
    """

    is_on_device = True

    def __init__(
        self,
        model_path: str = "FunAudioLLM/Fun-Audio-Chat-8B",
        device: str = "cuda:0",
        torch_dtype: str = "bfloat16",
        prompt_name: str = "base",
        sample_rate: int = 16000,
        max_new_tokens: int = 1024,
        use_vllm: bool = False,
        require_vllm: bool = False,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 8192,
        max_audio_per_prompt: int = 9,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 1,
        repetition_penalty: float = 1.0,
        vllm_placeholder: str = "<|audio_bos|><|AUDIO|><|audio_eos|>",
        model_name: Optional[str] = None,
        **_: Any,
    ) -> None:
        if model_name:
            model_path = model_name
        self.model_path = model_path
        self.device = device
        self.torch_dtype = torch_dtype
        self.prompt_name = prompt_name
        self.sample_rate = sample_rate
        self.max_new_tokens = max_new_tokens
        # vLLM-specific knobs (no-op when use_vllm=False).
        self.use_vllm = use_vllm
        self.require_vllm = require_vllm
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.max_audio_per_prompt = max_audio_per_prompt
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.repetition_penalty = repetition_penalty
        self.vllm_placeholder = vllm_placeholder
        self.model = None
        self.processor = None
        self.vllm_llm = None
        self._audio_template: Optional[str] = None
        self._system_prompt: Optional[str] = None
        self._audio_arrays_cache: Dict[Any, List[Any]] = {}
        self._temp_files: List[str] = []
        self._initialize()

    def _resolve_dtype(self):
        import torch
        return {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }.get(self.torch_dtype, torch.bfloat16)

    def _initialize(self) -> None:
        print(f"Loading Fun-Audio-Chat: {self.model_path} (device={self.device}, dtype={self.torch_dtype})")
        ok = False
        if self.use_vllm:
            ok = self._initialize_vllm()
        if ok:
            self._audio_template = _FUNAUDIO_AUDIO_TEMPLATE
            self._system_prompt = _FUNAUDIO_DEFAULT_S2T_PROMPT
            print("✓ Fun-Audio-Chat using vLLM (no Fun-Audio-Chat repo / transformers weights)")
            return
        self._initialize_transformers()

    def _initialize_transformers(self) -> None:
        try:
            import torch  # noqa: F401
            from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoProcessor
        except ImportError as e:
            raise ImportError(
                "transformers is required for FunAudioChatProvider. "
                f"Underlying error: {e}"
            ) from e
        try:
            from funaudiochat.register import register_funaudiochat  # type: ignore
            from utils.constant import (  # type: ignore
                DEFAULT_S2T_PROMPT,
                AUDIO_TEMPLATE,
            )
        except ImportError as e:
            raise ImportError(
                "Could not import funaudiochat (transformers fallback path). "
                "Fun-Audio-Chat has no setup.py / pyproject.toml, so `pip install -e` does not work. "
                "Recommended setup:\n"
                "  git clone --recurse-submodules https://github.com/FunAudioLLM/Fun-Audio-Chat.git\n"
                "  cd Fun-Audio-Chat && pip install -r requirements.txt\n"
                "Then either symlink the two packages into SpeechEQ:\n"
                "  ln -s /abs/path/to/Fun-Audio-Chat/funaudiochat /abs/path/to/SpeechEQ/funaudiochat\n"
                "  ln -s /abs/path/to/Fun-Audio-Chat/utils        /abs/path/to/SpeechEQ/utils\n"
                "or export PYTHONPATH=/abs/path/to/Fun-Audio-Chat:$PYTHONPATH before running evaluate.py.\n"
                "Alternatively, pass --use-vllm to skip the repo entirely when vLLM init succeeds.\n"
                "See evaluation.md (Fun-Audio-Chat install notes) for the full recipe.\n"
                f"Underlying error: {e}"
            ) from e

        register_funaudiochat()
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self._audio_template = AUDIO_TEMPLATE
        self._system_prompt = DEFAULT_S2T_PROMPT

        config = AutoConfig.from_pretrained(self.model_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_path,
            config=config,
            torch_dtype=self._resolve_dtype(),
            device_map=self.device,
        )
        try:
            self.model.sp_gen_kwargs.update({"text_greedy": True, "disable_speech": True})
        except Exception:
            pass
        print("✓ Fun-Audio-Chat loaded (transformers backend)")

    def _initialize_model(self) -> None:
        """Backward-compatible alias for ``_initialize``."""
        self._initialize()

    def _apply_chat_template_text(
        self,
        conversation: List[Dict[str, str]],
        add_generation_prompt: bool = True,
    ) -> str:
        if self.processor is not None:
            return self.processor.apply_chat_template(
                conversation, add_generation_prompt=add_generation_prompt, tokenize=False
            )
        return _format_funaudio_chat_prompt(
            conversation, add_generation_prompt=add_generation_prompt
        )

    def _initialize_vllm(self) -> bool:
        """Best-effort init of mainline vLLM; returns True iff `self.vllm_llm` is ready."""
        try:
            from vllm import LLM  # type: ignore
            try:
                import vllm as _vllm  # type: ignore
                vllm_version = getattr(_vllm, "__version__", "unknown")
            except Exception:
                vllm_version = "unknown"
            print(f"Initializing vLLM for Fun-Audio-Chat (vllm=={vllm_version}): {self.model_path}")
            vllm_dtype_map = {
                "bfloat16": "bfloat16",
                "float16": "half",
                "float32": "float",
                "auto": "auto",
            }
            vllm_dtype = vllm_dtype_map.get(self.torch_dtype, "bfloat16")
            self.vllm_llm = LLM(
                model=self.model_path,
                trust_remote_code=True,
                limit_mm_per_prompt={"audio": self.max_audio_per_prompt},
                dtype=vllm_dtype,
                gpu_memory_utilization=self.gpu_memory_utilization,
                max_model_len=self.max_model_len,
                enforce_eager=True,
            )
            print("✓ vLLM Fun-Audio-Chat initialised (batched generate path enabled)")
            return True
        except Exception as e:
            err_text = str(e)
            # The mainline vLLM PR for FunAudioChat registers
            # `FunAudioChatForConditionalGeneration`. On vLLM builds that predate it,
            # init fails with "Model architectures ['FunAudioChatForConditionalGeneration']
            # are not supported for now." Surface a clear, actionable message.
            arch_missing = (
                "FunAudioChatForConditionalGeneration" in err_text
                or "are not supported" in err_text
            )
            if arch_missing:
                hint = (
                    "Mainline vLLM support for Fun-Audio-Chat requires a vLLM build that\n"
                    "registers `FunAudioChatForConditionalGeneration` (upstream PR; ships in\n"
                    "vLLM >= 0.11.x main, check `vllm.model_executor.models.funaudiochat`).\n"
                    "Fix options:\n"
                    "  1) Upgrade vLLM:  pip install -U 'vllm>=0.11.0' (or main)\n"
                    "  2) Drop --use-vllm and rely on the transformers backend (the default).\n"
                )
                msg = f"vLLM Fun-Audio-Chat init failed (architecture not registered): {e}\n\n{hint}"
            else:
                msg = f"vLLM Fun-Audio-Chat init failed: {e}"
            if self.require_vllm:
                raise RuntimeError(msg) from e
            print(f"⚠ {msg}\n  Falling back to transformers AutoModelForSeq2SeqLM.")
            self.vllm_llm = None
            return False

    def analyze_audio(self, audio_path: str, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("FunAudioChatProvider supports MCQ evaluation only; use evaluate_audio_choice.")

    def compare_tones(self, audio_paths: List[str], **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("FunAudioChatProvider supports MCQ evaluation only; use evaluate_audio_choice.")

    def cleanup_temp_files(self) -> None:
        for p in list(self._temp_files):
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass
        self._temp_files.clear()

    def _audio_paths_cache_key(self, audio_paths: List[Any]) -> tuple:
        parts: List[Any] = []
        for p in audio_paths:
            if isinstance(p, (str, os.PathLike)):
                parts.append(os.path.abspath(str(p)))
            else:
                parts.append(repr(type(p)))
        return tuple(parts)

    def _load_arrays_for_paths(self, audio_paths: List[Any]) -> List[Any]:
        """Load/resample audio paths with caching (helps across num_runs duplicates)."""
        import numpy as np
        cache_key = self._audio_paths_cache_key(audio_paths)
        cached = self._audio_arrays_cache.get(cache_key)
        if cached is not None:
            return cached
        arrays: List[Any] = []
        for ap in audio_paths:
            arr, sr = load_audio_as_array(ap, default_sr=self.sample_rate)
            if sr != self.sample_rate:
                try:
                    import librosa
                    arr = librosa.resample(arr, orig_sr=sr, target_sr=self.sample_rate)
                except Exception:
                    pass
            arrays.append(arr.astype(np.float32))
        self._audio_arrays_cache[cache_key] = arrays
        return arrays

    def _build_user_content(self, request: Any, audio_paths: List[Any]) -> Tuple[str, List["Any"]]:
        """Return (user_content_text_with_AUDIO_TEMPLATEs, list_of_audio_arrays)."""
        from src.prompts.qwen_prompts import get_prompt
        context, situation = _extract_context_situation(getattr(request, "prompt", ""))
        qwen_prompt = get_prompt(
            prompt_name=self.prompt_name,
            sentence_num=getattr(request, "sentence_num", 4),
            context=context,
            situation=situation,
            use_s6_shortened=bool(getattr(request, "use_s6_shortened", False)),
            use_s6_multiturn_factor=bool(getattr(request, "use_s6_multiturn_factor", False)),
        )
        parts, pattern = split_qwen_audio_tokens(qwen_prompt)
        token_slots = len(parts) - 1
        arrays = self._load_arrays_for_paths(audio_paths)

        if token_slots == len(audio_paths):
            # 1-to-1 substitution.
            user_text = self._audio_template.join(parts) if self._audio_template else qwen_prompt
        else:
            # Token count mismatch: fall back to a guide + all AUDIO_TEMPLATE inline.
            cleaned = _strip_qwen_audio_tokens(qwen_prompt)
            guide = _build_audio_guide_text(
                audio_count=len(audio_paths),
                sentence_num=getattr(request, "sentence_num", 4),
                use_s6_multiturn_factor=bool(getattr(request, "use_s6_multiturn_factor", False)),
            )
            placeholders = "\n".join(
                [f"Audio {i + 1}: {self._audio_template}" for i in range(len(audio_paths))]
            )
            user_text = f"{guide}\n\n{placeholders}\n\n{cleaned}"
        return user_text, arrays

    def _build_conversation_and_arrays(
        self,
        request: Any,
        audio_paths: List[Any],
        prev_resp: Any = None,
        prev_audio: Optional[List[Any]] = None,
    ) -> Tuple[List[Dict[str, str]], List[Any]]:
        """Build the (system, [user, assistant,] user) conversation + concatenated audio arrays.

        Shared by the transformers and vLLM batched paths so a switch between them
        doesn't introduce subtle prompt drift.
        """
        user_text, arrays = self._build_user_content(request, audio_paths)
        conversation: List[Dict[str, str]] = [
            {"role": "system", "content": self._system_prompt or ""},
            {"role": "user", "content": user_text},
        ]
        if prev_resp is not None and prev_audio:
            prev_user_text, prev_arrays = self._build_user_content(request, prev_audio)
            if isinstance(prev_resp, dict):
                assistant_text = json.dumps(
                    {
                        "selected": prev_resp.get("selected_option")
                        or prev_resp.get("selected", ""),
                        "reasoning": prev_resp.get("reasoning", ""),
                    },
                    ensure_ascii=False,
                )
            else:
                assistant_text = str(prev_resp)
            conversation = [
                {"role": "system", "content": self._system_prompt or ""},
                {"role": "user", "content": prev_user_text},
                {"role": "assistant", "content": assistant_text},
                {"role": "user", "content": user_text},
            ]
            arrays = prev_arrays + arrays
        return conversation, arrays

    def _build_vllm_input(
        self,
        request: Any,
        audio_paths: List[Any],
        prev_resp: Any = None,
        prev_audio: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        """Build one `{"prompt": ..., "multi_modal_data": {"audio": [(arr, sr), ...]}}` entry.

        Mainline vLLM picks up audios from `multi_modal_data["audio"]` and binds them
        to occurrences of `<|audio_bos|><|AUDIO|><|audio_eos|>` in the prompt string.
        The FunAudioChat HF chat template renders our `AUDIO_TEMPLATE` placeholders,
        which is the same string for upstream Fun-Audio-Chat; if a future template
        diverges, `self.vllm_placeholder` is configurable.
        """
        conversation, arrays = self._build_conversation_and_arrays(
            request, audio_paths, prev_resp=prev_resp, prev_audio=prev_audio
        )
        text = self._apply_chat_template_text(conversation, add_generation_prompt=True)
        if self._audio_template and self.vllm_placeholder and self._audio_template != self.vllm_placeholder:
            text = text.replace(self._audio_template, self.vllm_placeholder)
        audio_mm: List[Tuple[Any, int]] = [(arr, self.sample_rate) for arr in arrays]
        return {"prompt": text, "multi_modal_data": {"audio": audio_mm}}

    def _prebuild_vllm_inputs(
        self,
        batch_requests: List,
        all_audio_paths: List[List[Any]],
        previous_responses: Optional[List] = None,
        previous_audio_paths: Optional[List] = None,
    ) -> Tuple[List[Dict[str, Any]], List[int], Optional[str], Optional[List[Any]]]:
        """Build all vLLM generate payloads in parallel before one batched call."""
        from concurrent.futures import ThreadPoolExecutor

        built: List[Optional[tuple[int, Dict[str, Any], Optional[str], Optional[List[Any]]]]] = [
            None for _ in batch_requests
        ]

        def _build_one(idx: int) -> None:
            audio_paths = all_audio_paths[idx]
            if not audio_paths:
                return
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
                inp = self._build_vllm_input(
                    batch_requests[idx], audio_paths,
                    prev_resp=prev_resp, prev_audio=prev_audio,
                )
                built[idx] = (idx, inp, inp.get("prompt"), audio_paths)
            except Exception as e:
                print(f"⚠ Fun-Audio-Chat vLLM input build failed for request {idx}: {e}")

        workers = min(max(1, len(batch_requests)), 16)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_build_one, range(len(batch_requests))))

        inputs: List[Dict[str, Any]] = []
        per_request_indices: List[int] = []
        first_prompt: Optional[str] = None
        first_audio_paths: Optional[List[Any]] = None
        for item in built:
            if item is None:
                continue
            idx, inp, prompt, paths = item
            if first_prompt is None and prompt is not None:
                first_prompt = prompt
                first_audio_paths = paths
            inputs.append(inp)
            per_request_indices.append(idx)
        return inputs, per_request_indices, first_prompt, first_audio_paths

    def _vllm_batch_generate(
        self,
        batch_requests: List,
        all_audio_paths: List[List[Any]],
        previous_responses: Optional[List] = None,
        previous_audio_paths: Optional[List] = None,
    ) -> Tuple[List[str], Optional[str], Optional[List[Any]]]:
        """Run a single batched `LLM.generate(inputs, sampling_params)` call.

        Returns ``(raws_aligned_with_batch_requests, first_prompt, first_audio_paths)``
        for prompt-sample logging. Entries that fail to build are returned as empty
        strings so the caller can mark them as errors without aborting the batch.
        """
        from vllm import SamplingParams  # type: ignore

        n = len(batch_requests)
        print(f"  Fun-Audio-Chat vLLM batch: pre-building {n} request(s) ...")
        inputs, per_request_indices, first_prompt, first_audio_paths = self._prebuild_vllm_inputs(
            batch_requests,
            all_audio_paths,
            previous_responses=previous_responses,
            previous_audio_paths=previous_audio_paths,
        )
        if self._audio_arrays_cache:
            print(f"  Fun-Audio-Chat vLLM: {len(self._audio_arrays_cache)} unique audio path set(s) cached")

        results_by_idx: Dict[int, str] = {}
        if not inputs:
            return ["" for _ in batch_requests], first_prompt, first_audio_paths

        _pad_funaudio_vllm_batch_audios(inputs)
        print(f"  Fun-Audio-Chat vLLM: batched generate over {len(inputs)} input(s) ...")

        sampling = SamplingParams(
            max_tokens=int(self.max_new_tokens),
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k if self.top_k and self.top_k > 0 else -1,
            repetition_penalty=self.repetition_penalty,
        )
        try:
            outputs = self.vllm_llm.generate(inputs, sampling_params=sampling)
        except TypeError:
            outputs = self.vllm_llm.generate(prompts=inputs, sampling_params=sampling)
        except Exception as e:
            print(f"⚠ vLLM Fun-Audio-Chat batched generate failed ({e}); per-request fallback.")
            outputs = []
            for inp in inputs:
                try:
                    out = self.vllm_llm.generate([inp], sampling_params=sampling)
                    outputs.append(out[0] if out else None)
                except Exception as e2:
                    print(f"⚠ vLLM Fun-Audio-Chat per-request also failed: {e2}")
                    outputs.append(None)

        for output, req_idx in zip(outputs, per_request_indices):
            if output is None:
                results_by_idx[req_idx] = ""
                continue
            try:
                results_by_idx[req_idx] = output.outputs[0].text  # type: ignore[attr-defined]
            except Exception:
                results_by_idx[req_idx] = ""

        filled = sum(1 for i in per_request_indices if results_by_idx.get(i))
        print(f"  Fun-Audio-Chat vLLM batch done: {filled}/{len(inputs)} non-empty")

        return (
            [results_by_idx.get(i, "") for i in range(len(batch_requests))],
            first_prompt,
            first_audio_paths,
        )

    def evaluate_audio_choice(self, prompt: str, audio_paths: List[Any], **kwargs: Any) -> Dict[str, Any]:
        from dataclasses import dataclass

        @dataclass
        class _Req:
            prompt: str
            audio_paths: List[Any]
            example_id: str = ""
            run_idx: int = 0
            sentence_num: int = 4
            high_eq_option: str = "option1"
            use_s6_shortened: bool = False
            use_s6_multiturn_factor: bool = False

        return self.evaluate_audio_choice_batch([_Req(prompt=prompt, audio_paths=audio_paths)])[0]

    def evaluate_audio_choice_batch(
        self,
        batch_requests: List,
        previous_conversations: Optional[List] = None,
        previous_responses: Optional[List] = None,
        previous_audio_paths: Optional[List] = None,
        save_prompt_file: Optional[str] = None,
        batch_info: Optional[Dict] = None,
    ) -> List[Dict[str, Any]]:
        if self.vllm_llm is None and self.processor is None:
            raise RuntimeError("Fun-Audio-Chat not initialized (no vLLM engine and no transformers processor).")

        results: List[Optional[Dict[str, Any]]] = [None] * len(batch_requests)
        first_text: Optional[str] = None
        first_audio_paths: Optional[List[Any]] = None

        all_audio_paths: List[List[Any]] = []
        for request in batch_requests:
            all_audio_paths.append(list(request.audio_paths) if request.audio_paths else [])

        # --- Fast path: vLLM batched generate over the whole batch (Qwen-style) ---
        if self.vllm_llm is not None:
            try:
                raws, vllm_first_text, vllm_first_audio = self._vllm_batch_generate(
                    batch_requests,
                    all_audio_paths,
                    previous_responses=previous_responses,
                    previous_audio_paths=previous_audio_paths,
                )
                if vllm_first_text is not None:
                    first_text = vllm_first_text
                    first_audio_paths = vllm_first_audio
                for idx, raw in enumerate(raws):
                    if not all_audio_paths[idx]:
                        results[idx] = {"error": "No audio paths"}
                        continue
                    if not raw:
                        results[idx] = {
                            "error": "Fun-Audio-Chat vLLM returned empty output",
                            "raw_response": "",
                        }
                        continue
                    cleaned = truncate_to_first_json(raw)
                    parsed = parse_mcq_response(cleaned)
                    parsed["raw_response"] = cleaned
                    results[idx] = parsed
            except Exception as e:
                print(f"⚠ vLLM Fun-Audio-Chat batched generation failed entirely ({e}); "
                      f"routing remaining requests to transformers (if available).")

        # --- Slow path: transformers per request (also fallback for any holes) ---
        for idx, request in enumerate(batch_requests):
            if results[idx] is not None:
                continue
            audio_paths = all_audio_paths[idx]
            if not audio_paths:
                results[idx] = {"error": "No audio paths"}
                continue
            if self.model is None:
                # vLLM produced an empty/missing result and we don't have transformers loaded.
                results[idx] = {
                    "error": "Fun-Audio-Chat vLLM produced no output and transformers fallback is unavailable.",
                    "raw_response": "",
                }
                continue
            try:
                prev_resp = (
                    previous_responses[idx]
                    if previous_responses and idx < len(previous_responses)
                    else None
                )
                prev_audio_for_idx = (
                    previous_audio_paths[idx]
                    if previous_audio_paths and idx < len(previous_audio_paths)
                    else None
                )
                conversation, arrays = self._build_conversation_and_arrays(
                    request, audio_paths, prev_resp=prev_resp, prev_audio=prev_audio_for_idx
                )

                text = self._apply_chat_template_text(conversation, add_generation_prompt=True)
                inputs = self.processor(
                    text=text,
                    audio=arrays,
                    return_tensors="pt",
                    return_token_type_ids=False,
                ).to(self.model.device)

                generate_ids, _ = self.model.generate(**inputs)
                generate_ids = generate_ids[:, inputs.input_ids.size(1):]
                raw = self.processor.decode(generate_ids[0], skip_special_tokens=True)

                if first_text is None:
                    first_text = text
                    first_audio_paths = audio_paths
                cleaned = truncate_to_first_json(raw if isinstance(raw, str) else str(raw))
                parsed = parse_mcq_response(cleaned)
                parsed["raw_response"] = cleaned
                results[idx] = parsed
            except Exception as e:
                import traceback
                results[idx] = {
                    "error": f"FunAudio request {idx} failed: {e}",
                    "raw_response": "",
                    "traceback": traceback.format_exc(),
                }

        if first_text is not None and save_prompt_file:
            try:
                from pathlib import Path
                p = Path(save_prompt_file)
                p.parent.mkdir(parents=True, exist_ok=True)
                with open(p, "a", encoding="utf-8") as f:
                    f.write("\n" + "=" * 70 + "\n")
                    backend = "vLLM" if self.vllm_llm is not None else "transformers"
                    f.write(f"FunAudio prompt sample ({backend}, batch "
                            f"{batch_info.get('batch_idx') if batch_info else '?'}, "
                            f"sentence {batch_info.get('sentence_num') if batch_info else '?'})\n")
                    f.write("=" * 70 + "\n")
                    if first_audio_paths:
                        f.write("Audio files (in order):\n")
                        for i, ap in enumerate(first_audio_paths, 1):
                            f.write(f"  {i}. {ap}\n")
                    f.write("\nProcessed text (after chat template):\n")
                    f.write(first_text + "\n")
            except Exception:
                pass

        return [
            r if r is not None else {"error": "Fun-Audio-Chat produced no result", "raw_response": ""}
            for r in results
        ]


class AudioModelFactory:
    """Factory for creating audio model providers."""

    _providers = {
        "audioflamingo": AudioFlamingoProvider,
        "llama": LlamaAudioProvider,
        "qwen": QwenAudioProvider,
        "openai": OpenAIAudioProvider,
        "gemini": GeminiPortkeyAudioProvider,
        "mimo": MiMoAudioProvider,
        "kimi": KimiAudioProvider,
        "funaudio": FunAudioChatProvider,
    }
    
    @classmethod
    def create(cls, provider_name: str, config: Optional[Dict[str, Any]] = None) -> AudioModelProvider:
        """Create an audio model provider instance."""
        if provider_name not in cls._providers:
            raise ValueError(
                f"Unknown provider: {provider_name}. "
                f"Available: {list(cls._providers.keys())}"
            )
        
        provider_class = cls._providers[provider_name]
        config = config or {}
        return provider_class(**config)

