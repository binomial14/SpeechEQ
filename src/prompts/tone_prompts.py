"""Tone evaluation prompt library for Qwen audio models.

This module contains all prompts used for tone evaluation (matching audio to tone text).
To add a new prompt, create a function that returns the prompt string
and register it in the PROMPTS dictionary.
"""

from typing import Dict, Callable, List


# System message used for all prompts
# SYSTEM_MESSAGE_BASE = "You are Qwen, an advanced AI developed by Alibaba Cloud, specialized in social dynamics and linguistic analysis. You possess high emotional intelligence and can perceive subtle cues in audio speech."
SYSTEM_MESSAGE_BASE = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."

def get_system_message(prompt_name: str = "base") -> str:
    """Get the system message for a given prompt.
    
    Args:
        prompt_name: Name of the prompt (default: "base")
    
    Returns:
        System message string
    """
    return SYSTEM_MESSAGE_BASE


def prompt_base_tone_evaluation(sentence_num: int, tone_high: str, tone_low: str) -> str:
    """Base prompt for tone evaluation.
    
    Args:
        sentence_num: Sentence number (4 or 6)
        tone_high: High EQ tone description
        tone_low: Low EQ tone description
    
    Returns:
        Prompt string for tone evaluation
    """
    return f"""# Task: Audio-to-Tone Matching
You will listen to TWO recordings of the same sentence. You must assign each recording to the most appropriate tone description. 

## [Tone Descriptions]
- Tone [X]: {tone_high}
- Tone [Y]: {tone_low}

## [Audio Clips]
- Audio [A]: <|audio_bos|><|AUDIO|><|audio_eos|>
- Audio [B]: <|audio_bos|><|AUDIO|><|audio_eos|>

## [Instructions]
1. Transcribe the EXACT words spoken in Audio [A] and Audio [B].
2. COMPARE the emotional delivery of Audio [A] and Audio [B] directly. 
3. Identify which one is Tone [X] and which is Tone [Y].
4. You MUST provide a distinct mapping. If A is X, B MUST be Y.

Respond ONLY in valid JSON:
{{
  "transcriptions": {{
    "audio_A": "Verbatim transcript of Audio [A]",
    "audio_B": "Verbatim transcript of Audio [B]"
  }},
  "matching": {{
    "Audio_A": "Tone [X] or Tone [Y]",
    "Audio_B": "The remaining Tone"
  }},
  "logical_justification": "Why does Audio A fit its assigned tone better than B?"
}}"""


def prompt_select_audio(sentence_num: int, tone_high: str, tone_low: str = "") -> str:
    """Select audio prompt for tone evaluation.
    
    This prompt provides two audio files and only the high tone description.
    The model must select which audio (A or B) matches the tone.
    
    Args:
        sentence_num: Sentence number (4 or 6)
        tone_high: High EQ tone description (only this is used)
        tone_low: Low EQ tone description (not used, but kept for compatibility)
    
    Returns:
        Prompt string for audio selection
    """
    return f"""# Task: Comparative Acoustic Identification
You will hear two audio recordings with IDENTICAL text. Your mission is to distinguish them based ONLY on their vocal delivery and acoustic properties. 

## [Target Tone Description]
{tone_high}

## [Audio Clips]
- Audio [A]: <|audio_bos|><|AUDIO|><|audio_eos|>
- Audio [B]: <|audio_bos|><|AUDIO|><|audio_eos|>

## [Mission Instructions]
1. IGNORE the text meaning. Focus strictly on HOW the words are spoken.
2. Analyze the PROSODY: Compare the pitch contour (high/low), speech rate (fast/slow), and vocal tension (sharp/soft) of both clips.
3. Identify which specific recording matches the [Target Tone Description].

Respond ONLY in valid JSON:
{{
  "acoustic_observations": {{
    "audio_A": "Analyze the pitch, intensity, and rhythm of Audio A.",
    "audio_B": "Analyze the pitch, intensity, and rhythm of Audio B."
  }},
  "comparison_summary": "Describe the most distinct acoustic difference you heard between A and B.",
  "selected_audio": "Audio [A]" or "Audio [B]",
  "reasoning": "How do the specific acoustic features of the selected clip align with the target tone description?"
}}"""


# Register all prompts here
# Format: "prompt_name": function
PROMPTS: Dict[str, Callable] = {
    "base": prompt_base_tone_evaluation,
    "select_audio": prompt_select_audio,
    # Add new prompts here:
    # "prompt_name": prompt_name_tone_evaluation,
}


def get_prompt(prompt_name: str = "base", sentence_num: int = 4, tone_high: str = "", tone_low: str = "") -> str:
    """Get a prompt by name.
    
    Args:
        prompt_name: Name of the prompt to use (default: "base")
        sentence_num: Sentence number (4 or 6)
        tone_high: High EQ tone description
        tone_low: Low EQ tone description (optional, not used for select_audio)
    
    Returns:
        Prompt string
    
    Raises:
        ValueError: If prompt_name is not found or sentence_num is invalid
    """
    if prompt_name not in PROMPTS:
        available = ", ".join(PROMPTS.keys())
        raise ValueError(f"Prompt '{prompt_name}' not found. Available prompts: {available}")
    
    if sentence_num not in [4, 6]:
        raise ValueError(f"Invalid sentence_num: {sentence_num}. Must be 4 or 6.")
    
    prompt_func = PROMPTS[prompt_name]
    return prompt_func(sentence_num, tone_high, tone_low)


def list_available_prompts() -> List[str]:
    """List all available prompt names.
    
    Returns:
        List of prompt names
    """
    return list(PROMPTS.keys())


# Example: How to add a new prompt
# 
# def prompt_custom_tone_evaluation(sentence_num: int, tone_high: str, tone_low: str) -> str:
#     """Custom prompt for tone evaluation."""
#     return f"""Your custom prompt here...
# Sentence {sentence_num}
# Tone 1: {tone_high}
# Tone 2: {tone_low}
# ..."""
# 
# Then add to PROMPTS:
# PROMPTS["custom"] = prompt_custom_tone_evaluation


