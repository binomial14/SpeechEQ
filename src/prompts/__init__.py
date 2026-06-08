"""Prompt library for Qwen audio evaluation models."""

from .qwen_prompts import get_prompt, get_system_message, list_available_prompts
from .tone_prompts import get_prompt as get_tone_prompt, get_system_message as get_tone_system_message, list_available_prompts as list_tone_prompts

__all__ = [
    'get_prompt', 'get_system_message', 'list_available_prompts',
    'get_tone_prompt', 'get_tone_system_message', 'list_tone_prompts'
]

