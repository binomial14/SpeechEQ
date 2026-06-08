# Qwen Prompt Library

This directory contains the prompt library for Qwen audio evaluation models. The library allows you to easily add and test different prompts without modifying the core evaluation code.

## Current Prompts

- **base**: The default prompt (saved from the original implementation)

## Usage

### From Command Line

```bash
# List all available prompts
python evaluate.py --list-prompts

# Use a specific prompt
python evaluate.py --prompt-name base --model qwen ...
```

### From Code

```python
from src.prompts.qwen_prompts import get_prompt, get_system_message, list_available_prompts

# List available prompts
prompts = list_available_prompts()  # ['base', ...]

# Get a prompt for sentence 4
prompt_4 = get_prompt("base", sentence_num=4, context="Location", situation="Situation")

# Get a prompt for sentence 6
prompt_6 = get_prompt("base", sentence_num=6, context="", situation="")

# Get system message
system_msg = get_system_message("base")
```

## Adding a New Prompt

To add a new prompt, follow these steps:

1. **Create prompt functions** in `qwen_prompts.py`:

```python
def prompt_my_custom_sentence4(context: str, situation: str) -> str:
    """My custom prompt for sentence 4."""
    return f"""Your custom prompt here...
Location: {context}
Situation: {situation}
...
- Option 1: <|audio_bos|><|AUDIO|><|audio_eos|>
- Option 2: <|audio_bos|><|AUDIO|><|audio_eos|>
...
{{
  "selected": "option1" or "option2",
  "reasoning": "..."
}}"""

def prompt_my_custom_sentence6(context: str, situation: str) -> str:
    """My custom prompt for sentence 6."""
    return f"""Your custom prompt for sentence 6...
You chose <|audio_bos|><|AUDIO|><|audio_eos|> for Speaker 2.
...
- Option 1: <|audio_bos|><|AUDIO|><|audio_eos|>
- Option 2: <|audio_bos|><|AUDIO|><|audio_eos|>
...
{{
  "selected": "option1" or "option2",
  "reasoning": "..."
}}"""
```

2. **Register the prompt** in the `PROMPTS` dictionary:

```python
PROMPTS = {
    "base": (prompt_base_sentence4, prompt_base_sentence6),
    "my_custom": (prompt_my_custom_sentence4, prompt_my_custom_sentence6),  # Add this line
}
```

3. **Use your new prompt**:

```bash
python evaluate.py --prompt-name my_custom --model qwen ...
```

## Important Notes

- **Audio tokens**: Always use `<|audio_bos|><|AUDIO|><|audio_eos|>` as placeholders for audio. These will be replaced with actual audio data during evaluation.
- **JSON format**: The prompt must instruct the model to respond in JSON format with `"selected"` and `"reasoning"` fields.
- **Sentence 6**: The sentence 6 prompt should reference the previous choice and include the selected audio from sentence 4.
- **System message**: Currently all prompts use the same system message. To customize it, modify `SYSTEM_MESSAGE_BASE` or add prompt-specific system messages.

## Prompt Structure

### Sentence 4 Prompt
- Should include context and situation
- Should have 3 audio tokens for context (sentences 1-3)
- Should have 2 audio tokens for options (option 1 and option 2)
- Total: 5 audio tokens

### Sentence 6 Prompt
- Should reference the previous choice
- Should include the selected audio from sentence 4
- Should have 1 audio token for sentence 5
- Should have 2 audio tokens for options (option 1 and option 2)
- Total: 3 audio tokens (plus the selected audio from sentence 4 in the conversation history)

## Testing

After adding a new prompt, test it:

```python
from src.prompts.qwen_prompts import get_prompt

# Test sentence 4
prompt_4 = get_prompt("my_custom", 4, "Test Location", "Test Situation")
print(prompt_4)

# Test sentence 6
prompt_6 = get_prompt("my_custom", 6, "", "")
print(prompt_6)
```

Make sure the audio token count matches the expected number of audio files!

