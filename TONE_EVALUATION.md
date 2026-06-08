# Tone Evaluation

This document describes the tone evaluation task, which tests the model's ability to match audio clips to their corresponding tone descriptions.

## Task Description

The tone evaluation task is simpler than the full MCQ evaluation:
- For each example, we load **only sentence 4 and sentence 6**
- Each sentence has:
  - Two tone descriptions (high EQ and low EQ)
  - Two audio files (high EQ and low EQ)
- The model's task: Match each audio clip to its correct tone description

## Usage

### Basic Usage

```bash
# Evaluate with default settings
python tone_evaluation.py --dataset-path ./hf_dataset --model qwen --model-name Qwen/Qwen2.5-Omni-3B

# Use vLLM for faster inference
python tone_evaluation.py --dataset-path ./hf_dataset --model qwen --model-name Qwen/Qwen2.5-Omni-3B --use-vllm

# Load from Hugging Face Hub
python tone_evaluation.py --dataset-path username/dataset-name --from-hub --model qwen --model-name Qwen/Qwen2.5-Omni-3B --use-vllm

# Test with limited examples
python tone_evaluation.py --dataset-path ./hf_dataset --model qwen --model-name Qwen/Qwen2.5-Omni-3B --max-examples 10
```

### Using Different Prompts

```bash
# List available prompts
python tone_evaluation.py --list-prompts

# Use a specific prompt
python tone_evaluation.py --dataset-path ./hf_dataset --model qwen --prompt-name base
```

## Arguments

- `--dataset-path` (required): Path to Hugging Face dataset (local directory or Hub repo ID)
- `--from-hub`: Load dataset from Hugging Face Hub
- `--output-dir`: Output directory for results (default: `./tone_evaluation_results`)
- `--model`: Model to use (default: `qwen`)
- `--model-name`: Specific model name (e.g., `Qwen/Qwen2.5-Omni-3B`)
- `--config`: Path to config file (default: `config.yaml`)
- `--max-examples`: Maximum number of examples to evaluate (for testing)
- `--use-vllm`: Use vLLM for faster inference
- `--prompt-name`: Name of prompt to use (default: `base`)
- `--list-prompts`: List all available prompts and exit

## Output Format

Results are saved to: `{output_dir}/{dataset_name}_{model}_{prompt}_tone.json`

The output includes:
- Per-example results with:
  - Sentence 4 matching results (audio1/audio2 → tone1/tone2)
  - Sentence 6 matching results
  - Correctness for each audio match
  - Model reasoning
  - Raw model response
- Summary statistics:
  - Sentence 4 accuracy
  - Sentence 6 accuracy
  - Overall accuracy (both sentences correct)

## Adding New Prompts

To add a new prompt for tone evaluation:

1. Edit `src/prompts/tone_prompts.py`
2. Create a function:
```python
def prompt_my_custom_tone_evaluation(sentence_num: int, tone_high: str, tone_low: str) -> str:
    """My custom prompt for tone evaluation."""
    return f"""Your custom prompt here...
Sentence {sentence_num}
Tone 1 (High EQ): {tone_high}
Tone 2 (Low EQ): {tone_low}
...
- Audio Clip 1: <|audio_bos|><|AUDIO|><|audio_eos|>
- Audio Clip 2: <|audio_bos|><|AUDIO|><|audio_eos|>
...
{{
  "audio1_matches": "tone1" or "tone2",
  "audio2_matches": "tone1" or "tone2",
  "reasoning": "..."
}}"""
```

3. Register it in the `PROMPTS` dictionary:
```python
PROMPTS["my_custom"] = prompt_my_custom_tone_evaluation
```

4. Use it:
```bash
python tone_evaluation.py --prompt-name my_custom ...
```

## Expected Response Format

The model should respond in JSON format:
```json
{
  "audio1_matches": "tone1" or "tone2",
  "audio2_matches": "tone1" or "tone2",
  "reasoning": "Brief explanation of matching decisions"
}
```

Where:
- `tone1` = High EQ tone description
- `tone2` = Low EQ tone description
- Each audio clip must be matched to exactly one tone description

## Evaluation Logic

1. **Randomization**: Audio order is randomized to prevent position bias
   - 50% chance: Audio 1 = high EQ, Audio 2 = low EQ
   - 50% chance: Audio 1 = low EQ, Audio 2 = high EQ

2. **Correctness**: 
   - Audio 1 is correct if it matches the expected tone
   - Audio 2 is correct if it matches the expected tone
   - Both must be correct for the sentence to be marked as correct

3. **Accuracy Calculation**:
   - Sentence 4 accuracy: % of examples where both audio matches are correct
   - Sentence 6 accuracy: % of examples where both audio matches are correct
   - Overall accuracy: % of examples where both sentence 4 and sentence 6 are correct

## Differences from MCQ Evaluation

- **Simpler task**: Only matching audio to tone, not selecting appropriate responses
- **Fewer inputs**: Only sentence 4 and 6, not full conversation context
- **Different prompts**: Uses tone evaluation prompts, not MCQ prompts
- **Different parsing**: Parses `audio1_matches` and `audio2_matches` instead of `selected`


