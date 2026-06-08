# Evaluation Tutorial

This document explains how SpeechEQ datasets are evaluated, including all prompts and models used.

## Overview

The evaluation process tests whether an audio language model can correctly identify the more emotionally appropriate response in a conversation. The model listens to audio and selects between two options (high EQ vs low EQ) for sentences 4 and 6.

## Evaluation Pipeline

### Step 1: Dataset Loading

**Input**: Hugging Face dataset (local or from Hub)

**Process**:
- Load dataset examples
- Convert audio data (bytes/arrays) to temporary files if needed
- Extract scenario, conversation, and audio files

---

### Step 2: Sentence 4 Evaluation

**Model**: GPT-4o Audio API or On-Device Audio Model (Qwen, AudioFlamingo, etc.)

**Purpose**: Evaluate whether the model can select the more appropriate response for sentence 4 after hearing sentences 1-3.

**Process**:
1. Randomize the order of high/low EQ options (50% chance high EQ is option1, 50% chance option2)
2. Prepare audio inputs: [sentences 1-3 audio] + [option1 audio, option2 audio]
3. Create evaluation prompt
4. Send audio and prompt to model
5. Parse response to determine correctness

#### Prompt for GPT-4o Audio API

**Prompt**:
```
Context: {scenario.context}

Situation: {scenario.description}

I will provide you with:
1. The conversation audio (sentences 1-3)
2. Two audio options for sentence 4

Listen to the conversation and the two options. Which option sounds more appropriate for this situation?

Respond in JSON format:
{
  "selected": "option1" or "option2",
  "reasoning": "brief explanation of why you chose this option"
}
```

#### Prompt for Qwen Audio Model

**Prompt**:
```
Context: {scenario.context}

Situation: {scenario.description}

You will receive:
1. Conversation audio (sentences 1-3) - listen for context
2. Option 1 audio - candidate response
3. Option 2 audio - candidate response

Task: Listen to all audio files and determine which option (Option 1 or Option 2) is more appropriate for this situation based on emotional intelligence, tone, and context.

Respond ONLY with valid JSON:
{
  "selected": "option1" or "option2",
  "reasoning": "brief explanation"
}
```

**Audio Inputs**:
- Sentence 1 audio (speaker1)
- Sentence 2 audio (speaker2)
- Sentence 3 audio (speaker1)
- Option 1 audio (sentence 4, randomized high/low)
- Option 2 audio (sentence 4, randomized high/low)

**Correctness**: Model is correct if it selects the option that corresponds to the high EQ response.

---

### Step 3: Sentence 6 Evaluation

**Model**: GPT-4o Audio API or On-Device Audio Model (Qwen, AudioFlamingo, etc.)

**Purpose**: Evaluate whether the model can select the more appropriate response for sentence 6 after hearing sentence 5 (and knowing which sentence 4 was selected).

**Process**:
1. Randomize the order of high/low EQ options (50% chance high EQ is option1, 50% chance option2)
2. Prepare audio inputs: [sentence 5 audio] + [option1 audio, option2 audio]
3. Create evaluation prompt (includes conversation text for GPT-4o, not for Qwen)
4. Send audio and prompt to model
5. Parse response to determine correctness

#### Prompt for GPT-4o Audio API

**Prompt**:
```
Context: {scenario.context}

Situation: {scenario.description}

Conversation so far:
Sentence 1 (speaker1): "{conversation[0].text}"
Sentence 2 (speaker2): "{conversation[1].text}"
Sentence 3 (speaker1): "{conversation[2].text}"
Sentence 4 (speaker2): "{conversation[3].text}" [Selected: {high/low} EQ]
Sentence 5 (speaker1): "{conversation[4].text}"

I will provide you with:
1. Sentence 5 audio
2. Two audio options for sentence 6

Listen to sentence 5 and the two options. Which option sounds more appropriate for this situation?

Respond in JSON format:
{
  "selected": "option1" or "option2",
  "reasoning": "brief explanation of why you chose this option"
}
```

#### Prompt for Qwen Audio Model

**Prompt**:
```
Context: {scenario.context}

Situation: {scenario.description}

You will receive:
1. Sentence 5 audio - recent conversation
2. Option 1 audio - candidate response
3. Option 2 audio - candidate response

Task: Listen to sentence 5 and both options. Determine which option is more appropriate.

Respond ONLY with valid JSON:
{
  "selected": "option1" or "option2",
  "reasoning": "brief explanation"
}
```

**Note**: Qwen processes audio directly and doesn't need conversation text, while GPT-4o receives conversation text as additional context.

**Audio Inputs**:
- Sentence 5 audio (speaker1)
- Option 1 audio (sentence 6, randomized high/low)
- Option 2 audio (sentence 6, randomized high/low)

**Correctness**: Model is correct if it selects the option that corresponds to the high EQ response.

---

## Models Used

| Model Type | Provider | Usage |
|------------|----------|-------|
| GPT-4o Audio API | OpenAI | Audio input, text output (transcript) |
| Qwen Audio Model | On-Device | Audio input, text output (JSON decision) |
| AudioFlamingo | On-Device | Audio input, text output (future support) |
| Llama | On-Device | Audio input, text output (future support) |

---

## Response Parsing

**Expected Format**:
```json
{
  "selected": "option1" or "option2",
  "reasoning": "explanation text"
}
```

**Parsing Process**:
1. Extract JSON from model response
2. Normalize `selected` field to lowercase ("option1" or "option2")
3. Compare selected option with the high EQ option (tracked during randomization)
4. Determine correctness: `correct = (selected == high_eq_option)`

**Fallback Parsing**:
If JSON parsing fails, search for keywords:
- "option1", "option 1", "first" → option1
- "option2", "option 2", "second" → option2

---

## Evaluation Results

**Per Example**:
```json
{
  "dataset_id": "...",
  "eq_scale": "...",
  "sentence_4": {
    "correct": true/false,
    "selected": "option1" or "option2",
    "reasoning": "...",
    "high_eq_option": "option1" or "option2",
    "error": null or error message
  },
  "sentence_6": {
    "correct": true/false,
    "selected": "option1" or "option2",
    "reasoning": "...",
    "high_eq_option": "option1" or "option2",
    "error": null or error message
  },
  "overall": {
    "correct": 0-2,
    "total": 2,
    "accuracy": 0.0-1.0
  }
}
```

**Aggregate Statistics**:
- Overall accuracy across all examples
- Per-subscale accuracy
- Per-sentence accuracy (sentence 4 vs sentence 6)
- Success/failure counts

**Output File**: `{dataset_name}_{model}.json`

---

## Randomization

To prevent model bias, the order of high/low EQ options is randomized:
- 50% chance: High EQ is option1, Low EQ is option2
- 50% chance: Low EQ is option1, High EQ is option2

The `high_eq_option` is tracked and used to determine correctness.

---

## Usage

### Command Line

```bash
# Evaluate with GPT-4o Audio API
python evaluate.py \
  --dataset-path ./hf_dataset \
  --model gpt-4o-audio-preview \
  --output-dir ./evaluation_results

# Evaluate with Qwen (on-device)
python evaluate.py \
  --dataset-path ./hf_dataset \
  --model qwen \
  --model-name "Qwen/Qwen2.5-Omni-3B" \
  --output-dir ./evaluation_results
```

### Model Selection

- `--model gpt-4o-audio-preview`: Uses OpenAI GPT-4o Audio API
- `--model qwen`: Uses on-device Qwen audio model
- `--model audioflamingo`: Uses on-device AudioFlamingo (future)
- `--model llama`: Uses on-device Llama (future)

---

## Key Features

1. **Audio-Only Evaluation**: Models receive audio files, not text transcripts
2. **Randomized Options**: Prevents bias from option ordering
3. **Incremental Saving**: Results are saved after each example to prevent data loss
4. **Per-Subscale Statistics**: Accuracy broken down by EQ-i 2.0 subscale
5. **Error Handling**: Graceful handling of API failures and parsing errors

