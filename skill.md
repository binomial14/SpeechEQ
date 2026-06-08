---
description: "SpeechEQ project context — generation and evaluation pipeline reference"
---

# SpeechEQ Pipeline Reference

**Paper:** SpeechEQ: Benchmarking Emotional Intelligence Quotient in Socially Aware Voice Conversational Models
**Framework:** EQ-i 2.0 · 15 subscales · 5 dimensions · 2,265 examples · 42.37 hrs audio

---

## Generation Pipeline

Entry point: `generate.py` → `src/data_generation/batch_generator.py` → `src/data_generation/generator.py`

Each example runs through 5 stages via `TextGenerator` then `AudioGenerator`:

### Stage 1 — Scenario (`TextGenerator.generate_scenario`)
LLM (GPT-4o) generates a realistic social scenario for a given EQ subscale. Output JSON includes:
- Title, context/setting, description
- `speaker1_name/role/gender`, `speaker2_name/role/gender`
- `speaker1_persona` (one, always high-EQ)
- `speaker2_persona_1` (high EQ), `speaker2_persona_2` (low EQ type A), `speaker2_persona_3` (low EQ type B)
- `eq_skill_tested`

Fixed conversation pattern: sentences 1,3,5 = speaker1; sentences 2,4,6 = speaker2. Sentences 4 and 6 are the MCQ targets.

### Stage 2 — Conversation (`TextGenerator.generate_conversation`)
LLM generates 6 sentences following the fixed speaker pattern. Speaker assignments are validated and corrected if the model deviates.

### Stage 3 — Tone Descriptions (`TextGenerator.generate_three_tone_descriptions` + `select_best_high_low_eq`)
For sentences 4 and 6 (the MCQ turns):
1. Generate 3 tone instructions — one per persona (one high-EQ, two low-EQ variants)
   - Format: short imperative, ≤15 words, e.g. `"Speak warmly and slowly with calm confidence."`
   - May include one non-verbal cue in brackets: `"[nervous laugh] speak fast and defensive..."`
2. LLM selects the best high-EQ tone and best low-EQ tone from the 3 (the third is discarded)

For sentences 1, 2, 3, 5 (context turns): only one tone instruction is generated (high-EQ, speaker1 persona).

### Stage 4 — TTS Synthesis (`AudioGenerator.generate_audio_from_text`)
Converts text + tone instruction to audio. Produces **8 MP3 files per example**:

| File | Content |
|------|---------|
| `01.mp3` | Sentence 1 — context |
| `02.mp3` | Sentence 2 — context |
| `03.mp3` | Sentence 3 — context |
| `04.mp3` | Sentence 4 — HIGH EQ delivery (MCQ option) |
| `05.mp3` | Sentence 4 — LOW EQ delivery (MCQ option) |
| `06.mp3` | Sentence 5 — bridge |
| `07.mp3` | Sentence 6 — HIGH EQ delivery (MCQ option) |
| `08.mp3` | Sentence 6 — LOW EQ delivery (MCQ option) |

TTS providers: `OpenAI gpt-4o-mini-tts` (11 voices, sequential) or `Qwen3-TTS` (batch synthesis via `tts.batch_synthesize()`). Voice is gender-matched and consistent per speaker via `tts.get_voice_for_speaker(speaker, gender)`.

### Stage 5 — Post-TTS Filter (`PostTTSFilter.check_audio_distinguishability`)
For each high/low EQ pair, extracts acoustic features (pitch, rate, spectral centroid, energy, MFCC, duration) using librosa. Rejects the example if fewer than 4/8 features differ between the pair. `returns {"overall_pass": bool}`.

**Deduplication:** MD5 hash of scenario title+context+description + all 6 sentence texts. Shared across parallel workers via thread-safe lock. Duplicate examples are retried up to `max_retries=3`.

---

## Evaluation Pipeline

Entry point: `evaluate.py` → `src/evaluation/batch_processor.py` → `src/evaluation/mcq_evaluator.py`

### MCQEvaluator

Core class: `MCQEvaluator` in `src/evaluation/mcq_evaluator.py`

**Turn 1 — `evaluate_sentence_4(dataset)`**
1. Load context audio: sentences 1, 2, 3
2. Load options: `sentence_4_high` and `sentence_4_low`
3. **Randomize** option order (prevents position bias): `high_is_option = "option1"` or `"option2"` via `random.random() < 0.5`
4. Send to audio model: `[s1, s2, s3, option1, option2]`
5. Parse JSON response `{"selected": "option1"|"option2", "reasoning": "..."}` 
6. **Correct if** `selected == high_is_option`

**Turn 2 — `evaluate_sentence_6(dataset, selected_sentence_4)`**
1. Load sentence 5 audio
2. Load options: `sentence_6_high` and `sentence_6_low`
3. Randomize option order same way
4. Send to audio model: `[s5, option1, option2]`
5. Correct if selected matches high-EQ option

**Prompts differ by model type:**
- Cloud APIs (GPT-4o): prompt includes `context`, `description`, and for Turn 6 also `conversation_text` (transcript of S1–S5 with selected EQ level noted)
- On-device models (Qwen, MiMo, Kimi, FunAudio): prompt includes only `context` and `description` — no transcript; models reason from audio only. Detected via `is_on_device_audio_model(self.audio_model)`

### Metrics

| Metric | Definition |
|--------|-----------|
| **Acc₁** | Turn 1 accuracy (sentence 4 selection) |
| **Acc₂** | Turn 2 accuracy (sentence 6 selection) |
| **Acc_traj** | Trajectory accuracy — both turns correct |
| **SEQ** | Spoken EQ score, normalized (μ=100, σ=15), formula: `max(μ-4σ, min(μ+4σ, μ + σ·Z))` where Z is standardized Acc_traj using MAD |

### Audio Model Abstraction

All models go through `AudioModelFactory.create(provider, config)` in `src/models/audio_models.py`.

| Provider arg | Model |
|---|---|
| `openai` / `gpt-4o-audio-preview` | GPT-4o Audio Preview (cloud) |
| `gemini` | Gemini 2.5-pro via Portkey |
| `qwen` | Qwen2.5-Omni or Qwen3-Omni (on-device, vLLM or transformers) |
| `mimo` | MiMo-Audio-7B-Instruct (on-device, vLLM-omni) |
| `kimi` | Kimi-Audio-7B-Instruct (on-device) |
| `funaudio` | FunAudioChat-8B (on-device) |

Model calls `audio_model.evaluate_audio_choice(prompt, audio_inputs)` → returns `{"selected": ..., "reasoning": ...}`.

Audio inputs are either file paths (local data) or numpy arrays (HuggingFace dataset).

### Evaluator Types (`--evaluator` flag)

| Type | Class | Description |
|------|-------|-------------|
| `mcq` | `MCQEvaluator` | Default two-round forced choice |
| `text` | `TextEvaluator` | Text-only baseline (no audio) |
| `ser_llm` | `SERLLMEvaluator` | Speech emotion recognition via LLM |
| `persona` | `PersonaEvaluator` | Persona-conditioned evaluation |
| `multiturn-factor` | `MultiturnFactorEvaluator` | Ablation: multi-turn factors |

---

## Key File Map

| File | Role |
|------|------|
| `generate.py` | CLI: `--examples-per-subscale`, `--subscale`, `--llm-provider`, `--tts-provider`, `--parallel-workers` |
| `evaluate.py` | CLI: `--dataset-path`, `--model`, `--model-name`, `--evaluator`, `--use-vllm`, `--from-hub` |
| `src/data_generation/generator.py` | `TextGenerator` + `AudioGenerator` — the full generation logic |
| `src/data_generation/batch_generator.py` | `BatchGenerator` — ThreadPoolExecutor (8 workers default), shared dedup hash |
| `src/data_generation/filters.py` | `PreTTSFilter`, `PostTTSFilter` — quality gates |
| `src/evaluation/mcq_evaluator.py` | `MCQEvaluator` — two-round MCQ, randomized option order, correctness logic |
| `src/evaluation/batch_processor.py` | Checkpointed batch evaluation, per-example upsert |
| `src/evaluation/process.py` | Result aggregation, per-subscale stats |
| `src/models/audio_models.py` | `AudioModelFactory`, `is_on_device_audio_model()` |
| `src/models/llm_providers.py` | `LLMFactory` — OpenAI, Anthropic, Qwen |
| `src/models/tts_providers.py` | `TTSFactory` — OpenAI TTS, Qwen3-TTS |
| `src/prompts/qwen_prompts.py` | Prompt templates for on-device evaluation |
| `config.yaml` | All 15 EQ subscales, generation settings, model defaults |

---

## Common Gotchas

- **Tone data keys are strings** in `tone_data` dict (JSON serialization): use `tone_data.get(str(sentence_num), {})`
- **Option randomization** is per-call, not per-example — `high_is_option` is stored per result
- **Qwen3-TTS** uses `batch_synthesize()` for efficiency; OpenAI TTS uses sequential `synthesize()` calls
- **Parallel ID collision**: timestamp-based IDs can collide under high concurrency; ID now includes a counter+UUID suffix
- **vLLM-omni** (for MiMo) requires a separate repo clone; path passed via `--vllm-omni-repo`
