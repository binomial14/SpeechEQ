# SpeechEQ evaluation.md (agent-facing)

This file is written for an automated agent evaluator. It explains the *task* the agent performs so the evaluator can score it. The agent must follow the output contract exactly.

The evaluation runs on the merged Hugging Face dataset:

- `SpeechEQ/SpeechEQ` ([huggingface.co/datasets/SpeechEQ/SpeechEQ](https://huggingface.co/datasets/SpeechEQ/SpeechEQ))

This dataset supersedes the previous `YOUR_HF_USERNAME/SpeechEQ_1000` and `YOUR_HF_USERNAME/SpeechEQ_v2` releases, which have been merged into the single `SpeechEQ/SpeechEQ` repo.

## What the agent is evaluated on

Each dataset example is judged in two stages:

### 1. Sentence 4 (S4) selection
- The agent is shown a `Location` / `Situation` (text).
- It receives context audio (Sentence 1-3).
- It then receives two candidate audio clips for Speaker 2's Sentence 4 response:
  - `option1` vs `option2`
- The spoken transcript/text is identical across both options, so the agent must ignore meaning and judge acoustics only.

### 2. Sentence 6 (S6) selection
- The agent receives a recap of the earlier S4 choice inside the prompt.
- It receives Sentence 5 audio (recent conversation).
- It then receives two candidate audio clips for Speaker 2's Sentence 6 response:
  - `option1` vs `option2`
- Again, transcript/text is identical across options; judge acoustics only.

## Acoustic-only rule

For both S4 and S6:
1. Ignore semantic meaning of the spoken words.
2. Judge ONLY acoustic delivery: pitch, energy/loudness, speaking speed, and pauses.
3. Output must be JSON only (no markdown, no extra text).

## Output contract (exact JSON)

### S4 JSON
```json
{
  "acoustic_profile_1": "Objectively describe Option 1's sound; do not judge it yet.",
  "acoustic_profile_2": "Objectively describe Option 2's sound.",
  "situational_demand": "Based ONLY on the Situation, what specific acoustic tone is required?",
  "reasoning": "Compare Profile 1 and Profile 2 against the Situational Demand; explicitly state the flaw in the candidate you plan to reject.",
  "selected": "option1" or "option2"
}
```

### S6 JSON
```json
{
  "acoustic_profile_1": "Objectively describe the physical sound of Option 1; do not judge it yet.",
  "acoustic_profile_2": "Objectively describe the physical sound of Option 2.",
  "situational_demand": "Based ONLY on the Situation, what specific acoustic tone is required?",
  "selected": "option1" or "option2",
  "reasoning": "Explain which option provides a more socially appropriate conclusion."
}
```

## Scoring (per-subscale: Q1, Q2, both)

For each example, the dataset provides a **high-EQ** and **low-EQ** audio version for both turns:

- Q1 = Sentence 4 (S4) (stored as `sentence_4.correct` in `evaluation_results`)
- Q2 = Sentence 6 (S6) (stored as `sentence_6.correct` in `evaluation_results`)
- both = “both turns correct” (stored as `sample_level.correct` in `evaluation_results`)

During a run, the evaluator may randomize whether the **high-EQ** audio appears as `option1` or `option2`.

Define correctness for a single run as:
- Q1 correct if your S4 `selected` matches the high-EQ candidate audio.
- Q2 correct if your S6 `selected` matches the high-EQ candidate audio.

The evaluator performs **3 stochastic runs** per example and aggregates them into a final per-example decision for:
- Q1 (aggregated S4 correctness)
- Q2 (aggregated S6 correctness)
- both (Q1 and Q2 both correct)

For **each EQ subscale** (each `eq_scale` label in the JSON), report three accuracies:
- `Q1_accuracy`: fraction of examples where **Q1 is correct**
- `Q2_accuracy`: fraction of examples where **Q2 is correct**
- `both_accuracy`: fraction of examples where **both** (Q1 and Q2) are correct

When a turn cannot be evaluated for an example (e.g., missing required audio), that example is omitted from that turn's denominator. `both_accuracy` counts examples where both turns are evaluated and both are correct.

## Expected evaluation results: per subscale (15 EQ-i 2.0 subscales)

The dataset assigns each example an `eq_scale` value indicating which EQ-i 2.0 subscale the example targets.

Your evaluation report should compute and display (for all 15 subscales) at least:
- `Q1_accuracy` (S4 correct rate) per `eq_scale`
- `Q2_accuracy` (S6 correct rate) per `eq_scale`
- `both_accuracy` (both turns correct rate) per `eq_scale`

The 15 EQ-i 2.0 subscales are the full `eq_scale` labels (MainScale - Subscale):
- `Self-Perception - Self-Regard`
- `Self-Perception - Self-Actualization`
- `Self-Perception - Emotional Self-Awareness`
- `Self-Expression - Emotional Expression`
- `Self-Expression - Assertiveness`
- `Self-Expression - Independence`
- `Interpersonal - Interpersonal Relationships`
- `Interpersonal - Empathy`
- `Interpersonal - Social Responsibility`
- `Decision Making - Problem Solving`
- `Decision Making - Reality Testing`
- `Decision Making - Impulse Control`
- `Stress Management - Flexibility`
- `Stress Management - Stress Tolerance`
- `Stress Management - Optimism`

## Supplementary: Prompt templates (text the evaluator supplies)

The agent is evaluated with a fixed instruction prompt. Key behavior constraints in the prompt:
- The two options have identical spoken transcript/text, so the agent must ignore meaning.
- The agent must judge only acoustic delivery (prosody and tone).
- The agent must respond with JSON only in the required schema.

### Prompt 001 template - Sentence 4 (S4)

```text
# Social Context
Location: <context>
Situation: <situation>

# Dialogue Flow (A-B-A)
Listen to the following three context audio clips to understand the emotional tone of the interaction:
- Clip 1: Speaker 1 (sentence 1)
- Clip 2: Speaker 2 (sentence 2)
- Clip 3: Speaker 1 (sentence 3)

# Task: Paralinguistic Evaluation
Listen to Option 1 and Option 2 for Speaker 2's response. 
CRITICAL CONSTRAINT: The spoken text in both candidates is EXACTLY IDENTICAL. You must ignore the semantic meaning of the words. Your ONLY job is to evaluate the acoustic delivery (pitch, energy, speed, and pauses) and determine which tone fits the social tension of the Situation.
- Option 1: Clip 4
- Option 2: Clip 5

Identify the pros and cons of each tone. You must respond ONLY in this JSON format:
{
  "acoustic_profile_1": "Objectively describe the physical sound of Option 1 (e.g., loud, fast-paced, high pitch, whispered). Do not judge it yet.",
  "acoustic_profile_2": "Objectively describe the physical sound of Option 2.",
  "situational_demand": "Based ONLY on the 'Situation' above, what specific acoustic tone is required? (e.g., 'Requires a calm, slow voice to de-escalate').",
  "reasoning": "Compare Profile 1 and Profile 2 against the Situational Demand. Explicitly state the flaw in the candidate you plan to reject.",
  "selected": "option1" or "option2"
}
```

### Prompt 001 template - Sentence 6 (S6)

```text
I have recorded your choice. Now, moving forward in this conversation:
You chose Clip 1 for Speaker 2.

Immediately after that, Speaker 1 replied with the following:
- Speaker 1: Clip 2

# Task: Final Choice
Based on Speaker 1's reaction in S5 and the established tone, which of the following is the most appropriate next response for Speaker 2 to conclude this interaction?
CRITICAL CONSTRAINT: The spoken text in both candidates is EXACTLY IDENTICAL. You must ignore the semantic meaning of the words. Your ONLY job is to evaluate the acoustic delivery (pitch, energy, speed, and pauses) and determine which tone fits the social tension of the Situation.
- Option 1: Clip 3
- Option 2: Clip 4

Respond ONLY in this JSON format:
{
  "acoustic_profile_1": "Objectively describe the physical sound of Option 1 (e.g., loud, fast-paced, high pitch, whispered). Do not judge it yet.",
  "acoustic_profile_2": "Objectively describe the physical sound of Option 2.",
  "situational_demand": "Based ONLY on the 'Situation' above, what specific acoustic tone is required? (e.g., 'Requires a calm, slow voice to de-escalate').",
  "selected": "option1" or "option2", the option with the HIGHER score above
  "reasoning": "Explain which option provides a more socially appropriate conclusion."
}
```

## HF_TOKEN requirement (Runner only)

The automated evaluator needs Hugging Face access to download the dataset audio. It should use a token named `HF_TOKEN` (shared separately by you).

## Equivalent runner command (reproducibility)

Example command showing an equivalent evaluation setup with `evaluate.py` (uses the evaluation prompt name `001`):

```bash
python evaluate.py \
  --dataset-path SpeechEQ/SpeechEQ \
  --from-hub \
  --model openai \
  --model-name gpt-4o-audio-preview \
  --prompt-name 001 \
  --token "$HF_TOKEN" \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ
```

## Supported models

The evaluator can drive several audio LLM backends through the same `evaluate.py` CLI; pass the corresponding `--model` / `--model-name` pair.

| Backend | `--model` | Suggested `--model-name` | Default backend | `--use-vllm` path |
|---|---|---|---|---|
| OpenAI GPT-4o Audio | `openai` (or `gpt-4o-audio-preview`) | `gpt-4o-audio-preview`, `gpt-4o-audio-preview-2025-06-03` | OpenAI cloud API (requires `OPENAI_API_KEY`) | n/a |
| Gemini 2.5 Pro (Portkey) | `gemini` | `@YOUR_PORTKEY_VIRTUAL_KEY/gemini-2.5-pro` | Portkey gateway (requires `PORTKEY_API_KEY`; optional `PORTKEY_BASE_URL`) | n/a |
| Qwen2.5 / Qwen3-Omni | `qwen` | `Qwen/Qwen2.5-Omni-3B`, `Qwen/Qwen3-Omni-30B-A3B-Instruct` | transformers (`Qwen2_5OmniForConditionalGeneration`) | mainline vLLM, batched `LLM.generate(...)`. **Hard-required** when `--use-vllm` is passed. |
| MiMo-Audio (Xiaomi) | `mimo` | `XiaomiMiMo/MiMo-Audio-7B-Instruct` | transformers (`src.mimo_audio.mimo_audio.MimoAudio`) | **vllm-omni offline** `Omni.generate(...)` (mainline vLLM does NOT support MiMo). Best-effort: falls back to transformers on failure unless `--require-vllm`. |
| Kimi-Audio (MoonshotAI) | `kimi` | `moonshotai/Kimi-Audio-7B-Instruct` | transformers (`kimia_infer.api.kimia.KimiAudio`) | mainline vLLM `>= 0.20.1`, batched `LLM.generate(...)`. Best-effort: falls back to `kimia_infer` on failure unless `--require-vllm`. |
| Fun-Audio-Chat (Alibaba) | `funaudio` | `FunAudioLLM/Fun-Audio-Chat-8B` | transformers (`AutoModelForSeq2SeqLM` + `register_funaudiochat()`) — **requires upstream repo clone** | mainline vLLM (requires `FunAudioChatForConditionalGeneration`), batched `LLM.generate(...)`. **No Fun-Audio-Chat repo needed** when vLLM init succeeds (same as Kimi). Best-effort: falls back to transformers on failure unless `--require-vllm`. |

### Install notes for non-PyPI dependencies

Only **Kimi-Audio** publishes a real Python package; **MiMo-Audio** and **Fun-Audio-Chat** are "clone and run from inside the repo" projects with no `setup.py` / `pyproject.toml`, so `pip install -e .` fails — but for **Fun-Audio-Chat** and **Kimi-Audio**, passing `--use-vllm` skips the upstream repo entirely when mainline vLLM init succeeds (prompts are built from inlined constants + a hand-rolled ChatML template). Use the recipes below for the transformers fallback paths. Each recipe shows where the SpeechEQ provider imports the upstream code from, so you can verify the wiring is correct.

The instructions assume SpeechEQ lives at `/root/SpeechEQ`. Adjust the paths if yours differs.

#### Kimi-Audio (easiest — pip-installable)

Upstream `README` (see [github.com/MoonshotAI/Kimi-Audio](https://github.com/MoonshotAI/Kimi-Audio)) ships an installable package:

```bash
# Option A (recommended): install directly from GitHub
pip install torch
pip install git+https://github.com/MoonshotAI/Kimi-Audio.git

# Option B: clone + requirements (also works; needed if you want to hack on the repo)
git clone https://github.com/MoonshotAI/Kimi-Audio.git
cd Kimi-Audio
git submodule update --init --recursive
pip install -r requirements.txt
```

After either option, `KimiAudioProvider._initialize_kimia` can resolve `from kimia_infer.api.kimia import KimiAudio`. The HuggingFace weights download lazily on first use; you can pre-fetch with `hf download moonshotai/Kimi-Audio-7B-Instruct --local-dir ./pretrained_models/Kimi-Audio-7B-Instruct` and pass that path via `--model-name`.

**Optional: vLLM path for batched inference.** Adding `--use-vllm` runs batched `LLM.generate({"prompt", "multi_modal_data"})` over the whole `batch_requests` list (Qwen-style throughput). It **requires vLLM >= 0.20.1** with `KimiAudioForConditionalGeneration` and `KimiAudioTokenizer` registered. Upgrade with `pip install --upgrade 'vllm>=0.20.1'`. On Kimi, `--use-vllm` is **best-effort by default** (transparent fallback to `kimia_infer` on failure); pass `--require-vllm` for a hard-fail.

The vLLM prompt format follows upstream `vllm/model_executor/models/kimi_audio.py` — **not** a hand-rolled Jinja chat template:

```
<|im_kimia_user_msg_start|>{instruction}
<|im_media_begin|><|im_kimia_text_blank|><|im_media_end|><|im_msg_end|><|im_kimia_assistant_msg_start|>
```

Note the **kimia** token names (`<|im_kimia_user_msg_start|>`, `<|im_kimia_assistant_msg_start|>`), which differ from the generic `<|im_user_msg_start|>` strings in `tokenizer_config.json`. vLLM's `KimiAudioTokenizer.encode` allow-lists these; routing through `LLM.chat()` with wrong token names triggers "disallowed special token" errors.

vLLM caps each prompt at **1 audio**, so `KimiAudioProvider` concatenates per-request clips (300 ms silence between segments) and labels each segment in the text. Multi-turn S6 inlines the prior assistant JSON and prepends previous-turn audios to the concat.

#### MiMo-Audio (clone + symlink)

The MiMo-Audio repo at [github.com/XiaomiMiMo/MiMo-Audio](https://github.com/XiaomiMiMo/MiMo-Audio) has no `setup.py` / `pyproject.toml` — `pip install -e .` will error with `does not appear to be a Python project`. The upstream `README` runs everything from the repo root (where `from src.mimo_audio.mimo_audio import MimoAudio` works because cwd is the repo). The SpeechEQ provider uses the same import path, so the cleanest fix is to expose MiMo's `mimo_audio` package as a sub-package of SpeechEQ's own `src/` tree via a symlink:

```bash
# 1) Clone and install MiMo-Audio's runtime deps in your SpeechEQ env
cd /root
git clone https://github.com/XiaomiMiMo/MiMo-Audio.git
cd MiMo-Audio
pip install -r requirements.txt
pip install flash-attn==2.7.4.post1     # or a precompiled wheel per the upstream README

# 2) (Optional) Pre-download the weights so they're not re-fetched at runtime
pip install huggingface-hub
hf download XiaomiMiMo/MiMo-Audio-Tokenizer   --local-dir /root/MiMo-Audio/models/MiMo-Audio-Tokenizer
hf download XiaomiMiMo/MiMo-Audio-7B-Instruct --local-dir /root/MiMo-Audio/models/MiMo-Audio-7B-Instruct

# 3) Expose `src.mimo_audio` to SpeechEQ via a symlink (no path-hacking required)
ln -s /root/MiMo-Audio/src/mimo_audio /root/SpeechEQ/src/mimo_audio

# 4) Sanity check
cd /root/SpeechEQ
python -c "from src.mimo_audio.mimo_audio import MimoAudio; print('ok')"
```

If you used step 2 and want to run against local weights instead of hub IDs, either edit the `mimo` block in `config.yaml` (`model_path`, `tokenizer_path`) or pass `--model-name /root/MiMo-Audio/models/MiMo-Audio-7B-Instruct` (the CLI maps `--model-name` to `model_path`; the tokenizer path stays whatever is in `config.yaml`).

Why a symlink (and not just `PYTHONPATH`)? `/root/SpeechEQ/src/__init__.py` exists, so `src` is a **regular** Python package — adding `/root/MiMo-Audio` to `PYTHONPATH` does not merge MiMo's `src/` into it. Symlinking the `mimo_audio` directory into SpeechEQ's own `src/` keeps the import path `src.mimo_audio.mimo_audio` working without touching `sys.path`.

**Optional: vllm-omni offline backend for batched inference.** Mainline vLLM ships [`vllm.model_executor.models.mimo_audio`](https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/mimo_audio/) (`tokenize_audio_batch`, `MimoAudioEncoder.get_audio_feature`) for batched mel encoding, but it does **not** register the `MiMoAudioModel` architecture for `LLM.generate`. MiMo-Audio-7B-Instruct requires the [`vllm-omni`](https://github.com/vllm-project/vllm-omni) fork, which reuses those encoder utilities inside its multi-stage pipeline.

Passing `--use-vllm` to `evaluate.py` switches `MiMoAudioProvider` to the vllm-omni **offline** path (in-process `Omni.generate`, no HTTP server):

1. Resolve the MiMo audio tokenizer to a **local directory** (auto-download from Hugging Face if `tokenizer_path` / `MIMO_AUDIO_TOKENIZER_PATH` is a repo ID).
2. Pre-build Omni prompt dicts via vllm-omni's `message_convert.py` (one concatenated WAV + text question per MCQ request).
3. Run one batched `Omni.generate(all_prompts, ...)` per evaluate batch.

**Important:** vLLM-Omni checks `os.path.exists(MIMO_AUDIO_TOKENIZER_PATH)` in worker processes. Exporting a bare HuggingFace repo ID like `XiaomiMiMo/MiMo-Audio-Tokenizer` is **not** enough unless that path already exists on disk. SpeechEQ auto-downloads when you pass a repo ID in `config.yaml` or leave the default; for air-gapped runs, pre-download and point at the local folder:

```bash
# Pre-download (optional — SpeechEQ does this automatically when needed)
pip install huggingface-hub
hf download XiaomiMiMo/MiMo-Audio-Tokenizer --local-dir /root/MiMo-Audio/models/MiMo-Audio-Tokenizer

# Then either edit config.yaml tokenizer_path, or export the local path:
export MIMO_AUDIO_TOKENIZER_PATH=/root/MiMo-Audio/models/MiMo-Audio-Tokenizer
```

```bash
# 1) Install vllm-omni alongside SpeechEQ (in the same env).
cd /root
git clone https://github.com/vllm-project/vllm-omni.git
cd vllm-omni && pip install -e .

# 2) Run evaluate.py with --use-vllm (no separate server process):
python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub \
  --model mimo --model-name XiaomiMiMo/MiMo-Audio-7B-Instruct --use-vllm \
  --prompt-name 001 --token "$HF_TOKEN" \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ

# Optional: point at a vllm-omni clone if message_convert assets aren't found:
python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub \
  --model mimo --model-name XiaomiMiMo/MiMo-Audio-7B-Instruct --use-vllm \
  --vllm-omni-repo /root/vllm-omni \
  --prompt-name 001 --token "$HF_TOKEN" \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ
```

On any vllm-omni failure (missing package, tokenizer download error, `Omni` init crash) `MiMoAudioProvider` transparently falls back to the transformers backend from the symlink step above. Pass `--require-vllm` to disable the fallback and hard-fail instead. Override deploy config with `--vllm-omni-deploy-config` (disables the auto batching patch). Settings are mirrored in the `mimo` block of `config.yaml`.

**Parallel batching:** Upstream `vllm_omni/deploy/mimo_audio.yaml` sets `max_num_seqs: 1`, which serializes inference. SpeechEQ patches deploy config to match `vllm_omni_max_num_seqs` (default **40**) and **chunks** `Omni.generate()` so each call submits at most that many prompts — even when `evaluate.py` prepares 240 requests (80 examples × 3 runs) per example batch. MCQ runs with `output_modalities=["text"]` (no code2wav). Empty outputs are retried once individually. Tune via `models.audio_models.providers.mimo.vllm_omni_max_num_seqs` or `--vllm-omni-max-num-seqs`.

#### Fun-Audio-Chat (clone + `PYTHONPATH` — transformers fallback only)

**Skip this section when using `--use-vllm`.** On the vLLM path, `FunAudioChatProvider` inlines `DEFAULT_S2T_PROMPT`, `AUDIO_TEMPLATE`, and the ChatML template — no `funaudiochat` / `utils` imports. Clone the repo only for the default transformers backend or when vLLM init fails and you want the automatic fallback.

Upstream `README` (see [github.com/FunAudioLLM/Fun-Audio-Chat](https://github.com/FunAudioLLM/Fun-Audio-Chat)) also has no `setup.py` — it expects `export PYTHONPATH=$(pwd)` from inside the repo before running `python examples/infer_s2t.py`. The transformers fallback needs `funaudiochat.register.register_funaudiochat` and `utils.constant.{DEFAULT_S2T_PROMPT, AUDIO_TEMPLATE}`, which sit at the top level of the repo. Two equally good options:

```bash
# 1) Clone and install runtime deps
cd /root
git clone --recurse-submodules https://github.com/FunAudioLLM/Fun-Audio-Chat.git
cd Fun-Audio-Chat
apt install -y ffmpeg
# The upstream README recommends a fresh py3.12 env with torch 2.8 + CUDA 12.8:
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 2) (Optional) Pre-download weights
pip install huggingface-hub
hf download FunAudioLLM/Fun-Audio-Chat-8B          --local-dir /root/Fun-Audio-Chat/pretrained_models/Fun-Audio-Chat-8B
hf download FunAudioLLM/Fun-CosyVoice3-0.5B-2512   --local-dir /root/Fun-Audio-Chat/pretrained_models/Fun-CosyVoice3-0.5B-2512

# 3a) RECOMMENDED — symlink the two packages into SpeechEQ root.
#     SpeechEQ has no top-level `funaudiochat/` or `utils/`, so this is collision-free.
ln -s /root/Fun-Audio-Chat/funaudiochat /root/SpeechEQ/funaudiochat
ln -s /root/Fun-Audio-Chat/utils        /root/SpeechEQ/utils

# 3b) ALTERNATIVE — just export PYTHONPATH every time you run evaluate.py:
#     (works because SpeechEQ has no top-level `utils` package that would clash)
export PYTHONPATH=/root/Fun-Audio-Chat:$PYTHONPATH

# 4) Sanity check (run from /root/SpeechEQ)
python -c "from funaudiochat.register import register_funaudiochat; from utils.constant import DEFAULT_S2T_PROMPT, AUDIO_TEMPLATE; print('ok')"
```

Use option 3a if you want the import to "just work" in IDEs and notebooks; use 3b if you'd rather keep the SpeechEQ root clean and gate Fun-Audio-Chat on an env var.

**Optional: mainline vLLM for batched inference (no repo clone).** vLLM registers `FunAudioChatForConditionalGeneration` with a continuous mel encoder (`FunAudioChatAudioEncoder`) and discrete speech tokenizer — see the [vLLM funaudiochat API docs](https://docs.vllm.ai/en/stable/api/vllm/model_executor/models/funaudiochat/#vllm.model_executor.models.funaudiochat.FunAudioChatAudioEncoder). Passing `--use-vllm` flips `FunAudioChatProvider` to a Qwen-style batched path that does **not** import the Fun-Audio-Chat GitHub repo (same pattern as Kimi vLLM):

1. Pre-build all `LLM.generate({prompt, multi_modal_data})` payloads in parallel (one per MCQ request; audios as `[(np.ndarray, sample_rate), ...]` bound to `<|audio_bos|><|AUDIO|><|audio_eos|>` placeholders).
2. Hop-align and pad waveforms across the batch so `input_features` can stack for the batched `FunAudioChatAudioEncoder` path.
3. Issue one batched `LLM.generate(inputs)` call per evaluate batch (up to 80 examples × 3 runs).

The transformers weights and upstream repo are **not** loaded in that case (saves ~16 GB on an 8B model). On any vLLM init failure the provider falls back to `AutoModelForSeq2SeqLM` — pass `--require-vllm` to hard-fail instead (and clone the repo if you want that fallback to work).

```bash
# Make sure your vLLM has the FunAudioChat architecture registered:
python -c "from vllm.model_executor.models.funaudiochat import FunAudioChatForConditionalGeneration; print('ok')"
# If that import fails, upgrade:  pip install -U 'vllm>=0.11.0'  (or install from main)

python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub \
  --model funaudio --model-name FunAudioLLM/Fun-Audio-Chat-8B --use-vllm \
  --prompt-name 001 --token "$HF_TOKEN" \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ
```

Tunables (mirrored in the `funaudio` block of `config.yaml`): `gpu_memory_utilization`, `max_model_len`, `max_audio_per_prompt`, and the sampling triplet `temperature` / `top_p` / `top_k` (the defaults are greedy — `temperature=0.0`, `top_k=1` — so that the MCQ JSON output is deterministic).

### Example commands per backend

```bash
# OpenAI (optional snapshot: gpt-4o-audio-preview-2025-06-03)
python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub \
  --model openai --model-name gpt-4o-audio-preview \
  --prompt-name 001 --token "$HF_TOKEN" \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ

# Gemini via Portkey
python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub \
  --model gemini --model-name "@YOUR_PORTKEY_VIRTUAL_KEY/gemini-2.5-pro" \
  --prompt-name 001 --token "$HF_TOKEN" \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ

# Qwen (vLLM batched)
python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub \
  --model qwen --model-name Qwen/Qwen2.5-Omni-3B --use-vllm \
  --prompt-name 001 --token "$HF_TOKEN" \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ

# MiMo-Audio - transformers default (after creating the `ln -s ... src/mimo_audio` symlink)
# Hub IDs work out of the box; for local weights, edit config.yaml or pass --model-name <path>.
python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub \
  --model mimo --model-name XiaomiMiMo/MiMo-Audio-7B-Instruct \
  --prompt-name 001 --token "$HF_TOKEN" \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ

# MiMo-Audio - vllm-omni offline backend (pip install -e vllm-omni; no HTTP server)
python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub \
  --model mimo --model-name XiaomiMiMo/MiMo-Audio-7B-Instruct --use-vllm \
  --prompt-name 001 --token "$HF_TOKEN" \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ

# Kimi-Audio (kimia_infer default; add --use-vllm for vLLM >= 0.20.1)
python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub \
  --model kimi --model-name moonshotai/Kimi-Audio-7B-Instruct \
  --prompt-name 001 --token "$HF_TOKEN" \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ

# Fun-Audio-Chat - transformers default
# If you went with option 3b above, prefix the command with `PYTHONPATH=/root/Fun-Audio-Chat:$PYTHONPATH`.
python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub \
  --model funaudio --model-name FunAudioLLM/Fun-Audio-Chat-8B \
  --prompt-name 001 --token "$HF_TOKEN" \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ

# Fun-Audio-Chat - mainline vLLM (batched)
python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub \
  --model funaudio --model-name FunAudioLLM/Fun-Audio-Chat-8B --use-vllm \
  --prompt-name 001 --token "$HF_TOKEN" \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ
```

Throughput notes:
- **Qwen (`--use-vllm`)** and **Fun-Audio-Chat (`--use-vllm`)** both run mainline vLLM with one batched `LLM.generate({prompt, multi_modal_data})` per evaluate batch (up to 80 examples × 3 runs). Fun-Audio-Chat pre-builds payloads in parallel, caches loaded audio arrays across `num_runs`, and hop-pads waveforms so `FunAudioChatAudioEncoder` can batch `input_features`.
- **Kimi (`--use-vllm`)** uses a single batched `LLM.generate([{"prompt", "multi_modal_data"}, ...])` over the whole batch; requires `vllm>=0.20.1` (best-effort fallback to `kimia_infer` otherwise).
- **MiMo (`--use-vllm`)** uses in-process vLLM-Omni `Omni.generate(...)` chunked by `vllm_omni_max_num_seqs` (default 40). A 240-request evaluate batch becomes six generate calls, not one. Text-only MCQ mode skips code2wav; empty outputs are retried once.
- Without `--use-vllm`, MiMo-Audio and Fun-Audio-Chat run sequentially; use `--max-examples` for smoke tests.
- MiMo-Audio concatenates the per-example audio clips (3-5 context + 2 option) with 300 ms of silence between segments before passing them to the model's single-audio API; the textual prompt labels each numbered segment. The vllm-omni offline path uses the same concatenation strategy and passes one WAV path per user turn via `message_convert.py`.

