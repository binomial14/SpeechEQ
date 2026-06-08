python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub --token $HF_TOKEN --model qwen --model-name Qwen/Qwen3-Omni-30B-A3B-Instruct --use-vllm --evaluator persona --identity-preset adaptive_agent --prompt-name 001
python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub --token $HF_TOKEN --model qwen --model-name Qwen/Qwen3-Omni-30B-A3B-Instruct --use-vllm --evaluator persona --identity-preset deficit_stress_management --prompt-name 001

# MiMo-Audio (XiaomiMiMo) - transformers via MimoAudio class; concatenates per-example
# context+option audios with 300ms silence and feeds them through audio_understanding_sft.
python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub --token $HF_TOKEN \
  --model mimo --model-name XiaomiMiMo/MiMo-Audio-7B-Instruct --prompt-name 001 \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ

# MiMo-Audio (vllm-omni offline). In-process Omni.generate() batching; requires
# vllm-omni installed (pip install -e from https://github.com/vllm-project/vllm-omni).
# Optional --vllm-omni-repo if message_convert is not found via the installed package.
python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub --token $HF_TOKEN \
  --model mimo --model-name XiaomiMiMo/MiMo-Audio-7B-Instruct --use-vllm \
  --prompt-name 001 \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ

# Kimi-Audio (MoonshotAI) - kimia_infer default. Add --use-vllm to try the vLLM path
# (requires vllm >= 0.20.1 for the dedicated KimiAudioTokenizer; falls back to
# kimia_infer on failure unless --require-vllm).
python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub --token $HF_TOKEN \
  --model kimi --model-name moonshotai/Kimi-Audio-7B-Instruct --prompt-name 001 \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ

# Fun-Audio-Chat (FunAudioLLM / Alibaba) - HF AutoModelForSeq2SeqLM. Multi-audio is supported
# natively via AUDIO_TEMPLATE repetition + audio=[arr,...] to the processor.
python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub --token $HF_TOKEN \
  --model funaudio --model-name FunAudioLLM/Fun-Audio-Chat-8B --prompt-name 001 \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ

# Fun-Audio-Chat (mainline vLLM batched). Requires a vLLM build that registers
# FunAudioChatForConditionalGeneration (upstream PR territory; in vllm>=0.11.x main).
# Best-effort: falls back to transformers on init failure unless --require-vllm.
python evaluate.py --dataset-path SpeechEQ/SpeechEQ --from-hub --token $HF_TOKEN \
  --model funaudio --model-name FunAudioLLM/Fun-Audio-Chat-8B --use-vllm --prompt-name 001 \
  --output-dir ./evaluation_results/prompt_001/SpeechEQ