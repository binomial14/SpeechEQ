#!/bin/bash

set -e  # Exit on any error

# Create conda environment if it doesn't exist
if ! conda env list | grep -q "^speecheq "; then
    conda create -n speecheq python=3.12 -y
else
    echo "Conda environment 'speecheq' already exists, skipping creation..."
fi

CONDA_EXEC="conda run -n speecheq"

# Install requirements.txt first
$CONDA_EXEC pip install -r requirements.txt

# Install torch packages (requirements.txt has them, but install explicitly to ensure compatibility)
$CONDA_EXEC pip install torch torchvision torchaudio

# Install transformers (requirements.txt already has it, but ensure correct version)
$CONDA_EXEC pip install transformers==4.52.3

# Install qwen packages
$CONDA_EXEC pip install qwen-omni-utils[decord] -U
$CONDA_EXEC pip install -U qwen-tts

# Install vllm
$CONDA_EXEC uv pip install vllm==0.14.0 --torch-backend=auto

# Install flash-attn (may fail on some systems, but continue)
$CONDA_EXEC pip install flash-attn --no-build-isolation || echo "Warning: flash-attn installation failed, continuing..."

# vllm-omni from repo
if [ ! -d "vllm-omni" ]; then
    git clone https://github.com/vllm-project/vllm-omni.git
fi
cd vllm-omni
$CONDA_EXEC uv pip install -e .
cd ..

# sox
sudo apt-get install -y sox || echo "Warning: sox installation failed, continuing..."

# for jupyter notebook
conda install -n base nb_conda_kernels -y
conda install -n speecheq ipykernel -y

# wandb
$CONDA_EXEC pip install wandb

echo "Setup completed successfully!"

