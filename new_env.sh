set -e  # Exit on any error

# Create conda environment if it doesn't exist
if ! conda env list | grep -q "^speecheq "; then
    conda create -n speecheq python=3.12 -y
else
    echo "Conda environment 'speecheq' already exists, skipping creation..."
fi

CONDA_EXEC="conda run -n speecheq"

$CONDA_EXEC uv pip install 'vllm>=0.21.0' --torch-backend=auto
$CONDA_EXEC pip install datasets
$CONDA_EXEC pip install soundfile
# Prebuilt FA2 for torch 2.11 + cu130 + py3.12
$CONDA_EXEC pip install 'https://github.com/alkemiik-coder/FlashAttention-2.8.3-Custom-Linux-Wheels/releases/download/FA.2.8.3-custom-linux-wheels-x86_64/flash_attn-2.8.3%2Bcu130torch2.11cxx11abiTRUEfullsm80sm90sm100sm120nvcc130-cp312-cp312-linux_x86_64.whl'
