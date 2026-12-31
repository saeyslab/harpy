#!/usr/bin/env bash
# Download VirTues, its MIT-licensed weights and the packages it needs into a folder outside the repository.
# Usage: scripts/deep_features/setup.sh WORK_DIR
set -euo pipefail

work=${1:?"usage: $0 WORK_DIR"}
python="$(cd "$(dirname "$0")/../.." && pwd)/.venv/bin/python"
commit=d2c25e1c1ea7184f98802c5cfe19f0afe53a2c7e
mkdir -p "$work"

if [ ! -d "$work/virtues" ]; then
    git init -q "$work/virtues"
    git -C "$work/virtues" fetch -q --depth 1 https://github.com/bunnelab/virtues.git "$commit"
    git -C "$work/virtues" checkout -q FETCH_HEAD
fi
if [ ! -f "$work/model.safetensors" ]; then
    curl -sSfL https://huggingface.co/bunnelab/virtues/resolve/main/virtues-sp31/model.safetensors -o "$work/model.part"
    mv "$work/model.part" "$work/model.safetensors"
fi
# into a folder of their own: .venv stays as it is
packages=(einops omegaconf antlr4-python3-runtime==4.9.3 safetensors)
if [ ! -d "$work/packages" ]; then
    if command -v uv > /dev/null; then
        uv pip install -q --python "$python" --target "$work/packages" --no-deps "${packages[@]}"
    else
        "$python" -m pip install -q --target "$work/packages" --no-deps "${packages[@]}"
    fi
fi
echo "Ready: $work"
