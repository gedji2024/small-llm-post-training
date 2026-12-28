#!/usr/bin/env bash
# Installs the serving tools in $TOOLS (default .tools): vLLM for CPU (own environment) and llama.cpp (compiled here).
# Needs uv, git, a C++20 compiler and about 5 GB of disk. x86-64 Linux with AVX-512 (required by the vLLM wheel used).
set -euo pipefail
TOOLS=${TOOLS:-.tools}
VLLM=0.36.0
LLAMA=b13758
mkdir -p "$TOOLS"
if [ ! -x "$TOOLS/vllm-env/bin/vllm" ]; then
  uv venv -q --python 3.12 "$TOOLS/vllm-env"
  uv pip install -q --python "$TOOLS/vllm-env/bin/python" --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    "https://github.com/vllm-project/vllm/releases/download/v$VLLM/vllm-$VLLM%2Bcpu-cp311-abi3-manylinux_2_39_x86_64.whl"
fi
export PATH="$PWD/.venv/bin:$PATH"  # cmake and ninja come from requirements.txt
[ -d "$TOOLS/llama.cpp" ] || git clone -q --depth 1 --branch "$LLAMA" https://github.com/ggml-org/llama.cpp "$TOOLS/llama.cpp"
cmake -S "$TOOLS/llama.cpp" -B "$TOOLS/llama.cpp/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF >/dev/null
ninja -C "$TOOLS/llama.cpp/build" llama-server llama-quantize | tail -1
cmake -S loadgen -B loadgen/build -G Ninja >/dev/null
ninja -C loadgen/build | tail -1
ctest --test-dir loadgen/build --output-on-failure | tail -3
