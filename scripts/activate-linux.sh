# Source this file in Bash to use the Linux environment and its CUDA libraries.
music_search_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.local/bin:$PATH"
source "$music_search_root/.venv/bin/activate" || return 1
export CUDA_HOME="${CUDA_HOME:-$HOME/.local/opt/cuda-12.8.1}"
export ONNXRUNTIME_ROOT="${ONNXRUNTIME_ROOT:-$HOME/.local/opt/onnxruntime-linux-x64-gpu-1.22.0}"
if [[ -x "$CUDA_HOME/bin/nvcc" ]]; then
    export CUDA_PATH="$CUDA_HOME"
    export PATH="$CUDA_HOME/bin:$PATH"
fi
for music_search_lib in "$CUDA_HOME/lib64" "$ONNXRUNTIME_ROOT/lib" \
        "$VIRTUAL_ENV"/lib/python3.11/site-packages/nvidia/*/lib; do
    if [[ -d "$music_search_lib" ]]; then
        export LD_LIBRARY_PATH="$music_search_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
unset music_search_root music_search_lib
