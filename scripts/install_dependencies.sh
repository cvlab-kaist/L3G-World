#!/usr/bin/env bash
# Activate the desired Conda environment or uv venv before invoking this script.
set -euo pipefail
release_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${PYTHON:-python}
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 10), "Use Python 3.10"'
CUDA_HOME=${CUDA_HOME:-${CUDA_PATH:-}}
if [ -z "${CUDA_HOME:-}" ]; then
    nvcc_bin=$(command -v nvcc || true)
    if [ -n "$nvcc_bin" ]; then
        CUDA_HOME=$("$python_bin" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve().parents[1])' "$nvcc_bin")
    elif [ -x /usr/local/cuda/bin/nvcc ]; then
        CUDA_HOME=/usr/local/cuda
    else
        printf '%s\n' 'CUDA compiler not found. Install the CUDA 12.8 developer toolkit or set CUDA_HOME to its location.' >&2
        exit 1
    fi
fi
export CUDA_HOME
"$CUDA_HOME/bin/nvcc" --version
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS=${MAX_JOBS:-4}
# Both setup methods install the same wheels and extensions.
install() {
    if [ "${L3G_INSTALLER:-pip}" = uv ]; then
        uv pip install --python "$python_bin" "$@"
    else
        "$python_bin" -m pip install "$@"
    fi
}
install 'torch==2.7.0' 'torchvision==0.22.0' --index-url https://download.pytorch.org/whl/cu128
install -r "$release_root/requirements/inference.txt"
install --no-deps --extra-index-url https://nvidia-cosmos.github.io/cosmos-dependencies/v1.2.0/cu128_torch27/simple \
    'xformers==0.0.30' 'flash-attn==2.7.3+cu128.torch27' \
    'transformer-engine==2.2+cu128.torch27' 'natten==0.21.0+cu128.torch27'
install --no-build-isolation --no-deps \
    'gsplat @ git+https://github.com/JoannaCCJH/gsplat.git@5791713f43935a9093c61b21febe8c98b84607d9' \
    'pyequilib @ git+https://github.com/chengzhag/UCPE.git@d992f1807803ba99331e807e8f018ed552886afd#subdirectory=thirdparty/equilib'
install --no-deps -e "$release_root"
cd "$release_root"
"$python_bin" scripts/check_environment.py
