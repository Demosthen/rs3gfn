#!/bin/bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
source setup/env_mila.sh

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"

if ! command -v nvcc >/dev/null 2>&1; then
    if [ -n "${CUDA_HOME:-}" ] && [ -x "$CUDA_HOME/bin/nvcc" ]; then
        export PATH="$CUDA_HOME/bin:$PATH"
    else
        echo "!! nvcc not on PATH. module load cuda/12.1 or set CUDA_HOME." >&2
        exit 1
    fi
fi

echo "nvcc:  $(nvcc --version | tail -1)"
echo "torch: $(python -c 'import torch; print(torch.__version__, torch.version.cuda)')"
echo "arch:  $TORCH_CUDA_ARCH_LIST"
echo

pip install --no-build-isolation pytorch-fast-transformers

python - <<'PYEOF'
import importlib
for name in ("fast_transformers.causal_product.causal_product_cpu",
             "fast_transformers.causal_product.causal_product_cuda"):
    try:
        importlib.import_module(name)
        print(f"  ok   {name}")
    except Exception as exc:
        print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
PYEOF

echo
echo "== fast_transformers built =="
