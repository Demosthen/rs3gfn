#!/bin/bash
# Optional speedup: build pytorch-fast-transformers so GP-MoLFormer uses its
# CUDA linear-attention kernel instead of the pure-PyTorch fallback.
#
#   bash setup/03_build_fast_transformers.sh
#
# WHAT THIS ACTUALLY SPEEDS UP
#
# GP-MoLFormer's modeling_molformer.py calls
#   from fast_transformers.causal_product import causal_dot_product
# only in the NO-CACHE branch of its attention, i.e. a forward pass over a full
# sequence. During generate(use_cache=True) it takes the incremental branch and
# never touches fast_transformers. So this speeds up the training forward and
# backward passes, NOT sampling. On the measured 4.8 s/step, sampling is ~2.0 s
# and is unaffected; the remaining ~2.8 s is what this targets.
#
# The fallback it replaces materialises a (batch, heads, len, r, d) tensor via
# einsum + cumsum, so the win should come from memory traffic.
#
# NOTES
# - setup.py gates CUDA extensions on `nvcc` being callable, not on
#   torch.cuda.is_available(), so this builds fine on a login node. But DRAC's
#   cudacore module does not put nvcc on PATH, so we add it by hand.
# - TORCH_CUDA_ARCH_LIST=9.0 targets the H100s on Rorqual. Add more arches if
#   you move to another cluster.
# - This is optional. Everything works without it, just slower.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
source setup/env.sh

module load cuda/12.6

# DRAC loads cudacore as a hidden module and leaves nvcc off PATH.
CUDA_HOME="${EBROOTCUDACORE:-}"
if [ -z "$CUDA_HOME" ] || [ ! -x "$CUDA_HOME/bin/nvcc" ]; then
    echo "!! could not locate nvcc via EBROOTCUDACORE; is cuda/12.6 loaded?" >&2
    exit 1
fi
export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"

echo "nvcc:  $(nvcc --version | grep release)"
echo "torch: $(python -c 'import torch; print(torch.__version__, torch.version.cuda)')"

export TORCH_CUDA_ARCH_LIST="9.0"
export MAX_JOBS="${MAX_JOBS:-4}"

echo
echo "== building pytorch-fast-transformers (compiles 8 CUDA extensions, slow)"
pip install --no-build-isolation "pytorch-fast-transformers==0.4.0"

echo
echo "== checking the CUDA kernel is present (not just the CPU one)"
python - <<'PY'
import importlib
ok = True
for name in ("fast_transformers.causal_product.causal_product_cpu",
             "fast_transformers.causal_product.causal_product_cuda"):
    try:
        importlib.import_module(name)
        print(f"  ok      {name}")
    except Exception as exc:
        ok = False
        print(f"  MISSING {name}: {type(exc).__name__}: {exc}")
if not ok:
    raise SystemExit(
        "\n!! The CUDA extension did not build. GP-MoLFormer would then fail on\n"
        "   GPU tensors rather than fall back, so uninstall it:\n"
        "     pip uninstall -y pytorch-fast-transformers"
    )
print("\nBuilt. Verify correctness on a GPU before trusting it:")
print("  sbatch setup/smoke_test.sbatch")
print("Compare log P values against the pre-install numbers in NOTES.md;")
print("they should agree to a few decimal places.")
PY
