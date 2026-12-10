"""Check that the fast_transformers CUDA kernel agrees with the fallback.

GP-MoLFormer uses fast_transformers.causal_product.causal_dot_product when it
is importable and a pure-PyTorch einsum+cumsum otherwise. Both are supposed to
compute the same thing, but one is a hand-written CUDA kernel and the other is
not, so this measures the actual difference on identical inputs.

This matters because log P feeds straight into the RTB loss. A systematic shift
would change training, not just speed.

The fallback is forced by poisoning sys.modules so the import raises
ImportError, which is exactly the branch the model already handles.

Run on a GPU node:
    source setup/env.sh && python setup/verify_fast_transformers.py
"""

import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TOKENIZER = "ibm-research/MoLFormer-XL-both-10pct"
MODEL = "ibm-research/GP-MoLFormer-Uniq"

SMILES = [
    "CCO",
    "c1ccccc1O",
    "CC(=O)Nc1ccc(O)cc1",
    "O=C(NCC1CCN(C(=O)Cn2cc(Cl)cn2)C1c1cccnc1)c1cccc2ccccc12",
    "COc1cc(NCc2c[nH]c3ncccc23)cc(OC)c1",
    "O=C(CNC(=O)c1ccc2c(c1)CCC2)Nc1ccc2c3c(cccc13)CC2",
]


def seq_logprobs(model, tokenizer, ids):
    """log P(x) exactly as train.py computes it."""
    with torch.no_grad():
        logits = model(
            input_ids=ids[:, :-1],
            attention_mask=(ids[:, :-1] != tokenizer.pad_token_id).long(),
            labels=ids[:, 1:],
        ).logits
    log_probs = torch.log_softmax(logits, dim=-1)
    token_lp = torch.gather(log_probs, 2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    token_lp = token_lp * (ids[:, 1:] != tokenizer.pad_token_id)
    return token_lp.sum(dim=1)


def block_fast_transformers():
    """Make `from fast_transformers.causal_product import ...` raise."""
    for name in list(sys.modules):
        if name.startswith("fast_transformers"):
            del sys.modules[name]
    sys.modules["fast_transformers"] = None
    sys.modules["fast_transformers.causal_product"] = None


def unblock_fast_transformers():
    for name in ("fast_transformers", "fast_transformers.causal_product"):
        if sys.modules.get(name, "missing") is None:
            del sys.modules[name]


def main():
    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU: the CUDA kernel cannot run on CPU")

    try:
        import fast_transformers.causal_product  # noqa: F401
        print("fast_transformers is importable")
    except ImportError as exc:
        raise SystemExit(f"fast_transformers not installed: {exc}")

    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True).to(device).eval()

    ids = tokenizer.batch_encode_plus(
        SMILES, add_special_tokens=True, padding=True, return_tensors="pt"
    )["input_ids"].to(device)
    print(f"batch {tuple(ids.shape)}\n")

    # --- with the CUDA kernel ---
    unblock_fast_transformers()
    torch.cuda.synchronize()
    t0 = time.time()
    fast = seq_logprobs(model, tokenizer, ids)
    torch.cuda.synchronize()
    t_fast = time.time() - t0

    # --- forced fallback ---
    block_fast_transformers()
    torch.cuda.synchronize()
    t0 = time.time()
    slow = seq_logprobs(model, tokenizer, ids)
    torch.cuda.synchronize()
    t_slow = time.time() - t0
    unblock_fast_transformers()

    diff = (fast - slow).abs()
    print(f"{'SMILES':<56}{'kernel':>11}{'fallback':>11}{'diff':>9}")
    for smi, f, s in zip(SMILES, fast.tolist(), slow.tolist()):
        label = smi if len(smi) <= 54 else smi[:51] + "..."
        print(f"{label:<56}{f:>11.4f}{s:>11.4f}{abs(f - s):>9.5f}")

    print(f"\nmax |difference|  {diff.max().item():.6f} nats")
    print(f"mean |difference| {diff.mean().item():.6f} nats")
    print(f"\none forward pass: kernel {t_fast*1000:.1f} ms, "
          f"fallback {t_slow*1000:.1f} ms")

    # log P values here are around -20, so 0.01 nats is ~0.05% -- well below
    # anything that would move training.
    if diff.max().item() > 0.01:
        print("\nMISMATCH: the kernel disagrees with the fallback.")
        print("Do not use it. Remove with:")
        print("  pip uninstall -y pytorch-fast-transformers")
        raise SystemExit(1)

    print("\nOK: kernel and fallback agree. Safe to keep installed.")


if __name__ == "__main__":
    main()
