"""Check that GP-MoLFormer works on the installed transformers version.

The model ships its own modeling code via trust_remote_code, written against
transformers 4.32 (see transformers_version in its config.json). It vendors
prepare_inputs_for_generation and _reorder_cache, which are exactly the APIs
that moved in later releases -- so generate() is the thing most likely to break,
and it is also the thing S3-GFN calls every training step.

Run on a GPU node:
    source setup/env.sh && python setup/verify_model.py
"""

import time

import torch
from rdkit import Chem, RDLogger
from transformers import AutoModelForCausalLM, AutoTokenizer

RDLogger.DisableLog("rdApp.*")

TOKENIZER = "ibm-research/MoLFormer-XL-both-10pct"
MODEL = "ibm-research/GP-MoLFormer-Uniq"


def main():
    import transformers

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"transformers {transformers.__version__} | torch {torch.__version__} | {device}")
    if device == "cpu":
        print("!! no GPU: generate() falls back to a slow attention path and may crawl")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True).to(device)
    model.eval()
    print(f"loaded {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")
    print(f"pad={tokenizer.pad_token_id} eos={tokenizer.eos_token_id} bos={tokenizer.bos_token_id}")

    # ---- 1. unconditional sampling, the way train.py does it -----------------
    print("\n[1] generate()")
    n = 64
    t0 = time.time()
    with torch.no_grad():
        seqs = model.generate(
            do_sample=True,
            max_length=140,
            num_return_sequences=n,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    dt = time.time() - t0
    smiles = tokenizer.batch_decode(seqs, skip_special_tokens=True)

    mols = [Chem.MolFromSmiles(s) for s in smiles]
    valid = [s for s, m in zip(smiles, mols) if m is not None]
    print(f"    {n} samples in {dt:.1f}s ({n / dt:.1f}/s), shape {tuple(seqs.shape)}")
    print(f"    validity {len(valid)}/{n} = {len(valid) / n:.1%}")
    print(f"    unique   {len(set(valid))}/{len(valid)}")
    for s in valid[:5]:
        print(f"      {s}")
    if not valid:
        raise SystemExit("!! no valid SMILES: generation is broken on this version")

    # ---- 2. log-probs, the way the TB loss does it --------------------------
    print("\n[2] log P(x) on the sampled batch")
    ids = seqs
    with torch.no_grad():
        logits = model(
            input_ids=ids[:, :-1],
            attention_mask=(ids[:, :-1] != tokenizer.pad_token_id).long(),
            labels=ids[:, 1:],
        ).logits
    log_probs = torch.log_softmax(logits, dim=-1)
    token_lp = torch.gather(log_probs, 2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    token_lp = token_lp * (ids[:, 1:] != tokenizer.pad_token_id)
    seq_lp = token_lp.sum(dim=1)
    print(f"    log P: mean {seq_lp.mean():.2f}, min {seq_lp.min():.2f}, max {seq_lp.max():.2f}")
    if not torch.isfinite(seq_lp).all():
        raise SystemExit("!! non-finite log-probs")

    # ---- 3. round-trip, which is what train.py:404 actually relies on -------
    # train.py throws the sampled ids away, canonicalizes the SMILES and
    # re-tokenizes, then computes the loss on that. Worth seeing how much the
    # two differ: this is the step that cannot exist for a reasoning LLM.
    print("\n[3] sampled ids vs re-encoded canonical SMILES")
    canon = [Chem.MolToSmiles(m, isomericSmiles=False) for m in mols if m is not None]
    re_ids = tokenizer.batch_encode_plus(
        canon, add_special_tokens=True, padding=True, return_tensors="pt"
    )["input_ids"].to(device)
    with torch.no_grad():
        re_logits = model(
            input_ids=re_ids[:, :-1],
            attention_mask=(re_ids[:, :-1] != tokenizer.pad_token_id).long(),
            labels=re_ids[:, 1:],
        ).logits
    re_lp = torch.log_softmax(re_logits, dim=-1)
    re_token_lp = torch.gather(re_lp, 2, re_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    re_token_lp = re_token_lp * (re_ids[:, 1:] != tokenizer.pad_token_id)
    re_seq_lp = re_token_lp.sum(dim=1)
    print(f"    canonical log P: mean {re_seq_lp.mean():.2f}")
    print(f"    mean |difference| vs sampled: "
          f"{(re_seq_lp.mean() - seq_lp.mean()).abs():.2f} nats")

    print("\nOK: load, generate and log-prob all work on this stack.")


if __name__ == "__main__":
    main()
