"""Measure the retrosynthesis check: how slow is it, and how often does it pass?

Two things we still do not know, and both gate everything else:

1. **Cost.** The retrosynthesis check runs on every sampled molecule, every
   training step. It is CPU-bound while the rest of the step is GPU-bound, so
   it could easily dominate. All our timings so far had it switched off.

2. **How much ZINCFrag differs from Enamine Stock.** The paper reports a prior
   positive ratio of 0.299 using Enamine Stock. Running the same measurement on
   ZINCFrag tells us how far the public substitute shifts the baseline, which
   is exactly what we need in order to read any later comparison honestly.

Both come from one run: sample from GP-MoLFormer, then score.

Usage:
    source setup/env.sh && python repro/03_retro_cost.py --num_samples 2000
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from transformers import AutoModelForCausalLM, AutoTokenizer

RDLogger.DisableLog("rdApp.*")

TOKENIZER = "ibm-research/MoLFormer-XL-both-10pct"
MODEL = "ibm-research/GP-MoLFormer-Uniq"

# Paper Table 6, "Prior" row, measured on Enamine Stock.
PAPER_PRIOR_POSITIVE = 0.299


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num_samples", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=500)
    p.add_argument("--max_length", type=int, default=202)
    p.add_argument("--env", type=str, default="zincfrag_hb")
    p.add_argument("--max_steps", type=int, default=3, help="paper uses 3")
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="repro/results/03_retro_cost.json")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise SystemExit("needs a GPU to sample")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"env={args.env}  max_steps={args.max_steps}  workers={args.num_workers}")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True).to(device).eval()

    print("\nsampling...")
    smiles = []
    t0 = time.time()
    with torch.no_grad():
        while len(smiles) < args.num_samples:
            cur = min(args.batch_size, args.num_samples - len(smiles))
            seqs = model.generate(
                do_sample=True, max_length=args.max_length,
                num_return_sequences=cur,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id, use_cache=True,
            )
            smiles.extend(tokenizer.batch_decode(seqs, skip_special_tokens=True))
    t_sample = time.time() - t0
    smiles = smiles[:args.num_samples]
    print(f"  {len(smiles)} molecules in {t_sample:.1f}s "
          f"({len(smiles)/t_sample:.0f}/s)")

    valid = [s for s in smiles if Chem.MolFromSmiles(s) is not None]
    print(f"  valid {len(valid)}/{len(smiles)}")

    # Free the GPU before the CPU-bound part so the two costs do not overlap.
    del model
    torch.cuda.empty_cache()

    from s3gfn.synthesizability import SynthesizabilityEvaluator

    print("\nbuilding the retrosynthesis evaluator (loads 175k blocks)...")
    t0 = time.time()
    evaluator = SynthesizabilityEvaluator(
        use_retrosynthesis=True, env=args.env,
        max_steps=args.max_steps, num_workers=args.num_workers,
    )
    t_setup = time.time() - t0
    print(f"  ready in {t_setup:.1f}s")

    print("\nscoring (this is the part that was never measured)...")
    t0 = time.time()
    scores = evaluator.score_batch(valid)
    t_retro = time.time() - t0

    positive = float(np.mean(scores))
    per_mol = t_retro / max(len(valid), 1)

    print(f"\n  {len(valid)} molecules in {t_retro:.1f}s")
    print(f"  {per_mol*1000:.1f} ms per molecule, {1/per_mol:.1f}/s")
    print(f"  positive ratio {positive:.3f}")

    # What this does to a training step. The paper's batch is 64.
    retro_per_step = 64 * per_mol
    print("\n--- projected cost ---")
    print(f"  retrosynthesis for a batch of 64: {retro_per_step:.1f}s")
    print(f"  measured step without it:          4.8s")
    print(f"  so a step becomes roughly:         {4.8 + retro_per_step:.1f}s")
    print(f"  5000 steps:                        "
          f"{5000*(4.8+retro_per_step)/3600:.1f}h  "
          f"(was 6.7h without retrosynthesis)")
    print("  caching helps: repeated molecules are free, so the real figure")
    print("  sits below this.")

    print("\n--- ZINCFrag vs the paper's Enamine Stock ---")
    print(f"  prior positive ratio, ours (ZINCFrag):     {positive:.3f}")
    print(f"  prior positive ratio, paper (Enamine):     {PAPER_PRIOR_POSITIVE:.3f}")
    if positive < PAPER_PRIOR_POSITIVE * 0.6:
        print("  ZINCFrag is substantially stricter. Absolute positive ratios")
        print("  will read low against the paper; comparisons stay valid.")
    elif positive > PAPER_PRIOR_POSITIVE * 1.4:
        print("  ZINCFrag is substantially more permissive.")
    else:
        print("  Close enough that absolute numbers are roughly comparable.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "config": vars(args),
        "n_sampled": len(smiles), "n_valid": len(valid),
        "sample_rate_per_s": len(smiles) / t_sample,
        "evaluator_setup_s": t_setup,
        "retro_total_s": t_retro,
        "retro_ms_per_molecule": per_mol * 1000,
        "positive_ratio": positive,
        "paper_prior_positive_enamine": PAPER_PRIOR_POSITIVE,
    }, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
