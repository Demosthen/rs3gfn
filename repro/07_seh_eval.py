"""Step 2 evaluation: the paper's sEH protocol, applied to a trained checkpoint.

The repo's own final evaluation does not match the paper:

  paper (Appendix B.2)  generate 64,000, randomly subsample 1,000, report on
                        those 1,000
  repo (train.py:630)   generate 6,400, report on all of them

Picking the best 100 out of 6,400 beats picking out of 1,000, so the repo's
Pos. Top100 reads too high. This script implements the paper's version so the
numbers are comparable.

Reported, matching Table 1 / Table 6:
  Positive        fraction with a synthesis route
  Pos. Top100 sEH mean sEH of the 100 best unique synthesizable molecules
  sEH             mean sEH over the subsample
  Diversity       mean pairwise Tanimoto distance
  SA, QED, Mol. weight

Usage:
    python repro/07_seh_eval.py --checkpoint outputs/RUN/SEH/RUN-seed0_model.pt
    python repro/07_seh_eval.py --glob 'outputs/seh-*/SEH/*_model.pt'
"""

import argparse
import glob as globmod
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, AllChem, DataStructs, Descriptors
from transformers import AutoModelForCausalLM, AutoTokenizer

RDLogger.DisableLog("rdApp.*")

TOKENIZER = "ibm-research/MoLFormer-XL-both-10pct"
MODEL = "ibm-research/GP-MoLFormer-Uniq"

# Table 1 / Table 6, for reference when printing.
PAPER = {
    "s3gfn": {"positive": 0.945, "pos_top100_seh": 1.043, "seh": 1.009,
              "diversity": 0.764, "sa": 2.364, "qed": 0.696},
    "reward_shaping": {"positive": 0.987, "pos_top100_seh": 1.040,
                       "seh": 1.003, "diversity": 0.765},
    "prior": {"positive": 0.299, "pos_top100_seh": 0.628, "seh": 0.482,
              "diversity": 0.877, "sa": 3.035, "qed": 0.685},
}


def diversity(mols):
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) for m in mols]
    if len(fps) < 2:
        return float("nan")
    total, count = 0.0, 0
    for i in range(len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])
        total += sum(1.0 - s for s in sims)
        count += len(sims)
    return total / count


def seh_scores(mols, device, batch_size=2048):
    """Batched sEH proxy, same arithmetic as scoring_function.mol2seh."""
    import torch_geometric.data as gd
    from gflownet.models import bengio2021flow

    model = bengio2021flow.load_original_model().to(device).eval()
    out = np.zeros(len(mols))
    graphs, index = [], []
    for i, mol in enumerate(mols):
        if mol is None:
            continue
        try:
            graphs.append(bengio2021flow.mol2graph(mol))
            index.append(i)
        except Exception:
            pass
    for start in range(0, len(graphs), batch_size):
        batch = gd.Batch.from_data_list(graphs[start:start + batch_size]).to(device)
        with torch.no_grad():
            preds = model(batch).reshape((-1,)).data.cpu() / 8
        preds[preds.isnan()] = 0
        for j, v in enumerate(preds.clip(1e-4, 100).tolist()):
            out[index[start + j]] = v
    del model
    torch.cuda.empty_cache()
    return out


def evaluate_checkpoint(path, args, device, tokenizer, evaluator):
    print(f"\n{'='*70}\n{path}\n{'='*70}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True).to(device)
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    print(f"loaded step {state.get('step', '?')}")

    seed = int(re.search(r"seed(\d+)", str(path)).group(1)) \
        if re.search(r"seed(\d+)", str(path)) else 0
    torch.manual_seed(seed + 10_000)  # not the training seed
    np.random.seed(seed + 10_000)

    print(f"generating {args.num_samples}...", flush=True)
    t0 = time.time()
    smiles = []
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
    smiles = smiles[:args.num_samples]
    print(f"  {len(smiles)} in {time.time()-t0:.0f}s")
    del model
    torch.cuda.empty_cache()

    # The paper's subsample step.
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(smiles), size=min(args.subsample, len(smiles)),
                      replace=False)
    sample = [smiles[i] for i in pick]

    mols = [Chem.MolFromSmiles(s) for s in sample]
    valid_idx = [i for i, m in enumerate(mols) if m is not None]
    valid = [mols[i] for i in valid_idx]

    seh = seh_scores(mols, device)
    print(f"  scoring synthesizability of {len(sample)}...", flush=True)
    synth = np.array(evaluator.score_batch(sample))

    from gflownet.utils import sascore

    # Pos. Top100: best 100 unique synthesizable, by sEH.
    seen, uniq = set(), []
    for i in valid_idx:
        canon = Chem.MolToSmiles(mols[i], isomericSmiles=False)
        if canon not in seen:
            seen.add(canon)
            uniq.append(i)
    pos_uniq = [i for i in uniq if synth[i] > 0]
    pos_sorted = sorted(pos_uniq, key=lambda i: -seh[i])[:100]
    pos_top100 = float(np.mean([seh[i] for i in pos_sorted])) if pos_sorted else float("nan")

    sa, qed, mw = [], [], []
    for m in valid:
        try:
            sa.append(sascore.calculateScore(m))
        except Exception:
            pass
        try:
            qed.append(QED.qed(m))
        except Exception:
            pass
        mw.append(Descriptors.MolWt(m))

    return {
        "checkpoint": str(path),
        "seed": seed,
        "generated": len(smiles),
        "subsampled": len(sample),
        "validity": len(valid) / len(sample),
        "unique": len(uniq),
        "positive": float(np.mean(synth)),
        "pos_top100_seh": pos_top100,
        "n_positive_unique": len(pos_uniq),
        "seh": float(np.mean(seh)),
        "diversity": float(diversity(valid)),
        "sa": float(np.mean(sa)),
        "qed": float(np.mean(qed)),
        "mol_weight": float(np.mean(mw)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, nargs="*", default=[])
    p.add_argument("--glob", type=str, default=None)
    p.add_argument("--num_samples", type=int, default=64000)
    p.add_argument("--subsample", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=500)
    p.add_argument("--max_length", type=int, default=202)
    p.add_argument("--retro_env", type=str, default="stock_hb")
    p.add_argument("--retro_steps", type=int, default=3)
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--out", type=str, default="repro/results/07_seh_eval.json")
    args = p.parse_args()

    paths = list(args.checkpoint)
    if args.glob:
        paths += sorted(globmod.glob(args.glob))
    paths = [Path(x) for x in paths]
    if not paths:
        raise SystemExit("no checkpoints given (--checkpoint or --glob)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise SystemExit("needs a GPU")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)

    from s3gfn.synthesizability import SynthesizabilityEvaluator
    evaluator = SynthesizabilityEvaluator(
        use_retrosynthesis=True, env=args.retro_env,
        max_steps=args.retro_steps, num_workers=args.num_workers)

    rows = [evaluate_checkpoint(path, args, device, tokenizer, evaluator)
            for path in paths]

    # Group by training mode, inferred from the path.
    groups = {}
    for row in rows:
        name = Path(row["checkpoint"]).name
        mode = ("s3gfn" if "s3gfn" in name else
                "reward_shaping" if "reward_shaping" in name else
                "rtb" if "rtb" in name else "unknown")
        groups.setdefault(mode, []).append(row)

    print(f"\n\n{'='*78}\nSUMMARY (env={args.retro_env})\n{'='*78}")
    for mode, group in sorted(groups.items()):
        print(f"\n--- {mode}  ({len(group)} seed(s)) ---")
        ref = PAPER.get(mode, {})
        for key in ("positive", "pos_top100_seh", "seh", "diversity", "sa", "qed"):
            vals = [r[key] for r in group if not np.isnan(r[key])]
            if not vals:
                continue
            line = f"  {key:<16}{np.mean(vals):>8.3f} ±{np.std(vals):<6.3f}"
            if key in ref:
                line += f"   paper {ref[key]:.3f}"
            print(line)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"config": vars(args), "runs": rows, "paper": PAPER}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
