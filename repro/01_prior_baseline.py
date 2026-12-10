"""Step 1: reproduce the "Prior" row of the paper's Table 6.

The Prior row is GP-MoLFormer with no post-training at all. It needs no
building blocks and no training, so it is the cheapest way to check that our
sampling and scoring path matches the paper's.

Paper protocol (Appendix B.2): generate 64,000 molecules, randomly subsample
1,000, compute everything on those 1,000. Repeat for 3 seeds.

Note the repo's own evaluate() does NOT subsample -- it scores every generated
molecule. We follow the paper here, not the repo.

What we can check without the Enamine building blocks:

    sEH          0.482 +/- 0.003
    Diversity    0.877 +/- 0.001
    SA           3.035 +/- 0.022
    QED          0.685 +/- 0.007
    Mol. weight  368.98 +/- 2.61

What we cannot check yet (needs the retrosynthesis environment, or
AiZynthFinder): Positive ratio 0.299, Pos. Top100 sEH 0.628, AiZynth 0.730.

Usage:
    source setup/env.sh && python repro/01_prior_baseline.py
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Descriptors
from transformers import AutoModelForCausalLM, AutoTokenizer

RDLogger.DisableLog("rdApp.*")

TOKENIZER = "ibm-research/MoLFormer-XL-both-10pct"
MODEL = "ibm-research/GP-MoLFormer-Uniq"

# Table 6, "Prior" row.
PAPER = {
    "seh": (0.482, 0.003),
    "diversity": (0.877, 0.001),
    "sa": (3.035, 0.022),
    "qed": (0.685, 0.007),
    "mol_weight": (368.98, 2.61),
}


def build_seh_scorer(device):
    """Batched sEH proxy scoring.

    Matches scoring_function.mol2seh: proxy output / 8, NaN -> 0, clipped to
    [1e-4, 100], and 0.0 for molecules RDKit cannot parse. mol2seh scores one
    molecule per forward pass, which is far too slow for 64,000, so this
    batches while keeping the same arithmetic.
    """
    import torch_geometric.data as gd
    from gflownet.models import bengio2021flow

    model = bengio2021flow.load_original_model().to(device).eval()

    def score(mols, batch_size=2048):
        out = np.zeros(len(mols), dtype=np.float64)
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
            chunk = graphs[start:start + batch_size]
            batch = gd.Batch.from_data_list(chunk).to(device)
            with torch.no_grad():
                preds = model(batch).reshape((-1,)).data.cpu() / 8
            preds[preds.isnan()] = 0
            preds = preds.clip(1e-4, 100)
            for j, value in enumerate(preds.tolist()):
                out[index[start + j]] = value
        return out

    return score


def diversity(mols, max_n=1000):
    """Average pairwise Tanimoto distance, the paper's Equation (9)."""
    from rdkit.Chem import AllChem, DataStructs

    mols = [m for m in mols if m is not None][:max_n]
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) for m in mols]
    if len(fps) < 2:
        return float("nan")
    total, count = 0.0, 0
    for i in range(len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])
        total += sum(1.0 - s for s in sims)
        count += len(sims)
    return total / count


def generate(model, tokenizer, n, batch_size, device, max_length):
    smiles = []
    t0 = time.time()
    with torch.no_grad():
        while len(smiles) < n:
            cur = min(batch_size, n - len(smiles))
            seqs = model.generate(
                do_sample=True,
                max_length=max_length,
                num_return_sequences=cur,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
            smiles.extend(tokenizer.batch_decode(seqs, skip_special_tokens=True))
            done = len(smiles)
            rate = done / (time.time() - t0)
            print(f"    {done}/{n}  ({rate:.0f}/s)", flush=True)
    return smiles[:n]


def run_seed(seed, model, tokenizer, seh_score, args, device):
    print(f"\n=== seed {seed} ===", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    smiles = generate(model, tokenizer, args.num_samples, args.batch_size,
                      device, args.max_length)

    # Paper protocol: random subsample of 1,000 from the generated pool.
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(smiles), size=min(args.subsample, len(smiles)),
                      replace=False)
    sample = [smiles[i] for i in pick]

    mols = [Chem.MolFromSmiles(s) for s in sample]
    valid = [m for m in mols if m is not None]
    print(f"  validity {len(valid)}/{len(sample)}", flush=True)

    from gflownet.utils import sascore

    seh = seh_score(mols)
    sa, qed, mw = [], [], []
    for mol in valid:
        try:
            sa.append(sascore.calculateScore(mol))
        except Exception:
            pass
        try:
            qed.append(QED.qed(mol))
        except Exception:
            pass
        mw.append(Descriptors.MolWt(mol))

    return {
        "seed": seed,
        "generated": len(smiles),
        "subsampled": len(sample),
        "validity": len(valid) / len(sample),
        "unique": len({Chem.MolToSmiles(m, isomericSmiles=False) for m in valid}),
        "seh": float(np.mean(seh)),
        "diversity": float(diversity(valid)),
        "sa": float(np.mean(sa)),
        "qed": float(np.mean(qed)),
        "mol_weight": float(np.mean(mw)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num_samples", type=int, default=64000)
    p.add_argument("--subsample", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--max_length", type=int, default=202)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", type=str, default="repro/results/01_prior.json")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise SystemExit("needs a GPU: generation on CPU does not finish")
    print(f"device {device} | {torch.cuda.get_device_name(0)}")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True).to(device).eval()
    seh_score = build_seh_scorer(device)

    rows = [run_seed(s, model, tokenizer, seh_score, args, device)
            for s in args.seeds]

    print("\n" + "=" * 68)
    print(f"{'metric':<14}{'ours':>18}{'paper':>18}{'':>6}")
    print("=" * 68)
    verdicts = {}
    for key, (want, want_sd) in PAPER.items():
        vals = [r[key] for r in rows]
        got, got_sd = float(np.mean(vals)), float(np.std(vals))
        # Call it a match if the means are within 3 combined standard
        # deviations, with a small floor so near-zero spreads do not make the
        # test impossibly strict.
        tol = 3 * max(want_sd + got_sd, abs(want) * 0.02)
        ok = abs(got - want) <= tol
        verdicts[key] = ok
        print(f"{key:<14}{got:>12.3f} ±{got_sd:<5.3f}"
              f"{want:>12.3f} ±{want_sd:<5.3f}  {'OK' if ok else 'MISMATCH'}")
    print("=" * 68)
    print(f"validity {np.mean([r['validity'] for r in rows]):.3f}  "
          f"unique/1000 {np.mean([r['unique'] for r in rows]):.0f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"config": vars(args), "seeds": rows, "paper": PAPER,
         "verdicts": verdicts}, indent=2))
    print(f"\nwrote {out}")

    n_ok = sum(verdicts.values())
    print(f"\n{n_ok}/{len(verdicts)} metrics match the paper.")


if __name__ == "__main__":
    main()
