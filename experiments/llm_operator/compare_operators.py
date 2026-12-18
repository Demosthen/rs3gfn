"""ChemDFM-R as a buffer operator, against S3-GFN's genetic baseline (table 4).

    python experiments/llm_operator/compare_operators.py --task repair
"""

import argparse
import csv
import json
import sys
import time
from glob import glob
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from s3gfn.chemdfm import SYSTEM, SYSTEM_TERSE, ChemDFM, canonical  # noqa: E402
from s3gfn.replay_buffer import ecfp4  # noqa: E402
from s3gfn.scoring_function import mol2seh  # noqa: E402
from s3gfn.synthesizability import SynthesizabilityEvaluator  # noqa: E402


REPAIR = """The molecule below FAILED a retrosynthesis check: no route to it \
was found in three steps from a catalogue of purchasable building blocks.

Molecule: {x}
Synthetic accessibility score: {sa:.2f} (1 = easy, 10 = hard)

Edit it as little as possible so that it CAN be made in three steps from \
purchasable building blocks. Keep the overall size, shape and functional \
character as close to the original as you can -- change a substituent, swap a \
ring, simplify an awkward linkage. Do not design a different molecule.

Reason about what makes the current structure hard to build, then give ONLY \
the SMILES string of your edited molecule inside the answer tags."""

BREAK = """The molecule below CAN be made in three steps from a catalogue of \
purchasable building blocks.

Molecule: {x}
Synthetic accessibility score: {sa:.2f} (1 = easy, 10 = hard)

Edit it as little as possible so that it can NO LONGER be made in three steps \
from purchasable building blocks. Keep the overall size, shape and functional \
character as close to the original as you can -- the result should look like \
a molecule a generative model would plausibly propose, not an absurd one. \
Change a substituent, swap a ring, alter one linkage.

Reason about what makes a structure hard to build, then give ONLY the SMILES \
string of your edited molecule inside the answer tags."""

CROSSOVER = """You are designing a molecule for a medicinal chemistry \
program. Both molecules below can be synthesised in at most three steps from \
a catalogue of purchasable building blocks.

Molecule A: {a}
Molecule B: {b}

Combine them into ONE new molecule that keeps the useful parts of both and, \
crucially, can STILL be made in at most three steps from purchasable building \
blocks. Favour bonds that standard reactions form easily: amide couplings, \
sulfonamides, reductive aminations, Suzuki couplings, ether and urea \
formation.

Reason about which fragments can be joined by a real reaction, then give ONLY \
the SMILES string of your new molecule inside the answer tags."""

# The settings table 4 was measured with.
TASKS = {
    "repair":    dict(prompt=REPAIR, parents_positive=False, want=True,
                      tokens=1024, system=SYSTEM),
    "break":     dict(prompt=BREAK, parents_positive=True, want=False,
                      tokens=1024, system=SYSTEM),
    "crossover": dict(prompt=CROSSOVER, parents_positive=True, want=True,
                      tokens=512, system=SYSTEM_TERSE),
}


def read_runs(csv_glob):
    """(smiles, reward, positive) from finished runs."""
    rows = []
    for path in sorted(glob(csv_glob)):
        with open(path) as fh:
            for row in csv.DictReader(fh):
                try:
                    rows.append((row["smiles"], float(row["reward"]),
                                 float(row["synthesizability"]) > 0.5))
                except (KeyError, ValueError):
                    continue
    return rows


def parent_pool(rows, want_positive, synth, n):
    """Top-reward parents of one class, re-checked by the strict checker.

    The flag in the CSV came from the old cache: about 45% of the negatives
    turn out to be makeable. Positives are fine.
    """
    cand = sorted([(s, r) for s, r, pos in rows if pos == want_positive],
                  key=lambda t: -t[1])[:max(4 * n, 256)]
    scores = synth.score_batch([s for s, _ in cand])
    keep = [s for (s, _), y in zip(cand, scores) if (y > 0.5) == want_positive]
    print(f"pool: {len(keep)}/{len(cand)} parents confirmed", flush=True)
    return keep


def graph_ga():
    root = Path(__file__).resolve().parents[1] / "pmo/main/s3gfn"
    sys.path.insert(0, str(root))
    from genetic_operator import crossover, mutate
    return crossover, mutate


def ga_edit(mutate_mod, smiles):
    mol = Chem.MolFromSmiles(smiles)
    for _ in range(10):
        child = mutate_mod.mutate(Chem.Mol(mol), 1.0)
        if child is None:
            continue
        out = canonical(Chem.MolToSmiles(child), isomeric=False)
        if out and out != smiles:
            return out
    return None


def ga_child(crossover_mod, mutate_mod, a, b):
    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    for _ in range(10):
        child = crossover_mod.crossover(Chem.Mol(ma), Chem.Mol(mb))
        if child is None:
            continue
        child = mutate_mod.mutate(child, 0.01)   # ga_expert.py mutation rate
        if child is not None:
            return canonical(Chem.MolToSmiles(child), isomeric=False)
    return None


def sa_score(smiles):
    from gflownet.utils import sascore
    try:
        return sascore.calculateScore(Chem.MolFromSmiles(smiles))
    except Exception:
        return 10.0


def summarise(name, proposals, parents, want, synth):
    """Yield, reward and parent similarity, counted over every attempt.

    Over attempts, not over answers that parsed: silent failures are waste.
    """
    rows = [{"parent": par, "smiles": canonical(p, isomeric=False) if p else None}
            for p, par in zip(proposals, parents)]
    ok = [r for r in rows if r["smiles"]]

    if ok:
        mols = [Chem.MolFromSmiles(r["smiles"]) for r in ok]
        synths = synth.score_batch([r["smiles"] for r in ok])
        for r, mol, y, seh in zip(ok, mols, synths, mol2seh(mols)):
            r["positive"] = y > 0.5
            r["success"] = r["positive"] == want
            r["reward"] = float(seh)
            parent_mol = Chem.MolFromSmiles(r["parent"])
            r["tanimoto"] = float(DataStructs.TanimotoSimilarity(
                ecfp4(parent_mol), ecfp4(mol)))

    n = len(rows)
    stats = {
        "operator": name,
        "n": n,
        "validity": len(ok) / n,
        "success_yield": sum(r["success"] for r in ok) / n,
        "reward_mean": float(np.mean([r["reward"] for r in ok])) if ok else None,
        "tanimoto_to_parent": float(np.mean([r["tanimoto"] for r in ok])) if ok else None,
        "unique": len({r["smiles"] for r in ok}),
    }
    return stats, rows


def bootstrap(a, b, seed=0, n_boot=10000):
    """95% CI for mean(a) - mean(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    diffs = [rng.choice(a, len(a), replace=True).mean()
             - rng.choice(b, len(b), replace=True).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(a.mean() - b.mean()), "ci_low": float(lo),
            "ci_high": float(hi), "ci_holds_zero": bool(lo <= 0 <= hi)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=list(TASKS), required=True)
    p.add_argument("--n", type=int, default=128, help="trials")
    p.add_argument("--csv_glob", default="outputs/seh-s3gfn-*/SEH/*_final.csv")
    p.add_argument("--retro_env", default="zincfrag_hb")
    p.add_argument("--retro_steps", type=int, default=3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU")
    task = TASKS[args.task]
    out = Path(args.out or f"experiments/llm_operator/results/{args.task}.json")
    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # Strict always. The parent pool is the experiment.
    synth = SynthesizabilityEvaluator(
        use_retrosynthesis=True, env=args.retro_env, max_steps=args.retro_steps,
        num_workers=args.workers, strict_cache=True)

    pool = parent_pool(read_runs(args.csv_glob), task["parents_positive"],
                       synth, args.n)
    if not pool:
        raise SystemExit("no confirmed parents of that class")

    crossover_mod, mutate_mod = graph_ga()
    prompts, parents, baseline = [], [], []
    for k in range(args.n):
        if args.task == "crossover":
            i, j = rng.choice(len(pool), 2, replace=False)
            prompts.append(task["prompt"].format(a=pool[i], b=pool[j]))
            parents.append(pool[i])
            baseline.append(ga_child(crossover_mod, mutate_mod, pool[i], pool[j]))
        else:
            x = pool[k % len(pool)]
            prompts.append(task["prompt"].format(x=x, sa=sa_score(x)))
            parents.append(x)
            baseline.append(ga_edit(mutate_mod, x))

    llm = ChemDFM(batch_size=args.batch_size, max_new_tokens=task["tokens"],
                  system=task["system"])
    print(f"asking for {args.n} {args.task} proposals", flush=True)
    proposals = llm.ask(prompts)

    want = task["want"]
    base_name = ("Graph-GA crossover+mutate" if args.task == "crossover"
                 else "random Jensen edit")
    parent_stats, _ = summarise("parent (unchanged)", parents, parents, want, synth)
    base_stats, base_rows = summarise(base_name, baseline, parents, want, synth)
    llm_stats, llm_rows = summarise("ChemDFM-R", proposals, parents, want, synth)

    verdict = bootstrap([r.get("success", False) for r in llm_rows],
                        [r.get("success", False) for r in base_rows], seed=args.seed)

    print(f"\n{'operator':<26}{'yield':>8}{'reward':>9}{'tanimoto':>10}{'unique':>8}")
    for s in (parent_stats, base_stats, llm_stats):
        print(f"{s['operator']:<26}{s['success_yield']:>8.3f}"
              f"{(s['reward_mean'] or 0):>9.3f}"
              f"{(s['tanimoto_to_parent'] or 0):>10.3f}{s['unique']:>8}")
    print(f"\nChemDFM-R - baseline: {verdict['diff']:+.3f} "
          f"[{verdict['ci_low']:+.3f}, {verdict['ci_high']:+.3f}]")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "config": vars(args), "parent_reference": parent_stats,
        "baseline": base_stats, "llm": llm_stats, "verdict_vs_baseline": verdict,
        "trials": {"llm": llm_rows, "baseline": base_rows},
        "elapsed_sec": time.time() - t0}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
