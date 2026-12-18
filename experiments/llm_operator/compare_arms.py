"""Compare training arms under one strict checker (table 5).

    python experiments/llm_operator/compare_arms.py
"""

import argparse
import csv
import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from s3gfn.synthesizability import SynthesizabilityEvaluator  # noqa: E402

RUNS = "outputs/seh-s3gfn-s[0-5]-zincfrag_hb-strict-500-{}/SEH/*_final.csv"

# pos_top100_seh is the metric the experiment is about; the rest are context.
METRICS = [("pos_top100_seh", "{:.4f}"), ("mean_reward", "{:.4f}"),
           ("n_positive_unique", "{:.1f}"), ("positive_ratio", "{:.4f}")]


def run_metrics(path, synth):
    """The four numbers for one finished run."""
    smiles, reward = [], []
    with open(path) as fh:
        for row in csv.DictReader(fh):
            smiles.append(row["smiles"])
            reward.append(float(row["reward"]))
    reward = np.array(reward)
    positive = np.array(synth.score_batch(smiles)) > 0.5

    # Keep the best-scoring copy of each distinct molecule.
    best = {}
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        c = Chem.MolToSmiles(mol)
        if c not in best or reward[i] > reward[best[c]]:
            best[c] = i
    pos_uniq = sorted((i for i in best.values() if positive[i]),
                      key=lambda i: -reward[i])
    top100 = pos_uniq[:100]

    return {"pos_top100_seh": float(reward[top100].mean()) if top100 else None,
            "mean_reward": float(reward.mean()),
            "n_positive_unique": float(len(pos_uniq)),
            "positive_ratio": float(positive.mean())}


def perm_p(a, b):
    """Exact two-sided permutation test. At six seeds the floor is 1/924."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) != len(b) or len(a) < 2:
        return None
    pool = np.concatenate([a, b])
    obs = abs(b.mean() - a.mean())
    hits = total = 0
    for idx in itertools.combinations(range(len(pool)), len(a)):
        g1 = pool[list(idx)]
        g2 = pool[[i for i in range(len(pool)) if i not in idx]]
        total += 1
        if abs(g2.mean() - g1.mean()) >= obs - 1e-12:
            hits += 1
    return hits / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", action="append",
                   help="name=glob; the first one is the baseline")
    p.add_argument("--retro_env", default="zincfrag_hb")
    p.add_argument("--retro_steps", type=int, default=3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default="experiments/llm_operator/results/arms.json")
    args = p.parse_args()

    specs = args.arm or [f"baseline={RUNS.format('baseline')}",
                         f"repair={RUNS.format('repair')}"]

    # Re-score every run here, so both arms share one checker.
    synth = SynthesizabilityEvaluator(
        use_retrosynthesis=True, env=args.retro_env,
        max_steps=args.retro_steps, num_workers=args.workers, strict_cache=True)

    arms, order = {}, []
    for spec in specs:
        name, _, pattern = spec.partition("=")
        order.append(name)
        arms[name] = {}
        for path in sorted(glob.glob(pattern)):
            run = Path(path).parts[1]
            arms[name][run] = run_metrics(path, synth)
            print(f"  {name:9s} {run}", flush=True)

    sizes = {n: len(arms[n]) for n in order}
    if len(set(sizes.values())) != 1 or min(sizes.values()) < 2:
        raise SystemExit(f"arms must have the same number of seeds, got {sizes}")

    summary = {}
    for name in order:
        summary[name] = {}
        for m, _ in METRICS:
            vals = [r[m] for r in arms[name].values() if r[m] is not None]
            summary[name][m] = {"mean": float(np.mean(vals)), "n": len(vals),
                                "std": float(np.std(vals, ddof=1)),
                                "seeds": vals}

    base = order[0]
    print(f"\n{'metric':<20}" + "".join(f"{n:>20}" for n in order)
          + f"{'diff':>10}{'up':>7}{'p':>8}")
    for m, fmt in METRICS:
        line = f"{m:<20}"
        for name in order:
            s = summary[name][m]
            line += f"{fmt.format(s['mean']) + ' ± ' + fmt.format(s['std']):>20}"
        b = np.array(summary[base][m]["seeds"])
        for name in order[1:]:
            a = np.array(summary[name][m]["seeds"])
            d, up, pv = a.mean() - b.mean(), int((a > b).sum()), perm_p(b, a)
            line += f"{('+' if d >= 0 else '') + fmt.format(d):>10}"
            line += f"{f'{up}/{len(a)}':>7}{pv:>8.3f}"
            summary[name].setdefault("vs_baseline", {})[m] = {
                "diff": float(d), "seeds_up": up, "exact_p": pv}
        print(line)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": vars(args), "baseline": base,
                               "arms": arms, "summary": summary}, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
