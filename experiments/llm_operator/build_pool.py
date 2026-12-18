"""Build the repaired-molecule pool that training reads (table 5).

The pool is committed, so this only runs when you want to rebuild it.

    python experiments/llm_operator/build_pool.py --task repair
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from compare_operators import TASKS, parent_pool, read_runs, sa_score  # noqa: E402
from s3gfn.chemdfm import ChemDFM  # noqa: E402
from s3gfn.replay_buffer import ecfp4  # noqa: E402
from s3gfn.synthesizability import SynthesizabilityEvaluator  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["repair", "break"], default="repair")
    p.add_argument("--target", type=int, default=300)
    p.add_argument("--max_attempts", type=int, default=2500)
    p.add_argument("--csv_glob", default="outputs/seh-s3gfn-*/SEH/*_final.csv")
    p.add_argument("--retro_env", default="zincfrag_hb")
    p.add_argument("--retro_steps", type=int, default=3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=8)
    # Keep the edit small, or it is a new molecule and not a repair.
    p.add_argument("--tanimoto_min", type=float, default=0.4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    p.add_argument("--force", action="store_true", help="rebuild an existing pool")
    args = p.parse_args()

    out = Path(args.out or f"experiments/llm_operator/pools/{args.task}_pool.smi")
    if out.exists() and not args.force:
        print(f"{out} already holds {len(out.read_text().split())} molecules, "
              "--force to rebuild")
        return

    task = TASKS[args.task]
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    synth = SynthesizabilityEvaluator(
        use_retrosynthesis=True, env=args.retro_env, max_steps=args.retro_steps,
        num_workers=args.workers, strict_cache=True)

    pool = parent_pool(read_runs(args.csv_glob), task["parents_positive"],
                       synth, args.max_attempts)
    if not pool:
        raise SystemExit("no confirmed parents")

    llm = ChemDFM(batch_size=args.batch_size, max_new_tokens=task["tokens"],
                  system=task["system"])

    accepted, seen, attempts = [], set(), 0
    while len(accepted) < args.target and attempts < args.max_attempts:
        take = min(4 * args.batch_size, args.max_attempts - attempts)
        parents = [pool[int(i)] for i in rng.integers(0, len(pool), take)]
        kids = llm.ask([task["prompt"].format(x=x, sa=sa_score(x))
                        for x in parents])
        attempts += take

        cand = [(par, kid) for par, kid in zip(parents, kids)
                if kid and kid not in seen]
        if not cand:
            continue

        added = 0
        for (par, kid), y in zip(cand, synth.score_batch([k for _, k in cand])):
            if (y > 0.5) != task["want"]:
                continue
            pm, km = Chem.MolFromSmiles(par), Chem.MolFromSmiles(kid)
            if pm is None or km is None:
                continue
            if DataStructs.TanimotoSimilarity(ecfp4(pm), ecfp4(km)) < args.tanimoto_min:
                continue
            seen.add(kid)
            accepted.append(kid)
            added += 1
        print(f"  attempts {attempts}/{args.max_attempts}  "
              f"accepted {len(accepted)}/{args.target}  (+{added})", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(accepted) + "\n")
    Path(str(out) + ".json").write_text(json.dumps(
        {"config": vars(args), "attempts": attempts, "accepted": len(accepted),
         "accept_rate": len(accepted) / max(attempts, 1),
         "elapsed_sec": round(time.time() - t0, 1)}, indent=1))
    print(f"\nwrote {len(accepted)} molecules to {out}")


if __name__ == "__main__":
    main()
