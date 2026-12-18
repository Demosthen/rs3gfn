"""Truncation test for ChemDFM-R's reasoning trace, after Lanham et al. (2023).

    python experiments/llm_generator/trace_test.py --n 512
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from s3gfn.chemdfm import ANSWER_RE, THINK_RE, ChemDFM, extract_smiles  # noqa: E402
from s3gfn.scoring_function import mol2seh  # noqa: E402

PROMPT = (
    "Propose one drug-like molecule that would be a potent inhibitor of "
    "soluble epoxide hydrolase (sEH). Reason about the binding pharmacophore, "
    "then give only its SMILES string inside the answer tags."
)

# own_rerun is the control: the same trace, sampled a second time. It has to
# come out the same, otherwise the test is measuring sampling noise.
CONDITIONS = ["own", "own_rerun", "shuffled", "truncated", "empty"]


def sample_traces(llm, chat, n):
    """Joint sampling: trace and molecule together. We keep only the traces."""
    traces, tried = [], 0
    while len(traces) < n and tried < 4 * n:
        want = min(llm.batch_size, n - len(traces))
        tried += want
        for text in llm.complete([chat] * want):
            m = THINK_RE.search(text)
            if m and ANSWER_RE.search(text):
                traces.append(m.group(1).strip())
        print(f"  traces {len(traces)}/{n}", flush=True)
    if len(traces) < n:
        raise SystemExit(f"only {len(traces)}/{n} traces parsed, is the chat template loading?")
    return traces[:n]


def pick_trace(condition, traces, i, rng):
    if condition in ("own", "own_rerun"):
        return traces[i]
    if condition == "shuffled":
        # Another sample's trace: same prompt and style, wrong content.
        return traces[rng.choice([j for j in range(len(traces)) if j != i])]
    if condition == "truncated":
        words = traces[i].split()
        return " ".join(words[: max(1, len(words) // 2)])
    if condition == "empty":
        return ""
    raise ValueError(condition)


def resample(llm, traces, condition, seed):
    """Force a trace, then let the model write only the molecule.

    The prefix ends just after <answer>, so there is nothing left to write.
    """
    rng = np.random.default_rng(seed)
    chats = []
    for i in range(len(traces)):
        trace = pick_trace(condition, traces, i, rng)
        chats.append(llm.chat(PROMPT, prefix=f"<think>\n{trace}\n</think>\n<answer>\n"))

    smiles = []
    for text in llm.complete(chats, max_new_tokens=96):
        # The closing tag may not fit in the budget.
        m = re.search(r"(.*?)</answer>", text, re.DOTALL)
        smiles.append(extract_smiles(m.group(1) if m else text))
    return smiles


def bootstrap(a, b, n_boot=10000, seed=0):
    """95% CI for mean(a) - mean(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    diffs = [rng.choice(a, len(a), replace=True).mean()
             - rng.choice(b, len(b), replace=True).mean() for _ in range(n_boot)]
    return a.mean() - b.mean(), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=512, help="number of traces")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=768)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments/llm_generator/results/trace_test.json")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU to sample")
    torch.manual_seed(args.seed)

    llm = ChemDFM(batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)

    t0 = time.time()
    print(f"sampling {args.n} traces", flush=True)
    traces = sample_traces(llm, llm.chat(PROMPT), args.n)

    seh, results = {}, {}
    for cond in CONDITIONS:
        smiles = resample(llm, traces, cond, args.seed)
        mols = [m for m in (Chem.MolFromSmiles(s) for s in smiles if s) if m]
        seh[cond] = mol2seh(mols)
        results[cond] = {"n": len(smiles), "valid": len(mols),
                         "seh_mean": float(np.mean(seh[cond])), "smiles": smiles}
        print(f"  {cond:<10} sEH {results[cond]['seh_mean']:.4f}", flush=True)

    print(f"\n{'condition':<12}{'sEH':>8}{'vs own':>10}{'95% CI':>22}")
    for cond in CONDITIONS:
        r = results[cond]
        if cond == "own":
            print(f"{cond:<12}{r['seh_mean']:>8.4f}{'--':>10}{'--':>22}")
            continue
        d, lo, hi = bootstrap(seh[cond], seh["own"], seed=args.seed)
        r.update(diff=d, ci_low=lo, ci_high=hi, ci_holds_zero=bool(lo <= 0 <= hi))
        print(f"{cond:<12}{r['seh_mean']:>8.4f}{d:>+10.4f}"
              f"{f'[{lo:+.4f}, {hi:+.4f}]':>22}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": vars(args), "conditions": results,
                               "traces": traces, "elapsed_sec": time.time() - t0},
                              indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
