"""AiZynthFinder success rate -- the paper's independent synthesizability metric.

This is the number behind the paper's strongest claim. On sEH (Table 6):

    S3-GFN      0.990
    Prior       0.730
    SynFlowNet  0.727
    FragGFN     0.000

SynFlowNet is synthesizable *by construction* and still scores only 73%,
because AiZynthFinder judges with a different rule set: USPTO-derived templates
and ZINC stock, rather than the 105 curated templates and Enamine/ZINCFrag
blocks used during training. A molecule can satisfy the training constraint and
still have no USPTO route. Reproducing that gap is reproducing the paper's
central argument.

Wraps `aizynthcli`, which parallelises with --nproc. At roughly 3 s per
molecule single-threaded, 1,000 molecules takes ~50 min on one core but only a
few minutes across 16.

MUST run in the aizynth venv (rdkit<2024, networkx<3, numpy<2), not the s3gfn
one:

    module load StdEnv/2023 gcc/12.3 python/3.11.5 rdkit/2023.09.5 arrow/17.0.0
    source ~/venvs/aizynth/bin/activate
    python repro/08_aizynth_eval.py --smiles-file outputs/RUN/SEH/RUN_final.csv

Input: one SMILES per line, or a CSV with a `smiles` column, which is the
format train.py writes as <run>_final.csv.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_CONFIG = "/project/def-bangliu/{user}/aizynth_data/config.yml"

PAPER_SEH = {
    "S3-GFN": 0.990,
    "Prior": 0.730,
    "SynFlowNet": 0.727,
    "FragGFN": 0.000,
}


def load_smiles(path, column="smiles", limit=None):
    path = Path(path)
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    if not lines:
        return []

    first = lines[0].lower()
    if column in first.split(",")[0] or ("," in first and column in first):
        import csv
        with path.open() as fh:
            rows = list(csv.DictReader(fh))
        key = next(k for k in rows[0] if k.lower() == column)
        smiles = [r[key] for r in rows if r.get(key)]
    else:
        smiles = [ln.strip().split()[0] for ln in lines]

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    kept = [s for s in smiles if s and Chem.MolFromSmiles(s) is not None]
    if len(kept) != len(smiles):
        print(f"dropped {len(smiles) - len(kept)} unparseable SMILES", file=sys.stderr)
    smiles = kept

    # Deduplicate, preserving order: AiZynthFinder is expensive and repeated
    # molecules give the same answer.
    seen, unique = set(), []
    for s in smiles:
        if s not in seen:
            seen.add(s)
            unique.append(s)

    if limit:
        unique = unique[:limit]
    return unique


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smiles-file", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--column", default="smiles")
    p.add_argument("--limit", type=int, default=1000,
                   help="cap the number of molecules; the paper evaluates 1000")
    p.add_argument("--nproc", type=int, default=16)
    p.add_argument("--label", default=None, help="name for the summary line")
    p.add_argument("--out", default="repro/results/08_aizynth.json")
    args = p.parse_args()

    import os
    config = args.config or DEFAULT_CONFIG.format(user=os.environ["USER"])
    if not Path(config).is_file():
        raise SystemExit(f"config not found: {config}\n"
                         "Run setup/05_download_aizynth_models.sh first.")

    smiles = load_smiles(args.smiles_file, args.column, args.limit)
    if not smiles:
        raise SystemExit(f"no SMILES read from {args.smiles_file}")
    label = args.label or Path(args.smiles_file).stem
    print(f"{label}: {len(smiles)} unique molecules, nproc={args.nproc}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        smi_file = tmp / "targets.smi"
        smi_file.write_text("\n".join(smiles) + "\n")
        out_file = tmp / "routes.json.gz"

        cmd = [
            "aizynthcli",
            "--smiles", str(smi_file),
            "--config", config,
            "--output", str(out_file),
            "--nproc", str(args.nproc),
        ]
        print(" ".join(cmd), flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.time() - t0
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout[-4000:])
            sys.stderr.write(proc.stderr[-4000:])
            raise SystemExit(f"aizynthcli failed ({proc.returncode})")

        # aizynthcli with --nproc writes one shard per process.
        import pandas as pd
        candidates = sorted(tmp.glob("routes*.json.gz")) or \
            sorted(tmp.glob("*.json.gz")) or sorted(tmp.glob("*.hdf5"))
        if not candidates:
            sys.stderr.write(proc.stdout[-4000:])
            raise SystemExit(f"no output produced in {tmp}")
        frames = []
        for path in candidates:
            if path.suffix == ".hdf5":
                frames.append(pd.read_hdf(path, "table"))
            else:
                frames.append(pd.read_json(path, orient="table"))
        df = pd.concat(frames, ignore_index=True)

    solved = int(df["is_solved"].sum())
    total = len(df)
    rate = solved / total if total else float("nan")

    print(f"\n  {total} molecules in {elapsed:.0f}s "
          f"({elapsed/max(total,1):.2f}s/mol with {args.nproc} procs)")
    print(f"\n{'='*56}")
    print(f"AiZynthFinder success ({label}): {solved}/{total} = {rate:.1%}")
    print(f"{'='*56}")
    print("\npaper reference, sEH (Table 6):")
    for name, value in PAPER_SEH.items():
        print(f"  {name:<12}{value:.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "config": vars(args), "label": label,
        "n": total, "solved": solved, "success_rate": rate,
        "seconds": elapsed, "paper_seh": PAPER_SEH,
    }, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
