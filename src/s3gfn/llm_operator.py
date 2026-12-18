"""The off-policy operator slot of S3-GFN's replay buffers, filled by ChemDFM-R.

Only the repair operator goes into training (table 5 in the report).
"""

from pathlib import Path

import torch

from s3gfn.scoring_function import get_scores


def refill_from_pool(trainer, step):
    """Add a few repaired molecules to D+, every operator_every steps."""
    if step < trainer.operator_warmup or step % trainer.operator_every != 0:
        return

    if trainer._repair_pool is None:
        lines = [ln.strip() for ln in
                 Path(trainer.repair_pool_file).read_text().splitlines()
                 if ln.strip()]
        trainer.replay._random.shuffle(lines)
        trainer._repair_pool = lines
        print(f"[repair] loaded {len(lines)} molecules from "
              f"{trainer.repair_pool_file}", flush=True)

    batch = trainer._repair_pool[:trainer.operator_pairs]
    trainer._repair_pool = trainer._repair_pool[trainer.operator_pairs:]
    if not batch:
        return

    # Each molecule is drawn once, so anything already in the buffer is a duplicate inside the pool itself.
    smiles = []
    for smi in batch:
        if smi not in smiles and smi not in trainer.replay.pool:
            smiles.append(smi)
    if not smiles:
        return

    synth = trainer.synthesizability_evaluator.score_batch(smiles)
    passed = (trainer.chemical_filter.filter(smiles)
              if trainer.chemical_filter else [1.0] * len(smiles))
    kept = [(smi, float(y)) for smi, y, f in zip(smiles, synth, passed)
            if y > 0.5 and f > 0.0]
    if not kept:
        return

    kept_smiles = [smi for smi, _ in kept]
    reward = torch.tensor(
        get_scores(kept_smiles, mode=trainer.oracle, vina=trainer.vina,
                   hist=trainer.vina_hist)
    ).reshape(-1, trainer.num_metric)[:, 0].to(trainer.device)
    encoded = trainer.tokenizer.batch_encode_plus(
        kept_smiles, add_special_tokens=True, padding=True,
        max_length=trainer.max_length, return_tensors="pt")
    trainer.replay.add_batch(
        encoded["input_ids"].to(trainer.device), kept_smiles, reward,
        torch.tensor([y for _, y in kept], device=trainer.device))

    print(f"[repair] step {step}: {len(kept_smiles)}/{len(batch)} into D+",
          flush=True)
