# Setup notes

How this copy of S3-GFN is built and run on DRAC (Rorqual), what it deviates
from upstream, and what is still missing.

## Quick start

```bash
bash setup/01_make_env.sh        # login node, once
bash setup/02_download_assets.sh # login node, once (needs internet)
source setup/env.sh              # every session and every job
sbatch setup/smoke_test.sbatch   # check it runs end to end
```

## The stack

| package | here | upstream pin | why |
| --- | --- | --- | --- |
| python | 3.11.5 (module) | 3.10 | `pyproject.toml` allows >=3.10,<3.13 |
| torch | 2.9.1+computecanada | 2.5.1+cu121 | see below |
| transformers | 4.44.2 | 4.32.1 | see below |
| rdkit | 2024.09.6 (module) | rdkit-pypi 2022.9.5 | DRAC ships RDKit as a module; its pip wheel is a dummy that refuses to install |
| numpy | 1.26.4 | — | pulled in by PyTDC |
| pandas | 2.3.3 | 1.3.5 | 1.3.5 predates numpy 2 and is not in the wheelhouse |
| scikit-learn | 1.2.1 | 1.2.2 | must stay below 1.3, see below |
| PyTDC | 0.4.0 | 0.4.0 | 0.4.17+ additionally require biopython |

**torch.** Not pinned to 2.5.1. `src/gflownet/models/bengio2021flow.py` (the sEH
reward proxy) imports `torch_sparse`, and the DRAC wheelhouse only builds
`torch_sparse` / `torch_scatter` / `torch_cluster` against torch 2.9. Installing
the geometric stack pulls torch 2.9 whatever you ask for. Building those from
source against 2.5.1 needs nvcc and is fragile, so the DRAC-consistent set wins.
The node GPUs are H100, which torch 2.9 supports.

**transformers.** GP-MoLFormer loads through `trust_remote_code`, and its
`config.json` records `transformers_version: 4.32.1`. Its vendored
`modeling_molformer.py` copies `prepare_inputs_for_generation` and
`_reorder_cache` from the 4.32-era Llama code — the exact APIs that changed in
later releases. 4.32.1 is not in the wheelhouse and its era wants numpy 1.x /
pandas 1.3. 4.44.2 is the compromise: new enough for this numpy, old enough that
the vendored generation code still works. Verified by `setup/verify_model.py`.

**torchvision / torchaudio.** In `requirements.txt` but imported nowhere in
`src/` or `experiments/`, and their wheels hard-pin `torch==2.5.1`. Left out.

**scikit-learn.** Must stay below 1.3. The TDC property oracles are pickled
RandomForests, and the decision-tree node dtype changed in sklearn 1.3, so
newer versions fail to unpickle JNK3 with "node array from the pickle has an
incompatible dtype". GSK3B and DRD2 happen to load fine, so this shows up as
one oracle failing rather than all of them.

**PyTDC.** Three separate problems, all worked around in `01_make_env.sh`:

1. It depends on `rdkit-pypi`, which DRAC blocks in favour of the module, so it
   is installed with `--no-deps`.
2. It imports `pkg_resources`, removed in setuptools 81, hence `setuptools<81`.
3. It imports `rdkit.six`, a vendored copy of `six` that RDKit dropped years
   ago. Every release from 0.4.0 through 1.1.15 still has that import, and the
   surrounding bare `except:` re-raises it as "Please install rdkit by 'conda
   install -c conda-forge rdkit'!" — so every `tdc.Oracle(...)` call fails with
   a message about a package that is installed and working fine. Fixed with
   `setup/rdkit_six_shim.py`, installed into site-packages with a `.pth`.

Stay on PyTDC 0.4.0: 0.4.17 and later also require biopython.

Also note `MolFilter` pip-installs `rd_filters` at first use, so its first call
needs the login node.

## Paths

- Model weights: `$HF_HOME` = `/project/def-bangliu/$USER/hf_cache`. Not `/home`
  (500k file quota) and not `/scratch` (purged on access time).
- sEH proxy checkpoint: `src/gflownet/models/cache/`, downloaded from
  `GFNOrg/gflownet` and loaded with `pickle.load` by upstream code.
- TDC oracles: `./oracle/` relative to the working directory, so **training jobs
  must be launched from the repo root**.
- Compute nodes have no internet. `setup/env.sh` sets `HF_HUB_OFFLINE=1` and
  `TRANSFORMERS_OFFLINE=1`; only `02_download_assets.sh` unsets them.
- Login nodes cap threads per user. Running anything heavy there needs
  `OMP_NUM_THREADS=1`, or BLAS dies with `libgomp: Thread creation failed`.

## GP-MoLFormer needs a GPU, not just prefers one

`model.generate()` did not finish 5 sequences of 64 tokens in 23 minutes on a
login-node CPU. The model uses linear attention with a custom CUDA kernel and
falls back to a pure-PyTorch path without CUDA — upstream even filters that
warning (`train.py:13`, `run.py:6`). A single forward pass for log-probs is
fine on CPU (~5 s for a batch of 3), so only sampling is affected. Do not try
to debug the sampling loop on a login node.

## Local changes to upstream code

- `src/s3gfn/train.py`: `VinaReward` is now imported lazily, inside the
  `if self.task.is_docking:` branch. It used to be imported unconditionally in
  `_load_runtime_dependencies()`, which is called for every task. That pulled in
  `rxnflow.tasks.utils.unidock`, which imports `openbabel` and `unidock_tools` at
  module level — so the sEH task could not start without Uni-Dock installed,
  even though the README calls Uni-Dock optional.

## Upstream inconsistencies worth knowing

These are not fixed, just recorded, because they affect which numbers mean what.

- **`--sa_threshold` does nothing.** It defaults to 4.0 at `train.py:834` and is
  stored at `train.py:316`, but is never passed to the `SynthesizabilityEvaluator`
  constructed on the next line. The effective threshold is the constructor
  default, 3.0 (`src/s3gfn/synthesizability.py:20`), which matches the hardcoded
  `SA_THRESHOLD = 3.0` in the PMO copy. The README's "default 4.0" is wrong.
- **`--retro_steps`** defaults to 2 in `train.py`, but the PMO hparams use 3 and
  the README examples pass 3.
- **`--aux_coefficient`** defaults to 0.0001 in `train.py` and 0.001 in
  `experiments/pmo/main/s3gfn/hparams_default.yaml`.
- **`--retro_env`** is restricted to `choices=["stock", "stock_curated",
  "stock_hb"]`, all Enamine-stock names. A ZINCFrag environment has to reuse one
  of those directory names or the choice list has to be widened.
- The PMO loop does not spend oracle calls on unsynthesizable samples
  (`experiments/pmo/main/s3gfn/run.py:223`), so under a fixed budget the
  `s3gfn` mode gets more scored molecules than `rtb` does. That is a separate
  effect from the contrastive auxiliary loss and the two should not be
  attributed together.

## Verified working

`setup/smoke_test.sbatch`, job 26468330 on an H100 80GB, sEH task, `rtb` mode,
20 steps, SA-threshold synthesizability:

- sampling: 64 molecules in 2.0 s (32/s), **100% valid, 100% unique**
- `log P(x)`: mean -22.4
- re-encoded canonical SMILES vs sampled ids: **0.10 nats apart**
- learning: `buffer_top100_avg_reward` 0.46 -> 0.68 over 20 steps,
  `eval/avg_reward` 0.460 -> 0.536
- diversity steady around 0.86, `synth_ratio` around 0.5-0.6

Note `fast_transformers` is not installed, so even on GPU the model uses its
slow fallback attention. 32 samples/s is fine; installing
`pytorch-fast-transformers` is a possible speedup if sampling ever dominates.

## beta=50 is calibrated to GP-MoLFormer's log-prob scale

Worth understanding before porting the policy. The RTB residual is

    (log P_theta(x) + log Z) - (log P_prior(x) + beta * R(x))

With GP-MoLFormer, `log P_prior(x)` is about -22 and `beta * R` is about
50 * 0.5 = 25, so the two terms are the same order of magnitude and the reward
genuinely competes with the prior. At step 0 `log Z` starts at 0, leaving a gap
of roughly 25 and a squared loss near 625 -- which is exactly the ~600 observed.
So the early loss is almost entirely `log Z` error, and with `lr_z = 1e-3` it
only reached 0.02 after 20 steps. That is why real runs need thousands of steps,
and it is not a bug.

This matters for the LLM work: a reasoning trace plus a molecule is hundreds of
tokens, so `log P_theta(z, x)` will be in the hundreds negative rather than
around -22. At `beta = 50` the reward term would be swamped by the prior term,
and `log Z` would have to travel much further. Porting the policy therefore
means re-deriving `beta` (and probably length-normalising), not reusing 50.

## Paper settings vs code defaults — they do not match

From arXiv 2602.04119 (v2, revised 2026-06-08; note the v2 title is
"Synthesizable *Molecular Generation* via..."). Running `train.py` with its own
defaults will **not** reproduce the paper's sEH numbers.

| setting | paper | code default | where |
| --- | --- | --- | --- |
| beta (sEH, SBDD) | **25** | 50 | `train.py --beta` |
| beta (PMO) | 50 | 50 | matches |
| aux coefficient | **1e-3** for molecular tasks | 1e-4 | `train.py --aux_coefficient` |
| replay buffer | 6400 main / 1024 PMO | 6400 / 1024 | matches |
| batch size | 64 | 64 | matches |
| sEH steps | 5000 | 5000 | matches |
| max synthesis steps | 3 | 2 | `train.py --retro_steps` |

The PMO hparams file already uses `aux_coefficient: 0.001` and
`max_retro_steps: 3`, so it is `train.py`'s defaults that are off, not the PMO
path.

### Which template set the paper actually used

`data/README.md` says `hb_edited.txt` ("13 uni + 58 bi") is "the reaction
template used in this paper". The paper says 105 templates, 13 unimolecular and
92 bimolecular. Counting the shipped files:

| file | templates | uni | bi |
| --- | --- | --- | --- |
| `hb.txt` | 105 | 13 | 92 |
| `hb_curated.txt` | 31 | 7 | 24 |
| `hb_edited.txt` | 71 | 13 | 58 |
| `real.txt` | 109 | 7 | 102 |

`hb.txt` matches the paper exactly. So the paper's default is `hb.txt`, reached
via `--retro_env stock_hb`, and **`data/README.md` is wrong**. That also
explains the three allowed `--retro_env` values: all are Enamine *Stock* plus a
template set (`stock_hb` = hb.txt, `stock_curated` = hb_curated.txt).

Note the paper uses the Enamine **Stock** library, not the Comprehensive
Catalog that `data/README.md` leads with. Both are request-only.

## Experiment scale in the paper

- **sEH**: 1 task, 3 seeds, 5000 post-training steps; evaluation generates
  64,000 molecules and subsamples 1,000.
- **PMO**: 22-23 oracles (the text says 23, tables appear to show 22), 3 seeds,
  10,000 oracle-call budget, AUC Top-10.
- **LIT-PCBA docking**: 5 receptors in the main text, 15 in the appendix,
  3 seeds, 64,000 molecules generated per run, scored with Uni-Dock Vina.
- The paper does not state GPU type, GPU count or hours. It only acknowledges
  the Digital Research Alliance of Canada and Mila.

## Still missing for a full reproduction

- **Retrosynthesis action space.** `data/envs/` and `data/building_blocks/` do
  not exist, but `use_retrosynthesis` is the PMO default. Needs ZINCFrag via
  `gdown` and then `data/scripts/b_create_env.py`. Without it, synthesizability
  falls back to the SA threshold.
- **Enamine Comprehensive Catalog (2024-06-10)** is what the paper used and is
  request-only. ZINCFrag is upstream's own public substitute, so that is the
  honest reproduction target.
- **Paper reference numbers.** arXiv 2602.04119, plus the authors' Google Drive
  for experiment files.
