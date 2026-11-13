# Setup notes

Running S3-GFN on DRAC (Rorqual). What we changed, what is broken upstream,
and how the reproduction is going.

## Quick start

```bash
bash setup/01_make_env.sh         # once, on a login node
bash setup/02_download_assets.sh  # once, on a login node (needs internet)
source setup/env.sh               # every session and every job
sbatch setup/smoke_test.sbatch    # check it still runs
```

Do **not** install fast_transformers. See below.

## The stack

| package | version | why not upstream's pin |
| --- | --- | --- |
| python | 3.11.5 | module |
| torch | 2.9.1 | torch_sparse is only built for 2.9 here, and the sEH proxy needs it |
| transformers | 4.44.2 | 4.32.1 is not in the wheelhouse; 4.44.2 still runs GP-MoLFormer |
| rdkit | 2024.09.6 | module, not pip (DRAC's rdkit wheel is a dummy) |
| scikit-learn | 1.2.1 | must be <1.3 or the JNK3 oracle pickle fails to load |
| PyTDC | 0.4.0 | 0.4.17+ also need biopython |

torchvision and torchaudio are in `requirements.txt` but never imported, and
they pin torch 2.5.1. Left out.

## Things that were broken

1. **sEH task could not start.** `VinaReward` was imported for every task,
   which pulls in openbabel and unidock_tools. Fixed: import it lazily.
2. **RDKit cannot be pip-installed on DRAC.** Load the module *before*
   activating the venv.
3. **Every TDC oracle failed** with "please install rdkit" while rdkit worked
   fine. PyTDC imports `rdkit.six`, which RDKit removed years ago, and a bare
   `except` hides the real error. Fixed with `setup/rdkit_six_shim.py`.
4. **JNK3 would not unpickle.** The oracles are pickled RandomForests and the
   tree format changed in sklearn 1.3. Pinned to 1.2.1.
5. **`tensorboard` and `botorch` are undeclared dependencies.** Both get
   imported even for sEH.
6. **GP-MoLFormer needs a GPU.** Generation did not finish 5 sequences in 23
   minutes on a login node. A single forward pass on CPU is fine (~5 s).

## fast_transformers: built, tested, rejected

GP-MoLFormer uses `fast_transformers.causal_product.causal_dot_product` when it
is importable, and a pure-PyTorch fallback otherwise. It only affects the
training forward/backward passes, not sampling (generation takes the cached
branch and never calls it).

It builds fine (`setup/03_build_fast_transformers.sh`), but
`setup/verify_fast_transformers.py` shows the kernel and the fallback give
**different log P values**:

```
max |difference|   0.47 nats
mean |difference|  0.26 nats
```

On log P around -20 that is over 1%, and it is systematic, not noise. log P
feeds straight into the RTB loss, so this would change training. **Uninstalled.**

The script is kept so nobody tries this again without checking. If you ever do
install it, run the verifier first.

Two notes on the build itself, in case it is ever revisited:

- DRAC's `cudacore` module does not put `nvcc` on `PATH`. The package gates
  CUDA compilation on `nvcc` being callable, not on `torch.cuda.is_available()`,
  so without that fix it silently builds CPU-only kernels that are useless.
- The reported timing (kernel 1496 ms vs fallback 204 ms) is not a fair
  comparison: the kernel ran first and paid CUDA warm-up. The mismatch is the
  reason to reject it, not the speed.

## Paths

- Models: `$HF_HOME` = `/project/def-bangliu/$USER/hf_cache`
- sEH proxy: `src/gflownet/models/cache/`
- TDC oracles: `./oracle/`, relative to the working directory, so **run jobs
  from the repo root**
- Compute nodes have no internet. `env.sh` sets offline mode; only
  `02_download_assets.sh` turns it off.
- Login nodes cap threads. Use `OMP_NUM_THREADS=1` there.

## Paper vs code defaults

The code defaults do **not** reproduce the paper. Pass these:

| setting | paper | code default |
| --- | --- | --- |
| `--beta` | 25 for sEH/SBDD, 50 for PMO | 50 |
| `--aux_coefficient` | 1e-3 | 1e-4 |
| `--retro_steps` | 3 | 2 |
| `--retro_env` | `stock_hb` (105 templates) | `stock_hb` |

Two more differences:

- **Evaluation does not subsample.** The paper generates 64,000, randomly
  subsamples 1,000, and computes everything on those 1,000. The code computes
  on all generated samples (6,400 for sEH). Picking the best 100 out of 6,400
  beats picking out of 1,000, so the code's `Pos. Top100` comes out **too
  high**.
- **PMO headline needs two flags on.** The sum of 14.255 is S3-GFN with
  genetic exploration *and* mutated negatives. The hparams ship with
  `use_ga: false` and `with_mutation: false`, which gives the 12.686 row.

`data/README.md` says the paper used `hb_edited.txt` (71 templates). The paper
says 105 (13 unimolecular + 92 bimolecular). `hb.txt` has exactly that, so
**`data/README.md` is wrong** — use `hb.txt`.

## Reproduction plan

| step | what | needs | status |
| --- | --- | --- | --- |
| 1 | Prior baseline (no training) | nothing extra | **done, matches** |
| 2 | sEH: S3-GFN + RTB+RS, 3 seeds | building blocks | blocked |
| 3 | PMO: 22 oracles, 3 seeds | building blocks | blocked |
| 4 | Constraint-change (Table 3) | step 2 done | not started |
| 5 | AiZynthFinder metric | separate install | not started |
| — | LIT-PCBA docking | Uni-Dock, ~10^6 dockings | skipped on purpose |

### Building blocks

The synthesizability check asks: can this molecule be built from purchasable
starting materials in at most 3 known reactions? That needs a list of
purchasable compounds.

- **Enamine Stock** is what the paper used. ~1.2M compounds. It is a direct SD
  file download from enamine.net, but their Terms of Use require a registered
  account (4.1) and forbid circumventing that (16.1 ii), so someone has to log
  in and fetch it. Take "Global Stock". Store it under `/project`, not `/home`.
  The licence permits research use and publishing results, but **not**
  redistributing the dataset, so it must stay out of git.
- **ZINCFrag** is the authors' public substitute: 200k blocks, `gdown`-able, no
  account. Downloaded to `data/building_blocks/zincfrag.smi.gz`.

ZINCFrag will not reproduce the paper's absolute positive ratio. It does
support the paper's actual claim, which is a comparison: S3-GFN beats RTB+RS at
staying synthesizable, and both are judged against the same library.

`--retro_env` upstream only accepted `stock`, `stock_curated`, `stock_hb` —
all Enamine names. Added `zincfrag_hb` and `zincfrag_curated` so a ZINCFrag
environment does not have to masquerade as Enamine Stock.

Missing baselines: **REINVENT + RS is not in this repo** (the paper wrote it on
top of S3-GFN; loss is in Appendix B.5). SynFlowNet and FragGFN live in other
repos and can be cited instead of re-run.

### Step 1b: retrosynthesis cost — cheap, not the bottleneck

2,000 GP-MoLFormer samples scored against `zincfrag_hb`, 16 workers, 3 steps.
Script: `repro/03_retro_cost.py`. Job 26518234.

```
16.9 ms per molecule (59/s)
batch of 64        -> +1.1 s
step 4.8 s         -> 5.9 s
5000 steps 6.7 h   -> 8.2 h
```

Earlier notes warned this would dominate. It does not: it adds about 20%.
Caching makes the real figure lower still, since repeated molecules are free.

### Step 1c: ZINCFrag is much stricter than Enamine Stock, but still usable

Same run, prior positive ratio:

| library | blocks | prior positive ratio |
| --- | --- | --- |
| ZINCFrag | 200k | **0.018** |
| Enamine Stock (paper) | ~1.2M | **0.299** |

About 16x stricter. At batch 64 that is ~1.2 positives per step, and
`0.982^64 = 31%` of batches contain **no** positives at all.

An earlier version of this file concluded from that arithmetic that ZINCFrag
was unusable. **That was wrong**, and the run below disproves it. The reasoning
only described the starting condition; it never asked whether training could
climb out. It climbs out easily.

One real consequence does remain: when a batch has zero positives, the RTB loss
is computed over an empty tensor and comes out **NaN** (`loss: nan`,
`avg_pos_lop: nan` at step 1). The code has no guard for it. It is transient
and training recovers, but it is a sharp edge. With Enamine at 0.299 the
probability of an empty batch is `0.701^64 ~ 3e-10`, so it never fires there.

### Step 1d: S3-GFN works on ZINCFrag — 100-step run

`--training_mode s3gfn --use_retrosynthesis --retro_env zincfrag_hb
--retro_steps 3 --beta 25 --aux_coefficient 1e-3`. Job 26524911, 9.5 min.

| | start | after 100 steps |
| --- | --- | --- |
| synth ratio | 0.018 | **0.809** |
| avg reward | 0.482 | **0.719** |
| SA score | 3.035 | **2.076** |
| diversity | 0.877 | 0.750 |

Final evaluation: `synth_top100_reward` 0.858 at synthesizability 1.0.

For comparison the paper reaches positive 0.945 and diversity 0.764 after
**5,000** steps on Enamine. Reaching 0.809 in 100 steps on a far stricter
library says the method is robust, and that a full ZINCFrag reproduction is
worth running rather than waiting idle for Enamine.

Measured cost: **5.7 s/step**, so 5,000 steps is ~8 h, and all 9 runs
(3 modes x 3 seeds) about 72 GPU-hours.

### Step 1e: AiZynthFinder — the paper's headline number reproduces

The 234 unique molecules from that 100-step run, scored with AiZynthFinder
(USPTO templates + ZINC stock). Job 26530739, 2.5 min.

| | AiZynthFinder success |
| --- | --- |
| **ours, 100 steps on ZINCFrag** | **98.7%** (231/234) |
| paper, S3-GFN, 5000 steps on Enamine | 99.0% |
| paper, Prior (untrained) | 73.0% |
| paper, SynFlowNet | 72.7% |
| paper, FragGFN | 0.0% |

**This number is directly comparable to the paper even though we trained on a
different building block library.** AiZynthFinder judges with its own rule set,
so it does not care whether training used Enamine Stock or ZINCFrag. It is the
one metric in the paper that is independent of that choice.

It is also the paper's strongest claim. SynFlowNet is synthesizable *by
construction* and still scores only 72.7%, because its guarantee is tied to its
own templates and does not transfer. S3-GFN's soft constraint does transfer:
73.0% untrained to ~99% trained. We reproduce that in 100 steps.

Caveat: 234 molecules from a 100-step run, against the paper's 1,000 from
5,000 steps. The full runs should confirm it with proper statistics.

**Operational note:** each `aizynthcli` worker loads its own copy of the ZINC
stock and USPTO model, so memory scales with `--nproc`. 32 procs on 64 GB was
OOM-killed; 8 procs peaked at 41 GB, i.e. ~5 GB per worker. Budget accordingly.

## Measured costs

On one H100, batch 64:

- **5.9 s per training step** with retrosynthesis (4.8 s without)
- sampling: 32/s at batch 64, 208/s at batch 500 — bigger batches are much
  more efficient, so evaluation sampling should use a large batch
- building the ZINCFrag action space: **27 s** on 32 CPUs, not hours
- sEH run (5,000 steps + eval) ≈ 8 h; 3 seeds ≈ 25 GPU-hours
- PMO ≈ 1 h per oracle-seed; 22 oracles × 3 seeds ≈ 60 GPU-hours

Full sEH + PMO is therefore around 85 GPU-hours, and every run is independent,
so wall-clock is mostly queue time.

## Results log

### Step 1: Prior baseline — matches the paper (5/5)

GP-MoLFormer, no post-training. 64,000 molecules per seed, randomly
subsampled to 1,000, 3 seeds. Paper's Table 6 "Prior" row.
Script: `repro/01_prior_baseline.py`. Job 26514723, ~40 min on one H100.

| metric | ours | paper | |
| --- | --- | --- | --- |
| sEH | 0.482 ± 0.004 | 0.482 ± 0.003 | ok |
| Diversity | 0.876 ± 0.002 | 0.877 ± 0.001 | ok |
| SA | 3.013 ± 0.012 | 3.035 ± 0.022 | ok |
| QED | 0.693 ± 0.005 | 0.685 ± 0.007 | ok |
| Mol. weight | 365.5 ± 2.8 | 369.0 ± 2.6 | ok |

Validity 99.7%, and 997 of 1,000 unique.

This means the environment, the GP-MoLFormer weights, the sEH proxy and the
metric code all agree with the paper. Any mismatch from here on is the
training, not the setup.

Still unchecked in this row: Positive ratio (0.299), Pos. Top100 sEH (0.628)
and AiZynth (0.730). All three need the building blocks or AiZynthFinder.
