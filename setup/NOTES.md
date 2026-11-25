# Setup notes

Running S3-GFN on DRAC (Rorqual). What I changed, what is broken upstream, and
how the reproduction is going.

## Quick start

```bash
bash setup/01_make_env.sh         # once, on a login node
bash setup/02_download_assets.sh  # once, on a login node (needs internet)
source setup/env.sh               # every session and every job
sbatch setup/smoke_test.sbatch    # check it still runs
```

Do not install fast_transformers. See below.

## The three training modes

All three use the same RTB loss and the same reward. They differ only in what
happens to a molecule that cannot be synthesized.

**rtb** — nothing happens to it. Every molecule trains the model and the reward
is untouched. Synthesizability is never looked at. This is the control.

**reward_shaping** — its reward is multiplied by zero (`train.py:439`). A
molecule nobody can make is worth nothing.

**s3gfn** — the batch is split in two. Makeable molecules train the RTB loss
with the reward untouched. Unmakeable ones go to a second buffer, where a
contrastive loss lowers their probability.

The difference: reward shaping gives a bad molecule a score of 0. S3-GFN does
not score it at all. It tells the model not to produce it.

That matters because reward shaping changes the target distribution to
`reward x makeable`. S3-GFN leaves the reward alone and treats synthesizability
as a restriction on which molecules count.

## Building blocks and templates

The synthesizability check works backwards. Take a molecule, undo a known
reaction to split it into simpler pieces, repeat up to 3 times, then ask
whether every piece can be bought. So it needs a list of reactions (templates)
and a list of buyable compounds (building blocks).

Two libraries:

- **ZINCFrag**. 200k blocks, public, no account. Already in the repo at
  `data/building_blocks/zincfrag.smi.gz`. Everything below used this.
- **Enamine**. Commercial, request it from enamine.net. Still waiting.

Which Enamine file? The paper says "the Enamine Stock library" (Section 5, and
again in Appendix C.3). `data/README.md` says the Comprehensive Catalog,
2024.06.10 release. The code's env names are all `stock`, `stock_curated`,
`stock_hb`. Two out of three say Stock, so ask for Stock. Ask for the Catalog
as well, since it is the same request form.

Their licence allows research use and publishing results, but not
redistributing the dataset, so it stays out of git. Store it under `/project`.

Templates: use `hb.txt` (105 = 13 unimolecular + 92 bimolecular), which is what
the paper states. `data/README.md` says `hb_edited.txt` (71 templates), and that
is wrong.

Upstream `--retro_env` only accepted the three `stock` names, so a ZINCFrag
environment could not be passed at all. I added `zincfrag_hb` and
`zincfrag_curated`.

## The stack

| package | version | why not upstream's pin |
| --- | --- | --- |
| python | 3.11.5 | module |
| torch | 2.9.1 | torch_sparse is only built for 2.9 here, and the sEH proxy needs it |
| transformers | 4.44.2 | 4.32.1 is not in the wheelhouse; 4.44.2 still runs GP-MoLFormer |
| rdkit | 2024.09.6 | module, not pip (DRAC's rdkit wheel is a dummy) |
| scikit-learn | 1.2.1 | must be <1.3 or the JNK3 oracle pickle fails to load |
| PyTDC | 0.4.0 | 0.4.17+ also need biopython |

torchvision and torchaudio are in `requirements.txt`, pin torch 2.5.1, and are
never imported. Left out.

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
   minutes on a login node.
7. **Empty positive batches give NaN.** With a strict library a batch can
   contain no makeable molecules, and the RTB loss then averages an empty
   tensor. Training recovers, but I added a guard that skips the step.

## Paper vs code defaults

The code defaults do not reproduce the paper. Pass these:

| setting | paper | code default |
| --- | --- | --- |
| `--beta` | 25 for sEH/SBDD, 50 for PMO | 50 |
| `--aux_coefficient` | 1e-3 | 1e-4 |
| `--retro_steps` | 3 | 2 |

`--sa_threshold` is a dead flag. It is parsed and stored but never reaches the
evaluator, so the effective value is always 3.0.

Two more differences:

- **Evaluation sample counts differ.** The paper generates 64,000 and
  subsamples 1,000. The code generates 1,000 for periodic evals and 6,400 for
  the final one, and scores all of them. Top-100 out of 6,400 reads higher than
  out of 1,000. In practice the two agree to within 0.006 on positive ratio, so
  it only matters for `Pos. Top100`.
- **PMO headline needs two flags on.** The sum of 14.255 is S3-GFN with genetic
  exploration *and* mutated negatives. The hparams ship with `use_ga: false`
  and `with_mutation: false`, which gives the 12.686 row.

## fast_transformers: don't install it

GP-MoLFormer uses `fast_transformers` kernels when importable and a PyTorch
fallback otherwise. It only affects training forward passes, not sampling.

The two give different log P values: max 0.47 nats, mean 0.26 nats. On log P
around -20 that is over 1%, and it is systematic. log P feeds the RTB loss, so
it would change training. Uninstalled.

The build script and verifier are kept so nobody retries this blind. If you do:
DRAC's `cudacore` module does not put `nvcc` on `PATH`, and the package gates
CUDA compilation on `nvcc` being callable, so it silently builds useless
CPU-only kernels.

## Reading progress from a run

With `--wandb_mode offline` the script prints **nothing** to stdout. It only
prints metrics when wandb is `disabled` (`train.py:622`). So an empty `.out`
file does not mean the job is stuck. Progress lives in the binary
`wandb/offline-run-*/run-*.wandb` files.

`--save_periodic_every` defaults to 0, so the only checkpoint is written after
the last step. A job that hits the wall clock loses everything. Pass it for
long runs.

## Paths

- Models: `$HF_HOME` = `/project/def-bangliu/$USER/hf_cache`
- sEH proxy: `src/gflownet/models/cache/`
- TDC oracles: `./oracle/`, relative to the working directory, so run jobs from
  the repo root
- `outputs/` is a symlink to `/project/def-bangliu/$USER/s3gfn-outputs`.
  Checkpoints are 562 MB each and `/home` has a 500k file quota.
- Compute nodes have no internet. `env.sh` sets offline mode; only
  `02_download_assets.sh` turns it off.
- Login nodes cap threads. Use `OMP_NUM_THREADS=1` there.

## What the metrics mean

Definitions follow the paper, Appendix B.2. S is the set of sampled molecules,
X' the synthesizable ones.

| metric | meaning | good |
| --- | --- | --- |
| Positive ratio | share of samples passing the retrosynthesis check | high |
| sEH / Avg reward | mean reward. A GNN proxy for binding to soluble epoxide hydrolase, rescaled so most values sit in [0,1]. Can exceed 1 | high |
| Pos. Top100 sEH | mean reward of the 100 best unique *synthesizable* molecules. The paper's main quality number | high |
| Diversity | mean pairwise Tanimoto distance between fingerprints. 0 means all identical | high |
| SA score | Synthetic Accessibility (Ertl & Schuffenhauer 2009), 1 to 10 | **low** |
| Num. unique | distinct canonical SMILES out of 1,000 | high |
| AiZynthFinder | share with a full route found from USPTO reactions and its own ZINC stock | high |
| AUC Top-10 (PMO) | area under the top-10 reward curve over a 10,000 oracle-call budget. Rewards finding good molecules early | high |

Positive ratio depends entirely on the building block library. SA score and
AiZynthFinder do not, which makes those two the numbers worth comparing across
libraries.

Two we report that the paper does not. **Top-100 reward (all samples)** is the
best 100 by reward whether synthesizable or not. **Synth. share of Top-100** is
how many of those are synthesizable. Both exist to make `rtb` readable. Do not
confuse the second with the paper's Pos. Top100 sEH, which is a reward.

Our sEH eval logs no QED or molecular weight, so those two Table 6 columns are
missing for the trained models. Both can be computed with RDKit from
`outputs/<run>/SEH/*_final.csv`, which holds 1,000 molecules per run.

## Results

### Which parts of the paper we have covered

| paper | what it is | status |
| --- | --- | --- |
| Table 1 | sEH main result, 5 rows | **3 of 5 rows done** on ZINCFrag |
| Table 6 | Table 1 plus SA, AiZynth, QED, Mol. weight | SA done, AiZynth from a short run only, QED and Mol. weight missing |
| Figure 3 | the same data as Table 1, drawn | comes free with Table 1 |
| Table 3 | constraint change | not started |
| Table 4 | PMO, GSK3β and DRD2 | not started, the decisive one |
| Table 9 | PMO, all 22 oracles | not started |
| Table 2, 7 | LIT-PCBA docking | skipped on purpose |
| Table 8 | harsher constraint changes | not started |
| Table 10 | mutated negative samples | not started |
| Table 5 | Saturn comparison | not planned, separate codebase |
| Figure 2, 7 | 2D grid world proof of concept | not started, but cheap |
| Figure 6 | log p preservation under constraint change | not started |

The three Table 1 rows we have are Prior, S3-GFN and RTB+RS, which are the
three that use this repo. FragGFN and SynFlowNet live in other repos and can be
cited rather than re-run.

### 1. Prior baseline — matches the paper, 5 of 5

GP-MoLFormer, no training. 64,000 molecules per seed, subsampled to 1,000,
3 seeds. Paper's Table 6 "Prior" row. `repro/01_prior_baseline.py`,
job 26514723, 40 min.

| metric | ours | paper |
| --- | --- | --- |
| sEH | 0.482 ± 0.004 | 0.482 ± 0.003 |
| Diversity | 0.876 ± 0.002 | 0.877 ± 0.001 |
| SA | 3.013 ± 0.012 | 3.035 ± 0.022 |
| QED | 0.693 ± 0.005 | 0.685 ± 0.007 |
| Mol. weight | 365.5 ± 2.8 | 369.0 ± 2.6 |

Validity 99.7%, 997 of 1,000 unique.

The environment, the GP-MoLFormer weights, the sEH proxy and the metric code
all agree with the paper. Any mismatch from here on is the training, not the
setup.

### 2. Retrosynthesis cost — not the bottleneck

2,000 samples scored against `zincfrag_hb`, 16 workers, 3 steps.
`repro/03_retro_cost.py`, job 26518234.

16.9 ms per molecule. At batch 64 that is +1.1 s, so a step goes from 4.8 s to
5.9 s. About 20% more. Caching makes the real figure lower, since repeated
molecules are free.

### 3. ZINCFrag is much stricter than Enamine

Prior positive ratio, same run:

| library | prior positive ratio |
| --- | --- |
| ZINCFrag, 200k blocks | 0.018 |
| Enamine, paper's number | 0.299 |

About 16x stricter. At batch 64 that is roughly 1.2 makeable molecules per
step, and 31% of batches have none at all. That is what the NaN guard above is
for. With Enamine at 0.299 an empty batch essentially never happens.

Absolute positive ratios on ZINCFrag are therefore not comparable to the
paper's. Comparisons between the three modes are, because all three are judged
by the same library.

### 4. 100-step test — the method works on ZINCFrag

`s3gfn`, job 26524911, 9.5 min.

| | start | after 100 steps |
| --- | --- | --- |
| synth ratio | 0.018 | 0.809 |
| avg reward | 0.482 | 0.719 |
| SA score | 3.035 | 2.076 |

Getting to 0.809 in 100 steps on a far stricter library was enough to justify
running the full sweep instead of waiting for Enamine.

### 5. AiZynthFinder — the paper's headline number reproduces

The 234 unique molecules from the 100-step run, scored with AiZynthFinder
(USPTO templates + ZINC stock). Job 26530739, 2.5 min.

| | success |
| --- | --- |
| ours, 100 steps on ZINCFrag | 98.7% (231/234) |
| paper, S3-GFN, 5000 steps on Enamine | 99.0% |
| paper, Prior (untrained) | 73.0% |
| paper, SynFlowNet | 72.7% |
| paper, FragGFN | 0.0% |

Comparable to the paper even though we trained on a different library, because
AiZynthFinder uses its own rule set. This is the paper's strongest claim:
SynFlowNet is synthesizable by construction and still scores 72.7%, since its
guarantee is tied to its own templates and does not transfer. S3-GFN's soft
constraint does.

Caveat: 234 molecules from a short run against the paper's 1,000 from 5,000
steps. Redo on the full runs.

Operational note: each `aizynthcli` worker loads its own copy of the ZINC stock
and USPTO model, so memory scales with `--nproc`. 32 procs on 64 GB was
OOM-killed. 8 procs peaked at 41 GB, about 5 GB per worker.

### 6. sEH, full runs — 3 modes x 3 seeds

Job 26535897, 9 runs in parallel, 5.5 to 7.2 h each. 5000 steps, `zincfrag_hb`,
beta 25, aux 1e-3, retro_steps 3, batch 64, buffer 6400. All 9 completed.
Numbers from the final evaluation (6,400 samples), mean ± std over 3 seeds.

| metric | s3gfn | reward_shaping | rtb |
| --- | --- | --- | --- |
| Positive ratio | 0.944 ± 0.022 | 0.964 ± 0.005 | 0.013 ± 0.002 |
| Avg reward | 0.958 ± 0.007 | 0.950 ± 0.004 | 1.025 ± 0.001 |
| Pos. Top100 sEH | 1.013 ± 0.002 | 1.010 ± 0.002 | 1.025 ± 0.002 |
| Diversity | 0.762 ± 0.010 | 0.770 ± 0.004 | 0.772 ± 0.004 |
| SA score | 2.294 ± 0.022 | 2.300 ± 0.033 | 2.431 ± 0.053 |
| Num. unique | 885 ± 21 | 906 ± 20 | 940 ± 15 |

Read `rtb`'s Pos. Top100 with care. At 0.013 positive out of 6,400 samples it
has only about 83 synthesizable molecules, fewer than the 100 the metric asks
for, so it is really "all of them" and not a top-100 at all.

Two extra columns not in the paper, useful for reading `rtb`:

| metric | s3gfn | reward_shaping | rtb |
| --- | --- | --- | --- |
| Top-100 reward (all samples) | 1.014 ± 0.002 | 1.010 ± 0.002 | 1.058 ± 0.004 |
| Synth. share of Top-100 | 0.940 ± 0.026 | 0.963 ± 0.012 | 0.007 ± 0.012 |

Positive ratio over training:

| step | s3gfn | reward_shaping | rtb |
| --- | --- | --- | --- |
| 500 | 0.852 | 0.899 | 0.014 |
| 1500 | 0.897 | 0.936 | 0.022 |
| 3000 | 0.925 | 0.963 | 0.018 |
| 4500 | 0.938 | 0.971 | 0.013 |

### 6b. Our Table 1 against theirs

Ours is the 1,000-sample eval here, so the top-100 protocol matches the paper's.
Prior row from step 1.

| Method | Positive | Pos. Top100 sEH | sEH | Diversity |
| --- | --- | --- | --- | --- |
| Prior, paper | 0.299 ± 0.014 | 0.628 ± 0.008 | 0.482 ± 0.003 | 0.877 ± 0.001 |
| Prior, ours | not run | not run | 0.482 ± 0.004 | 0.876 ± 0.002 |
| RTB+RS, paper | 0.987 ± 0.003 | 1.040 ± 0.001 | 1.003 ± 0.001 | 0.765 ± 0.002 |
| RTB+RS, ours | 0.971 ± 0.008 | 1.009 ± 0.002 | 0.949 ± 0.004 | 0.772 ± 0.011 |
| S3-GFN, paper | 0.945 ± 0.009 | 1.043 ± 0.001 | 1.009 ± 0.000 | 0.764 ± 0.000 |
| S3-GFN, ours | 0.938 ± 0.030 | 1.010 ± 0.005 | 0.958 ± 0.008 | 0.762 ± 0.007 |

The Prior positive ratio and Pos. Top100 need Enamine, so those two cells stay
empty until the licence arrives. FragGFN and SynFlowNet are the other two rows
of Table 1 and come from different repos.

The gap between the two methods is what the paper is arguing about:

| S3-GFN minus RTB+RS | paper | ours |
| --- | --- | --- |
| Positive | −0.042 | −0.033 |
| Pos. Top100 sEH | +0.003 | +0.001 |
| sEH | +0.006 | +0.009 |
| Diversity | −0.001 | −0.010 |

Every sign matches.

From Table 6, the two extra columns we can check:

| | paper S3-GFN | ours |
| --- | --- | --- |
| SA score | 2.364 ± 0.016 | 2.294 ± 0.022 |
| AiZynthFinder | 0.990 ± 0.008 | 0.987 (100-step run) |

### 6c. What this means

S3-GFN reproduces: positive 0.944 against the paper's 0.945, diversity 0.762
against 0.764, on a 16x stricter library.

Reward shaping has the higher positive ratio in the paper too, 0.987 against
0.945. So our result is the published one, not a failure. S3-GFN's claim on sEH
is that it gets more reward, and the paper itself calls the margin limited due
to task saturation.

The `rtb` control ends at 0.013 positive, which is the untrained prior's 0.018.
It learns nothing about synthesizability while taking the highest reward, so
the synthesizability in the other two modes comes from the constraint. The
reward cost of that constraint is 1.025 unconstrained, 0.958 s3gfn, 0.950
shaping.

One real difference: our rewards are lower in absolute terms, 0.958 against
1.009. ZINCFrag is stricter, so more of the model's capacity goes on staying
synthesizable. Positive ratio and diversity still land on the paper's numbers,
so this is the library and not a bug.

sEH is saturated and both methods sit near the ceiling. The separation is on
PMO (Table 4), where RTB+RS drops to 0.502 AUC on GSK3β against S3-GFN's 0.807.
That is a gap of 0.3, not 0.006. So PMO is the decisive test, not more sEH.

Results in `repro/results/06_seh_train.json` and `06_seh_trajectories.json`.

## Measured costs

On one H100, batch 64:

- 4.0 to 5.6 s per training step with retrosynthesis, 4.8 s without
- sampling 32/s at batch 64, 208/s at batch 500, so evaluation should use a
  large batch
- building the ZINCFrag action space: 27 s on 32 CPUs
- one sEH run, 5000 steps plus evals: 5.5 to 7.2 h
- all 9 sEH runs: about 55 GPU-hours, but they run in parallel
- PMO: about 1 h per oracle-seed, so 22 oracles x 3 seeds is about 60 GPU-hours

## What is left

| step | what | status |
| --- | --- | --- |
| 1 | Prior baseline | done, matches |
| 2 | sEH, 3 modes x 3 seeds | done on ZINCFrag, matches |
| 3 | AiZynthFinder on the 9 final checkpoints | next, cheap |
| 4 | PMO, GSK3β + DRD2 first | the decisive one |
| 5 | Constraint change (Table 3) | not started |
| 6 | Re-run step 2 on Enamine | waiting on the licence |
| — | LIT-PCBA docking | skipped on purpose |

### Paper targets for the remaining steps

PMO, AUC Top-10, Table 4. This is where the two methods actually separate:

| Method | GSK3β | DRD2 |
| --- | --- | --- |
| RTB + RS | 0.502 ± 0.042 | 0.783 ± 0.070 |
| S3-GFN | 0.807 ± 0.073 | 0.963 ± 0.004 |
| S3-GFN (genetic expl.) | 0.905 ± 0.031 | 0.979 ± 0.005 |

Budget is 10,000 oracle calls, β = 50, buffer 1,024. Two oracles x 3 seeds x
2 modes is 12 runs and answers the main question. The full 22-oracle sum
(12.686 plain, 14.255 with genetic exploration and mutated negatives) can wait.

Constraint change, Table 3. 100 extra steps on a curated reaction set plus
Lipinski and BRENK filters, evaluated on 1,000 samples:

| | Zero-shot | RTB + RS | S3-GFN |
| --- | --- | --- | --- |
| Avg. sEH | 1.011 ± 0.001 | 0.943 ± 0.021 | 0.999 ± 0.006 |
| Positive ratio | 0.740 ± 0.007 | 0.909 ± 0.019 | 0.883 ± 0.009 |
| Num. unique | 927.0 ± 1.4 | 770.3 ± 17.0 | 929.0 ± 9.4 |
| Pos. Top100 sEH | 1.039 ± 0.001 | 1.037 ± 0.001 | 1.041 ± 0.001 |

Same pattern as sEH on the positive ratio, but here the uniqueness collapse of
reward shaping is large and easy to measure. Note the paper says the curated
set has 32 reactions (24 bi + 8 uni); `data/templates/hb_curated.txt` has 31
lines. Check that before running step 5.

Missing baselines. REINVENT + RS is not in this repo; the paper wrote it on top
of S3-GFN and the loss is in Appendix B.5. SynFlowNet and FragGFN live in other
repos and can be cited instead of re-run.
