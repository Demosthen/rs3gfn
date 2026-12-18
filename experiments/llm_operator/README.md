# LLM operator

S3-GFN refills its replay buffers with a genetic search. We swap that for
ChemDFM-R-14B and see whether it edits molecules better.

Three tasks: repair makes an unmakeable molecule makeable, crossover combines
two makeable molecules, break does the reverse of repair. The baseline in each
is the Jensen graph operator S3-GFN already uses (table 4).

Parents come from finished S3-GFN runs, so train the baseline first.

ChemDFM-R needs a newer transformers than requirements.txt pins:

    pip install -r requirements-chemdfm.txt

Download the weights first:

    bash setup/06_download_chemdfm.sh

Table 4, one job per task:

    mkdir -p logs
    sbatch experiments/llm_operator/compare_operators.sbatch

Table 5 puts repair inside training, six seeds per arm. It reads
`pools/repair_pool.smi`. Rebuild it with `build_pool.sbatch` if you need to.

    sbatch experiments/llm_operator/train_arms.sbatch
    python experiments/llm_operator/compare_arms.py

That prints four metrics. pos_top100_seh is the one the experiment is about:
repair rescues high-reward unmakeable molecules, so the reward of the top
makeable ones should move.

Results go to `results/`.
