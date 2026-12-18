# LLM generator

We use ChemDFM-R-14B as the generator and see whether its reasoning helps
molecular generation.

Five conditions: its own trace, the same trace sampled again, another sample's
trace, the first half of its own, and no trace at all (table 3).

ChemDFM-R needs a newer transformers than requirements.txt pins:

    pip install -r requirements-chemdfm.txt

Download the weights first:

    bash setup/06_download_chemdfm.sh

Then:

    mkdir -p logs
    sbatch experiments/llm_generator/trace_test.sbatch

Results go to `results/trace_test.json`.
