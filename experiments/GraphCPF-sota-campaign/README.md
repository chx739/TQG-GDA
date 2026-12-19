# GraphCPF SOTA campaign

The [locked design](docs/EXPERIMENT_DESIGN.md) covers both tracks. Each dataset has a separate plan under `datasets/`, a separate run directory and a sibling receipt directory. No real results have been generated.

Use the server's gda interpreter. The additional split and test dependencies live in a separate directory. To reproduce the validation environment in a fresh directory, install scikit-learn 1.7.2, joblib 1.6.0, cloudpickle 3.1.3, threadpoolctl 3.8.0 and pytest 9.2.0 into it.

```bash
export PYTHONPATH=/root/autodl-tmp/graphcpf-sota-deps
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py=/root/miniconda3/envs/gda/bin/python
"$py" -B -m pytest -v -p no:cacheprovider tests/test_sota.py
for ds in Mutagenicity NCI1 PROTEINS; do
  "$py" -B -m src.pipeline_sota preflight --dataset "$ds" \
    --raw-dir "/root/autodl-tmp/datasets/$ds" --work-dir "/root/autodl-tmp/graphcpf-sota-runs/$ds"
done
```

After review and authorization, use `./run.sh Mutagenicity 0 2` and `./run.sh NCI1 1 2` on idle cards. Run `./run.sh PROTEINS 0 2` when card 0 is free. The fourth positional argument overrides the default fresh work directory. For separate source batches, use the CLI stages in run.sh, replacing the run stage with disjoint `--sources` lists. Complete all four sources before freezing.

Source workers train with only their own shard and graph cache. Each destination worker can read the same source bank and one additional unlabeled graph cache. The two baseline policy entries duplicate the same E4 average. Each dataset has 600 challenger vectors plus 120 baseline vectors. Score and verify run in separate processes after the blind seal. Reports are under `reports/` inside the run directory.
