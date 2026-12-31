# Prototype scripts for deep features

**Temporary. Remove this folder before the feature is merged into `main`.** What is worth keeping becomes a test in
`src/harpy/_tests` first.

These scripts gave the results in [`roadmap/benchmark/deep_features.md`](../../roadmap/benchmark/deep_features.md). They
import private functions of `harpy.aggregation`, and were written against cc5aa65: a refactor there can break them.

| Script                     | What it does                                                                         | Needs           |
| -------------------------- | ------------------------------------------------------------------------------------ | --------------- |
| `window_tiles.py`          | the prototype: windows of a model on the tiles of `DistributionAggregator`           | imported only   |
| `check_synthetic.py`       | crops against `extract_instances`, pooling against VirTues, statistics against NumPy | `setup.sh`      |
| `bench_featurize.py`       | time and memory of `featurize` now and of the prototype                              |                 |
| `virtues_example.py`       | loads VirTues and its example tissue                                                 | imported only   |
| `virtues_embed.py verify`  | embeddings of VirTues on the tiles, against `compute_cell_tokens`                    | `setup.sh`, GPU |
| `virtues_embed.py options` | embeddings for each normalisation option                                             | `setup.sh`, GPU |
| `virtues_embed.py halves`  | embeddings of the two halves of the tissue as separate images                        | `setup.sh`, GPU |
| `virtues_classify.py`      | the classifier test on the embeddings of `options` and `halves`                      | both of those   |
| `flash_attn_shim/`         | the one function VirTues takes from `flash-attn`, with the attention of PyTorch      | imported only   |

Run from the root of the repository. Downloads and results go to a folder of your choice, outside the repository. `.venv`
is not changed:

```bash
WORK=/data/tmp/$USER/deep_features
scripts/deep_features/setup.sh $WORK  # VirTues at a fixed commit, its sp31 weights (MIT), a few packages; about 300 MB

.venv/bin/python scripts/deep_features/check_synthetic.py $WORK
.venv/bin/python scripts/deep_features/bench_featurize.py $WORK make
.venv/bin/python scripts/deep_features/bench_featurize.py $WORK now
.venv/bin/python scripts/deep_features/bench_featurize.py $WORK prototype

# on a GPU of the cluster, about a minute each; they can run at the same time
scripts/deep_features/gpu.sh .venv/bin/python scripts/deep_features/virtues_embed.py $WORK verify
scripts/deep_features/gpu.sh .venv/bin/python scripts/deep_features/virtues_embed.py $WORK options
scripts/deep_features/gpu.sh .venv/bin/python scripts/deep_features/virtues_embed.py $WORK halves
OMP_NUM_THREADS=1 .venv/bin/python scripts/deep_features/virtues_classify.py $WORK
```
