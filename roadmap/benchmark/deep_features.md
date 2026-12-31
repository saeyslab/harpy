# Deep features from foundation models: roadmap

Date: 2026-12-31. Status: scope and order agreed, see [Decisions](#decisions). The [design](#design) is proposed and not
yet agreed, except for the [normalisation](#normalisation). A prototype covers the parts marked as tested, including
VirTues with its real weights on a GPU.

This document covers how Harpy can compute embeddings of cells and patches with foundation models for spatial
proteomics, such as VirTues and KRONOS, by reusing the tiles of `harpy.aggregation.DistributionAggregator`. Links to
the code are permalinks at cc5aa65.

## Goals and scope

1. **One engine for the models that work on cells and those that work on patches**, out of core, for images that do not
   fit in memory.
2. **No crops outside a task.** Crops are cut, batched and embedded in the same task, so that only embeddings leave it.
3. **Models as small adapters.** Adding a model should not require touching the engine.

Out of scope: training and fine-tuning, and shipping model weights with Harpy.

## Summary

The tile planner takes boxes. A box can be the window of a model as well as the bounding box of a cell, so the
planner works for both kinds of models without a change. What is new is the task that runs the model, and what
surrounds it: normalisation, resolution, marker names and the GPU.

| Step                                 | Serves                              | Status                             |
| ------------------------------------ | ----------------------------------- | ---------------------------------- |
| 1. Shared graph helpers              | all                                 | prototype used them as they are    |
| 2. Engine: grid windows, pooled      | VirTues, Nimbus                     | pooling tested with VirTues        |
| 3. VirTues adapter and preprocessing | VirTues; the preprocessing: all     | model, statistics tested; rest not |
| 4. One crop per cell, KRONOS adapter | KRONOS, CellSighter, DeepCell Types | extraction tested, stand-in model  |
| 5. Replace `featurize`               | all                                 | not started                        |
| 6. Patch embeddings without a mask   | Eva, KRONOS2                        | not started                        |

Order: as numbered. VirTues is the first model, so steps 1 to 3 come first. Step 6 needs steps 1 to 3, not 4 and 5.

## Decisions

- [x] **VirTues is the first model.** With the `sp31` weights, it is the only model here for which both code and weights
      were confirmed to be under a permissive licence. KRONOS v1, which `featurize` supports now, is deprecated.
- [x] **Patch embeddings without a mask are in scope** (Eva, KRONOS2), although their result is not per cell.
- [x] **The KRONOS background is fixed together with the new KRONOS adapter**, not before.
- [x] **No backward compatibility.** The API may break, and results may change where the calculation does.
- [x] **The user chooses the statistics of the normalisation**: those of the dataset, of the model or of each image, or
      their own. The default depends on the model. See [Normalisation](#normalisation).
- [x] **GPU work runs on the cluster**, as Slurm jobs, for example on the `gpu_short` partition.

## What the models need

| Type                     | Model          | Window                         | Role of the mask                                         | Output                                      |
| ------------------------ | -------------- | ------------------------------ | -------------------------------------------------------- | ------------------------------------------- |
| **A.** One crop per cell | KRONOS v1      | 64 px in its cell tutorial     | sets the pixels outside the cell to 0                    | one vector per cell, or per cell and marker |
|                          | CellSighter    | 60 px in its example config    | input: two channels, the cell and all cells              | class probabilities                         |
|                          | DeepCell Types | 32 px at 0.5 µm/px             | input: the cell, its neighbours and a distance transform | cell types; has an internal embedding       |
| **B.** Grid, then pooled | VirTues        | 128 px, stride 42, 8 px tokens | after the model: averages the tokens of each cell        | 16 × 16 tokens of 512 values                |
|                          | Nimbus         | tiles, 1024 px by default      | after the model: averages the pixels of each cell        | one value per pixel and marker              |
| **C.** Patches, no mask  | Eva            | 224 px                         | none                                                     | patch embeddings                            |
|                          | KRONOS2        | 256 px                         | none                                                     | 768 values per patch                        |

From the code and documentation of the models, see [Sources](#sources). KRONOS v1 can also embed patches, as type C.

## Where Harpy stands

`hp.tb.featurize` supports type A only, with the KRONOS function `harpy.utils.kronos_embedding`:

- **Every crop becomes part of a Dask array** of shape `(i, c, z, y, x)`, which is [rechunked into
  batches][old_rechunk] before the model runs. Writing the crops to disk is optional
  ([`store_intermediate`][store_intermediate], off by default). Crops overlap, so they are larger than the image: for
  the image of the [benchmark roadmap](roadmap.md) (19 channels, 1.4 million cells), crops of 64 × 64 pixels take
  218 GB, against 94 GB for the image.
- **The whole mask is [persisted][old_persist]**, with its overlap.
- **The model gets no mask**, so it cannot serve CellSighter or DeepCell Types.
- **The KRONOS model is [loaded again for every batch][kronos_load].**
- **The KRONOS background differs from the KRONOS tutorial.** The tutorial standardises first and then multiplies with
  the mask, so the background is 0. Harpy [removes the background from the crop][old_mask] first and [standardises
  after that][kronos_scale], so the background is `-mean / std` of each marker. The new adapter fixes this in
  [step 4](#4-one-crop-per-cell-kronos-adapter); KRONOS embeddings then differ from those of earlier versions.

## Design

### What is reused

| Part                                                                                             | Use                                                       | Change           |
| ------------------------------------------------------------------------------------------------ | --------------------------------------------------------- | ---------------- |
| [`compute_instance_boxes`][boxes]                                                                | cells and their bounding boxes                            | none             |
| [`assign_owner_chunks`][owner], [`plan_tiles`][plan_tiles]                                       | give every window to one chunk, and find the tile of each | none             |
| [`plan_cuts`][plan_cuts], [`tile_pieces`][tile_pieces], [`assemble_tile`][assemble]              | stitch a tile from its chunks                             | none             |
| [`_cut_tasks`][cut_tasks], [`_piece_inputs`][piece_inputs], [`_pieces_from_inputs`][pieces_from] | write the tasks                                           | move, see step 1 |
| [`_group_labels`][group_labels]                                                                  | which cells lie in a window, for type B                   | none             |

Not reused: the kernels of the statistics, `depth`, and one task per chunk of channels. These models attend over the
markers, so a task needs all channels of its tile.

### One task per tile

```text
chunks of the image and the mask
      │  whole, or cut pieces
      ▼
embed (tile t):  stitch the tile, all selected channels, and its mask
                 for each batch of windows:  cut ─> normalise ─> model
      │
      ├── type A: one vector per cell that the tile owns
      ├── type B: per cell in the tile, the sum of weight × token and the sum of weights ──> merge over the tiles
      └── type C: one vector per window that the tile owns
```

- **Types A and C.** Every window has one owner, so the results are only put in order.
- **Type B.** A cell can lie in windows of several tiles. The weight is the number of pixels that the cell and the token
  share, as VirTues does it. A weighted mean is exact to merge, as in `MomentAggregator`: add the sums, divide at the
  end.

### The adapter of a model

A sketch; the names are open:

```python
class WindowModel(Protocol):
    window: int  # pixels, at the resolution `mpp`
    mpp: float | None  # µm per pixel; None: use the image as it is
    placement: Literal["cell", "grid"]
    stride: int | None  # for "grid"
    output: Literal["window", "tokens"]  # one vector per window, or a grid of tokens to pool per cell

    def load(self, device: str) -> None: ...  # once per worker, not per batch

    def __call__(self, image: NDArray, mask: NDArray, ids: NDArray | None) -> NDArray:
        """`image` (b, c, y, x) and `mask` (b, y, x), with the labels in the mask; `ids` (b,) for "cell"."""
```

Type A is `"cell"` with `"window"`, type B `"grid"` with `"tokens"`, type C `"grid"` with `"window"`. The model gets the
labels, not a crop without its background, and each adapter uses them as its model expects: that also puts the KRONOS
masking in the right order.

### Normalisation

Statistics of a whole image or dataset cannot come from a crop, so a pass before the embedding computes them. The
models differ in which ones they expect:

- **VirTues** clips each channel at the 99th percentile of the image, takes `log1p`, standardises with the mean and
  standard deviation of the channel over the dataset, then blurs (3 × 3 pixels). Its tooling computes all of these on
  the pixels of the tissue only. No statistics of the training data come with the weights.
- **KRONOS** standardises with the mean and standard deviation of each marker in its training data. For a marker that
  is not among them, KRONOS2 says to compute them from your own data.

So the user can choose. A sketch; the names are open:

```python
stats = hp.tb.channel_statistics(sdata, image_name=[...], tissue=...)  # can be saved and used again
hp.tb.featurize(..., model=VirTues(), normalization="dataset")  # or "image", "model", or `stats`
```

| `normalization` | Mean and standard deviation                    | Use                                                                    |
| --------------- | ---------------------------------------------- | ---------------------------------------------------------------------- |
| `"dataset"`     | pooled over all images of the call             | default for VirTues                                                    |
| `"model"`       | those of the training data of the model        | default for KRONOS; an error for a model without them, such as VirTues |
| `"image"`       | of each image separately                       | can remove real differences between images, so never a default         |
| `stats`         | computed before, by `hp.tb.channel_statistics` | images that are added later, or a reference cohort                     |

This sets the mean and the standard deviation. Whether the percentile is per image, as for VirTues, is up to the
adapter.

Two rules:

1. **Store the statistics with the embeddings**, in the table, and warn when embeddings with different statistics are
   combined. Otherwise one call of `featurize` per image gives every image its own `"dataset"` statistics, without a
   message. [The test below](#normalisation-options-with-virtues) shows what mixing can cost.
2. **Compute them on the tissue**, not on all pixels. The user passes a tissue mask.

`DistributionAggregator` gives the percentile and `MomentAggregator` the mean and variance, both with the tissue mask as
labels. Tested: the percentiles of the VirTues example image equal those that VirTues ships with it; on synthetic
images, the mean and variance differ from NumPy's by less than 1e-6. Mean and variance pool exactly over images, from
the number of pixels, mean and variance of each.

For the blur to be exact at the edge of a window, the window needs a margin of 1 pixel.

### GPU

- Load the model once per worker process, and move batches, not tiles, to the GPU.
- Limit how many tasks use the GPU at once, separately from the number of Dask threads that read and stitch. With
  `dask.distributed` this can be a worker resource; with threads, a semaphore.
- Batches end at the border of a tile, so tiles with few cells give small batches. Measure whether that matters before
  solving it.
- `flash-attn`, which VirTues uses, has to be compiled. The prototype replaced the one function that VirTues takes from
  it with PyTorch's own `scaled_dot_product_attention`, which needs no extra package. Not yet compared with the real
  `flash-attn`.
- Inference sets the time: about 18 s per mm² on one L40S for VirTues, with 40 markers and a stride of 42, estimated from
  the run below. A large slide then takes hours on one GPU, so the stride and the use of several GPUs matter.

### Size of the result

Embeddings of 1.4 million cells take 2.9 GB for VirTues (512 values, float32), which fits in `.obsm`. KRONOS embeddings
per marker (384 values for each of 19 markers) take 41 GB. The engine should therefore be able to write to Zarr tile
by tile, and not only return an array in memory, as `featurize` does now.

## What the prototype gives

With the planner and the helpers of cc5aa65 unchanged.

### VirTues on a GPU

The `sp31` weights, on the example tissue in the VirTues repository: 697 × 597 pixels at 1 µm, 40 markers, 2,185 cells;
378 windows in 9 tiles, on one L40S.

- **The embeddings equal those of `compute_cell_tokens`**: the same cells, and a largest difference of 2e-6, where the
  standard deviation of the values is 0.99. Both used the replacement of `flash-attn`.
- **The time is the same**, about 12 s each, with 7.3 GiB of GPU memory at most.

### Normalisation options, with VirTues

The same tissue. A linear classifier predicts the six annotated cell categories from the embeddings, with five-fold cross
validation, repeated four times. Mean macro-F1:

| Mean and standard deviation of        | Trained and tested on this option | Trained on "whole dataset", tested on this option |
| ------------------------------------- | --------------------------------- | ------------------------------------------------- |
| the whole dataset (2,040 images)      | 0.72                              | 0.72                                              |
| this image                            | 0.72                              | 0.72                                              |
| none: only the percentile and `log1p` | 0.72                              | **0.62**                                          |

So what matters here is that embeddings that are used together are made with the same option. With the two halves of the
tissue as separate images, training on one and testing on the other, statistics of the dataset and of each half also
gave the same score within the uncertainty.

This is one tissue, whose means are close to those of its dataset: the median difference is 0.1 standard deviation.
For an image that differs more, `"image"` and `"dataset"` may give different results.

### Synthetic data, on the CPU

- **Type A, crops.** 1,497 crops of 64 × 64 pixels, compared with `extract_instances`: identical, with and without
  background, when centres are rounded as Harpy rounds them now. That rounding depends on `depth` for a centre on
  exactly .5. Rounding the centre itself moves those crops by one pixel: 9 of the 1,497. The engine rounds the centre
  itself, so that a crop does not depend on such a parameter.
- **Type B, pooling.** 300 windows in 12 tiles, compared with `compute_cell_tokens` of VirTues and the same stand-in
  encoder: the same cells, and a largest difference of 1.2e-7.
- **Time and memory of type A.** 6144 × 6144 pixels, 16 channels, uint16, 65,536 cells, 8 threads, read from Zarr, three
  runs each. The model is a mean per channel, so this measures the extraction. With a real model, inference may take
  most of the time, and the gain in time is then smaller.

  | Version         | Time        | Extra peak memory |
  | --------------- | ----------- | ----------------- |
  | `featurize` now | 15.6–16.1 s | 2.9–3.0 GiB       |
  | Prototype       | 4.1–4.3 s   | 1.5–1.6 GiB       |

Not tested: KRONOS and other models than VirTues, a large real image, several GPUs, rescaling, 3D and
`dask.distributed`.

## Tasks

### 1. Shared graph helpers

- [ ] Move the planner, and the helpers that write the cut tasks and their inputs, out of `aggregation/distribution`
      to a module that both the aggregator and the engine import. No change in behaviour.
- [ ] Coordinate with [change 1](roadmap.md#change-1-fewer-larger-tasks), which changes the same code. The engine needs
      all channels per tile, so it gains from reading channels in groups too.

### 2. Engine: grid windows, pooled

- [ ] Place windows on a grid with a stride, with a last row and column at the border, as VirTues does. Pad images
      smaller than a window with zeros.
- [ ] The embed task: batches, all selected channels, the mask with labels.
- [ ] Load the model once per worker, and limit how many tasks use the GPU at once.
- [ ] Pool tokens per cell, and merge over the tiles.
- [ ] Return an array in memory, or write to Zarr.

### 3. VirTues adapter and preprocessing

- [x] Arrange a machine with a GPU: the cluster has them, and Harpy's `.venv` works there as it is.
- [ ] `hp.tb.channel_statistics`: percentile, mean and standard deviation per channel on the tissue, pooled over images,
      in an object that can be saved.
- [ ] The `normalization` options. Store the statistics in the table, and warn when embeddings with different ones are
      combined.
- [ ] Decide where the tissue mask comes from when the user has none: VirTues thresholds the image (Otsu) and fills holes.
- [ ] Attention without `flash-attn`: compare the replacement with the real one, then drop the dependency or make it
      optional.
- [ ] Resolution: start with a requirement that the user passes a rescaled image and mask, with an error when the
      resolution is far off. Later, rescale in Harpy, the mask with nearest neighbour.
- [ ] Map channel names to UniProt IDs, and get their ESM-2 embeddings. Report the channels that are left out.
- [ ] The adapter, with the `sp31` weights as default. The stride of 42 encodes every pixel about 9 times
      ((128 / 42)²), so expose the stride, and measure what a larger one does to the embeddings and the time.

### 4. One crop per cell, KRONOS adapter

- [ ] Plan windows around the centres of cells; pad with zeros outside the image.
- [ ] KRONOS adapter: standardise first, then set the background to 0, as its tutorial does. This is the fix of the
      KRONOS background. Mention the change of the embeddings in the release notes.
- [ ] Remove `harpy.utils.kronos_embedding`.

### 5. Replace `featurize`

- [ ] `hp.tb.featurize` takes an adapter and runs the engine. Remove the parameters that lose their meaning, such as
      `depth`, `store_intermediate` and `embedding_dimension`.
- [ ] Offer an adapter that wraps a plain function, for a user's own model.
- [ ] Rebuild `extract_instances` on the tiles of the engine, so that Harpy has one way to cut crops. It stays, as
      training on crops needs it (`_vit_mae.py`), and so does `Featurizer.calculate_instance_statistics`, which uses it.
- [ ] Remove `Featurizer.featurize` and the crop code that nothing uses any more.

### 6. Patch embeddings without a mask

- [ ] Agree on how to store patches: a table needs an element to annotate, for example a grid of squares as shapes.
- [ ] Return one vector per window, without a mask; skip windows without tissue.
- [ ] Adapters for Eva and KRONOS2.

### Before merging into `main`

- [ ] Turn what is worth keeping of `scripts/deep_features` into tests: the comparison with `compute_cell_tokens` with a
      stand-in encoder, the crops, and the statistics on the tissue.
- [ ] **Remove `scripts/deep_features`**, and the links to it in this document.

## Checking each step

- **Step 1:** the existing tests of the aggregators, unchanged.
- **All steps from 2 on:** the same result for different chunk sizes, including cells that cross chunks and touch the
  border of the image.
- **Steps 2 and 3:** the same cells and embeddings as `compute_cell_tokens`, with a stand-in encoder in the test suite
  and with the real weights on a GPU, outside CI.
- **Step 3, normalisation:** the percentiles that VirTues ships for its example image; the same mean and variance for
  images pooled as for their pixels together; and the classifier test above on several images that differ more.
- **Step 4:** crops identical to those cut directly from the NumPy array; the same KRONOS embeddings as its cell
  phenotyping tutorial, on a few cells. Not the embeddings of `featurize` now, whose background differs.
- **Step 5:** the tests of `featurize` and `extract_instances`, rewritten for the new API.
- **Step 6:** the same embeddings as the model gives for the same patches, cut directly from the NumPy array.
- **Speed and memory:** the full image of the [benchmark roadmap](roadmap.md), with a real model on a GPU, and the time
  split into reading, stitching and inference.

## Dependencies and licences

Keep every model an optional dependency, imported only by its adapter, and let users download the weights themselves.

| Model          | Code                                | Weights                                       | To note                                                                                          |
| -------------- | ----------------------------------- | --------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| VirTues        | MIT                                 | `sp31`: MIT; `sp32` and `imc14`: CC BY-NC 4.0 | uses `flash-attn`, see [GPU](#gpu); pooling code assumes CUDA; needs ESM-2 embeddings per marker |
| KRONOS v1      | CC BY-NC-ND 4.0                     | the same, gated                               | deprecated: new access requests are no longer reviewed                                           |
| KRONOS2        | CC BY-NC-ND 4.0                     | the same, gated                               | training models on its outputs needs approval                                                    |
| Eva            | CC BY-NC 4.0                        | not checked                                   |                                                                                                  |
| Nimbus         | MIT                                 | not checked                                   | Python 3.9 to 3.11                                                                               |
| DeepCell Types | modified Apache 2.0, non-commercial | needs an access token                         |                                                                                                  |
| CellSighter    | no licence found                    | none found; trained per panel                 |                                                                                                  |

VirTues with the `sp31` weights is the only one here for which both code and weights were confirmed to be under a
permissive licence.

## Open questions

- [ ] How do the tests with real weights run regularly, given that CI has no GPU? By hand as a Slurm job, before a
      release?
- [ ] 3D: the models above are 2D. Embed one plane, or a projection?

## Sources

Read on 2026-12-31. The gated files of KRONOS and KRONOS2 could not be read.

- VirTues: [repository](https://github.com/bunnelab/virtues),
  [pooling per cell](https://github.com/bunnelab/virtues/blob/main/virtues/utils/cell_tokens.py),
  [normalisation](https://github.com/bunnelab/spora-io/blob/main/spora_io/utils/dataset/standardize.py),
  [its statistics](https://github.com/bunnelab/spora-io/blob/main/spora_io/utils/helpers/std.py),
  [weights](https://huggingface.co/bunnelab/virtues) and the
  [paper](https://www.nature.com/articles/s41586-026-10884-y) (of which only the
  [preprint](https://arxiv.org/abs/2501.06039) was consulted)
- KRONOS: [repository](https://github.com/mahmoodlab/KRONOS),
  [cell tutorial](https://github.com/mahmoodlab/KRONOS/blob/main/tutorials/utils/cell_phenotyping.py);
  [KRONOS2](https://huggingface.co/MahmoodLab/KRONOS2)
- [CellSighter](https://github.com/KerenLab/CellSighter),
  [DeepCell Types](https://github.com/vanvalenlab/deepcell-types), [Eva](https://github.com/YAndrewL/Eva),
  [Nimbus](https://github.com/angelolab/Nimbus-Inference)

The prototype and GPU scripts are in [`scripts/deep_features`](../../scripts/deep_features/README.md), with how to run
them. They are temporary, see [Before merging into `main`](#before-merging-into-main).

[boxes]: https://github.com/saeyslab/harpy/blob/cc5aa65/src/harpy/aggregation/distribution/_layout.py#L249
[owner]: https://github.com/saeyslab/harpy/blob/cc5aa65/src/harpy/aggregation/distribution/_layout.py#L303
[plan_tiles]: https://github.com/saeyslab/harpy/blob/cc5aa65/src/harpy/aggregation/distribution/_layout.py#L328
[plan_cuts]: https://github.com/saeyslab/harpy/blob/cc5aa65/src/harpy/aggregation/distribution/_layout.py#L409
[tile_pieces]: https://github.com/saeyslab/harpy/blob/cc5aa65/src/harpy/aggregation/distribution/_layout.py#L370
[assemble]: https://github.com/saeyslab/harpy/blob/cc5aa65/src/harpy/aggregation/distribution/_layout.py#L447
[cut_tasks]: https://github.com/saeyslab/harpy/blob/cc5aa65/src/harpy/aggregation/distribution/_aggregator.py#L766
[piece_inputs]: https://github.com/saeyslab/harpy/blob/cc5aa65/src/harpy/aggregation/distribution/_aggregator.py#L781
[pieces_from]: https://github.com/saeyslab/harpy/blob/cc5aa65/src/harpy/aggregation/distribution/_aggregator.py#L1055
[group_labels]: https://github.com/saeyslab/harpy/blob/cc5aa65/src/harpy/aggregation/_partials.py#L77
[store_intermediate]: https://github.com/saeyslab/harpy/blob/cc5aa65/src/harpy/table/featurization/_featurize.py#L248
[old_rechunk]: https://github.com/saeyslab/harpy/blob/cc5aa65/src/harpy/utils/_featurize.py#L285
[old_persist]: https://github.com/saeyslab/harpy/blob/cc5aa65/src/harpy/utils/_featurize.py#L913
[old_mask]: https://github.com/saeyslab/harpy/blob/cc5aa65/src/harpy/utils/_featurize.py#L1301
[kronos_load]: https://github.com/saeyslab/harpy/blob/cc5aa65/src/harpy/utils/_kronos.py#L143
[kronos_scale]: https://github.com/saeyslab/harpy/blob/cc5aa65/src/harpy/utils/_kronos.py#L138
