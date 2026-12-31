"""Compare the prototype with `extract_instances`, with the pooling of VirTues and with NumPy, on synthetic data.

Usage: check_synthetic.py WORK_DIR, the folder of setup.sh
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import dask.array as da
import numpy as np
import torch
from loguru import logger
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import watershed
from window_tiles import channel_statistics, embed_cells, map_tiles, plan_windows, take_window

from harpy.aggregation import MomentAggregator
from harpy.utils._featurize import Featurizer

CROP, DEPTH = 64, 33
WINDOW, TOKEN, DIM = 128, 8, 32


def make_data():
    """Return an image of 5 channels of noise and a mask of about 1,500 touching cells."""
    rng = np.random.default_rng(0)
    height, width, n_cells = 700, 900, 1500
    seeds = np.zeros((height, width), dtype=np.int32)
    seeds[rng.integers(0, height, n_cells), rng.integers(0, width, n_cells)] = np.arange(1, n_cells + 1)
    distance = distance_transform_edt(seeds == 0)
    labels = watershed(distance, seeds, mask=distance < 11).astype(np.int32)
    return rng.integers(0, 60000, (5, height, width)).astype(np.uint16), labels


def check_crops(image, mask, remove_background):
    """Compare crops around the centres of cells with those of `extract_instances`."""
    featurizer = Featurizer(mask[None], image[:, None], run_on_gpu=False)
    ids, expected = featurizer.extract_instances(diameter=CROP, depth=DEPTH, remove_background=remove_background)
    order = np.argsort(ids)
    ids, expected = ids[order], expected.compute()[order][:, :, 0]
    (centers,) = MomentAggregator(mask_dask_array=mask[None]).aggregate_stats("center_of_mass", index=ids)
    centers = centers[[1, 2]].to_numpy()

    def crop(image_tile, mask_tile, starts, rows):
        crops = np.stack([take_window(image_tile, start, CROP) for start in starts])
        if remove_background:
            labels = np.stack([take_window(mask_tile, start, CROP) for start in starts])
            crops *= (labels == ids[rows][:, None, None])[:, None]
        return crops

    # np.rint rounds .5 to the even number, so the current code, which adds `depth` first, rounds some the other way
    roundings = {"centre": np.rint(centers), "centre + depth, as now": np.rint(centers + DEPTH) - DEPTH}
    for name, rounded in roundings.items():
        starts = rounded.astype(np.int64) - CROP // 2
        crops = np.empty_like(expected)
        for rows, result in map_tiles(crop, image, mask, plan_windows(starts, CROP, mask), starts):
            crops[rows] = result
        n_different = int((crops != expected).reshape(len(ids), -1).any(axis=1).sum())
        print(f"crops, {remove_background=}, rounding the {name}: {n_different} of {len(ids)} differ")


def check_pooling(image, mask, work):
    """Compare cell embeddings with those of `compute_cell_tokens`, for the same stand-in encoder."""
    source = (work / "virtues/virtues/utils/cell_tokens.py").read_text()
    virtues = ModuleType("cell_tokens")
    model_import = "from virtues.modules.multiplex_virtues import MultiplexVirtues"
    exec(source.replace(model_import, "MultiplexVirtues = object"), virtues.__dict__)
    n_channels = image.shape[0]
    weights = torch.randn(n_channels * TOKEN**2, DIM, generator=torch.Generator().manual_seed(0)) / 50

    def encode(batch):
        # tokens that depend on their position and on the whole window, as those of a transformer do
        patches = (batch / 60000).unfold(2, TOKEN, TOKEN).unfold(3, TOKEN, TOKEN).permute(0, 2, 3, 1, 4, 5)
        tokens = torch.tanh(patches.flatten(3) @ weights)
        return tokens + tokens.mean((1, 2), keepdim=True) * torch.arange(16)[None, :, None, None] / 16

    def forward_list(crops, channels, multiplex_mask=None):
        return SimpleNamespace(patch_summary_tokens=list(encode(torch.stack(crops))))

    model = SimpleNamespace(encoder=SimpleNamespace(forward_list=forward_list))
    pixels = torch.from_numpy(image.compute().astype(np.float32))
    ids, expected, _, starts = virtues.compute_cell_tokens(
        model, pixels, torch.arange(n_channels), mask.compute(), device="cpu"
    )
    starts = np.array(starts)
    labels, embeddings = embed_cells(
        lambda batch: encode(torch.from_numpy(batch.astype(np.float32))).numpy(), image, mask, starts, WINDOW, TOKEN
    )
    print(
        f"pooling, {len(starts)} windows: same cells {np.array_equal(labels, ids.numpy())}, "
        f"largest difference {np.abs(embeddings - expected.numpy()).max():.1e}"
    )


def check_statistics():
    """Compare the statistics on the tissue with NumPy."""
    rng = np.random.default_rng(0)
    tissue = np.zeros((1500, 1300), dtype=bool)
    tissue[100:1400, 200:1200] = True
    for dtype in (np.uint16, np.float32):
        image = rng.gamma(2, 900, (3, *tissue.shape)).astype(dtype)
        percentile, mean, std = channel_statistics(image, tissue)
        expected = np.quantile(image[:, tissue], 0.99, axis=1).astype(np.float32)
        pixels = np.log1p(np.minimum(image[:, tissue].astype(np.float32), expected[:, None])).astype(np.float64)
        print(
            f"statistics, {dtype.__name__}: largest difference of the percentile {np.abs(percentile - expected).max():.1e}, "
            f"mean {np.abs(mean - pixels.mean(axis=1)).max():.1e}, std {np.abs(std - pixels.std(axis=1)).max():.1e}"
        )


if __name__ == "__main__":
    logger.remove()
    pixels, labels = make_data()
    image, mask = da.from_array(pixels, chunks=(2, 256, 256)), da.from_array(labels, chunks=256)
    check_crops(image, mask, remove_background=True)
    check_crops(image, mask, remove_background=False)
    check_pooling(image, mask, Path(sys.argv[1]))
    check_statistics()
