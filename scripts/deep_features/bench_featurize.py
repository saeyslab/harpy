"""Time and memory of `Featurizer.featurize` and of the prototype, with a trivial model.

Usage: bench_featurize.py WORK_DIR make|now|prototype
"""

import sys
import threading
import time
from pathlib import Path

import dask
import dask.array as da
import numpy as np
import psutil
from loguru import logger
from window_tiles import map_tiles, plan_windows, take_window

from harpy.aggregation import MomentAggregator
from harpy.utils._featurize import Featurizer

SIZE, N_CHANNELS, CHUNK = 6144, 16, 1024
CROP, BATCH, CELL = 64, 128, 24


def mean_model(batch, embedding_dimension=N_CHANNELS):
    """Return the mean per channel of crops of shape (b, c, z, y, x)."""
    return batch.reshape(*batch.shape[:2], -1).mean(axis=2, dtype=np.float32)


def make(path):
    """Write an image of noise, and a mask with a disk every 24 pixels."""
    chunks = (4, CHUNK, CHUNK)
    image = da.random.default_rng(0).integers(0, 60000, (N_CHANNELS, SIZE, SIZE), chunks=chunks, dtype=np.uint16)
    image.to_zarr(path, component="image", overwrite=True)
    y, x = np.mgrid[:CELL, :CELL]
    disk = ((y - 11) ** 2 + (x - 11) ** 2 < 100).astype(np.int32)
    ids = np.arange(1, (SIZE // CELL) ** 2 + 1).reshape(SIZE // CELL, -1)
    da.from_array(np.kron(ids, disk).astype(np.int32), chunks=CHUNK).to_zarr(path, component="mask", overwrite=True)
    print(
        f"{ids.size} cells, image {image.nbytes / 2**30:.1f} GiB, crops {ids.size * N_CHANNELS * CROP**2 / 2**29:.1f} GiB"
    )


def run_now(image, mask):
    """Embed with the current code."""
    featurizer = Featurizer(mask[None], image[:, None], run_on_gpu=False)
    ids, embeddings = featurizer.featurize(
        embedding_dimension=N_CHANNELS, diameter=CROP, depth=CROP // 2 + 1, model=mean_model, batch_size=BATCH
    )
    return ids, embeddings.compute()


def run_prototype(image, mask):
    """Embed on the tiles."""
    ids = np.unique(
        np.concatenate(dask.compute(*[dask.delayed(np.unique)(block) for block in mask.to_delayed().ravel()]))
    )
    ids = ids[ids != 0]
    (centers,) = MomentAggregator(mask_dask_array=mask[None]).aggregate_stats("center_of_mass", index=ids)
    starts = np.rint(centers[[1, 2]].to_numpy()).astype(np.int64) - CROP // 2

    def embed(image_tile, mask_tile, tile_starts, rows):
        out = []
        for i in range(0, len(tile_starts), BATCH):
            batch = tile_starts[i : i + BATCH]
            crops = np.empty((len(batch), N_CHANNELS, 1, CROP, CROP), dtype=image_tile.dtype)
            for j, (start, instance) in enumerate(zip(batch, ids[rows[i : i + BATCH]], strict=True)):
                inside = take_window(mask_tile, start, CROP) == instance
                crops[j, :, 0] = take_window(image_tile, start, CROP) * inside
            out.append(mean_model(crops))
        return np.concatenate(out)

    embeddings = np.empty((ids.size, N_CHANNELS), dtype=np.float32)
    for rows, result in map_tiles(embed, image, mask, plan_windows(starts, CROP, mask), starts):
        embeddings[rows] = result
    return ids, embeddings


def main(work, mode):
    """Run one mode, and print its time, extra peak memory and a checksum."""
    path = str(work / "bench.zarr")
    if mode == "make":
        make(path)
        return
    image, mask = da.from_zarr(path, component="image"), da.from_zarr(path, component="mask")
    # compile the kernels first
    small = da.from_array(np.kron(np.arange(1, 5).reshape(2, 2), np.ones((8, 8), dtype=np.int32)), chunks=8)
    MomentAggregator(mask_dask_array=small[None]).aggregate_stats("center_of_mass")

    process, done = psutil.Process(), threading.Event()
    before = peak = process.memory_info().rss

    def watch():
        nonlocal peak
        while not done.wait(0.01):
            peak = max(peak, process.memory_info().rss)

    threading.Thread(target=watch, daemon=True).start()
    start = time.perf_counter()
    with dask.config.set(scheduler="threads", num_workers=8):
        ids, embeddings = {"now": run_now, "prototype": run_prototype}[mode](image, mask)
    seconds = time.perf_counter() - start
    done.set()
    checksum = embeddings[np.argsort(ids)].astype(np.float64).sum()
    print(f"{mode}: {seconds:.1f} s, extra peak memory {(peak - before) / 2**30:.2f} GiB, checksum {checksum:.3f}")


if __name__ == "__main__":
    logger.remove()
    main(Path(sys.argv[1]), sys.argv[2])
