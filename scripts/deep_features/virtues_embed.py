"""Embed the cells of the example tissue with VirTues, on a GPU.

Usage: virtues_embed.py WORK_DIR verify|options|halves
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from virtues_example import PADDING, Example, VirTues, normalize
from window_tiles import channel_statistics


def verify(example, model, work):
    """Compare the embeddings on the tiles with those of `compute_cell_tokens`."""
    from virtues.utils.cell_tokens import compute_cell_tokens

    percentile, _, _ = channel_statistics(example.image, example.tissue)
    print(f"percentile, largest difference with VirTues: {np.abs(percentile - example.percentile).max():.1e}")
    image = normalize(example.image, example.percentile, example.mean, example.std)
    start = time.perf_counter()
    ids, embeddings = model.embed(image, example.labels)
    middle = time.perf_counter()
    expected_ids, expected, _, starts = compute_cell_tokens(
        model.model, image, model.markers, np.pad(example.labels, PADDING)
    )
    end = time.perf_counter()
    expected = expected.float().numpy()
    print(
        f"{len(starts)} windows, {ids.size} cells: same cells {np.array_equal(ids, expected_ids.numpy())}, "
        f"largest difference {np.abs(embeddings - expected).max():.1e}, std of the values {expected.std():.2f}"
    )
    print(
        f"tiles {middle - start:.1f} s, VirTues {end - middle:.1f} s, "
        f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
    )


def options(example, model, work):
    """Write the embeddings for each normalisation option to options.npz."""
    _, mean, std = channel_statistics(example.image, example.tissue)
    typical = np.median(example.percentiles.to_numpy(np.float32), axis=0)
    statistics = {
        "dataset": (example.percentile, example.mean, example.std),
        "image": (example.percentile, mean, std),
        "none": (example.percentile, np.zeros_like(mean), np.ones_like(std)),
        "dataset, also percentile": (typical, example.mean, example.std),
    }
    out = {}
    for name, values in statistics.items():
        out["ids"], out[name] = model.embed(normalize(example.image, *values), example.labels)
    np.savez(work / "options.npz", **out)
    distance = np.abs(mean - example.mean) / example.std
    print(
        f"mean of the image against the dataset, in std: median {np.median(distance):.2f}, largest {distance.max():.2f}"
    )


def halves(example, model, work):
    """Write the embeddings of each half, with the mean and std of the dataset and its own, to halves.npz."""
    middle = example.image.shape[1] // 2
    out = {}
    for i, rows in enumerate((slice(None, middle), slice(middle, None))):
        image, labels = example.image[:, rows], example.labels[rows]
        percentile, mean, std = channel_statistics(image, example.tissue[rows])
        for name, values in {"dataset": (example.mean, example.std), "own": (mean, std)}.items():
            out[f"ids{i}"], out[f"{name}{i}"] = model.embed(normalize(image, percentile, *values), labels)
    np.savez(work / "halves.npz", **out)


if __name__ == "__main__":
    logger.remove()
    work = Path(sys.argv[1])
    example = Example(work)
    print(f"image {example.image.shape}, {np.unique(example.labels).size - 1} cells")
    {"verify": verify, "options": options, "halves": halves}[sys.argv[2]](
        example, VirTues(work, example.uniprot_ids), work
    )
