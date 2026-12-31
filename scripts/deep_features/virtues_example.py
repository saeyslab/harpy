"""VirTues and the example tissue of its repository, as setup.sh downloads them."""

import sys
import threading
from pathlib import Path

import dask
import dask.array as da
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import zarr
from window_tiles import embed_cells

TISSUE = "cords2024cancer_ocmzljpb_0001"
WINDOW, TOKEN = 128, 8
PADDING = 120  # as in the notebook of VirTues


def add_paths(work):
    """Make VirTues, its packages and the replacement of flash-attn importable, after everything in .venv."""
    shim = Path(__file__).parent / "flash_attn_shim"
    sys.path += [str(shim), str(work / "virtues"), str(work / "packages")]


def _load_npz(path):
    with np.load(path) as file:
        return file[file.files[0]]


class Example:
    """The image, masks and shipped statistics of the example tissue, for the markers with a UniProt id."""

    def __init__(self, work):
        root = work / "virtues/assets/example_dataset"
        channels = pd.read_parquet(root / "imc/channels.parquet")
        channels = channels[channels["uniprot_id"].notna()]
        self.uniprot_ids = channels["uniprot_id"].tolist()
        self.names = channels["channel_name"].tolist()
        image = zarr.open(root / f"imc/1_0mpp/images/{TISSUE}.ome.zarr", mode="r")["0"][:]
        self.image = image[channels.index.to_numpy()].astype(np.float32)
        self.labels = _load_npz(root / f"segmentations/1_0mpp/cell_masks/instances/{TISSUE}.npz").astype(np.int32)
        self.tissue = _load_npz(root / f"segmentations/1_0mpp/tissue_masks/{TISSUE}.npz").astype(bool)
        statistics = root / "imc/1_0mpp/standardization/quantile_clipping_log1p/uq_0.99_image"
        # one row per image of the dataset, and one row for the whole dataset
        self.percentiles = pd.read_parquet(statistics / "image_level_upper_quantiles.parquet")[self.names]
        self.percentile = self.percentiles.loc[TISSUE].to_numpy(np.float32)
        self.mean, self.std = (
            pd.read_parquet(statistics / f"global_level_{name}.parquet")[self.names].to_numpy(np.float32)[0]
            for name in ("means", "stds")
        )


def normalize(image, percentile, mean, std):
    """Pad, clip, take log1p, standardise and blur, as VirTues does."""

    def per_channel(values):
        return torch.from_numpy(np.array(values, dtype=np.float32))[:, None, None]

    x = F.pad(torch.from_numpy(image), (PADDING,) * 4)
    x = (torch.log1p(torch.minimum(x, per_channel(percentile))) - per_channel(mean)) / (per_channel(std) + 1e-8)
    kernel = torch.exp(-(torch.tensor([-1.0, 0.0, 1.0]) ** 2) / 2)
    kernel = torch.outer(kernel, kernel) / kernel.sum() ** 2
    return F.conv2d(F.pad(x[:, None], (1,) * 4, mode="reflect"), kernel[None, None])[:, 0]


class VirTues:
    """The model with the sp31 weights, on a GPU."""

    def __init__(self, work, uniprot_ids):
        add_paths(work)
        from safetensors.torch import load_file
        from virtues.modules.multiplex_virtues import MultiplexVirtues
        from virtues.utils.utils import load_marker_embedding_dict, load_marker_embeddings

        embeddings = work / "virtues/assets/example_dataset/marker_embeddings"
        self.model = MultiplexVirtues(prior_bias_embeddings=load_marker_embeddings(str(embeddings)))
        self.model.load_state_dict(load_file(work / "model.safetensors"))
        self.model = self.model.cuda().eval()
        index = load_marker_embedding_dict(str(embeddings))
        self.markers = torch.tensor([index[uniprot_id] for uniprot_id in uniprot_ids])
        self._lock = threading.Lock()  # one batch on the GPU at a time

    def encode(self, batch):
        """Encode windows of shape (b, c, 128, 128) as tokens of shape (b, 16, 16, 512)."""
        windows = [torch.from_numpy(window).cuda() for window in batch]
        with self._lock, torch.no_grad(), torch.amp.autocast("cuda"):
            output = self.model.encoder.forward_list(windows, [self.markers.cuda()] * len(windows), multiplex_mask=None)
            return torch.stack(list(output.patch_summary_tokens)).float().cpu().numpy()

    def embed(self, image, labels, chunk=300):
        """Embed the cells of `labels` in the normalised and padded `image`, on the tiles of the prototype."""
        from virtues.utils.cell_tokens import _get_uniform_crops

        _, starts = _get_uniform_crops(image[:1], stride=42)
        mask = da.from_array(np.pad(labels, PADDING), chunks=chunk)
        image = da.from_array(image.numpy(), chunks=(16, chunk, chunk))
        with dask.config.set(scheduler="threads", num_workers=4):
            return embed_cells(self.encode, image, mask, np.array(starts), WINDOW, TOKEN)
