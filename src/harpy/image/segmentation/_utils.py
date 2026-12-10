from __future__ import annotations

import warnings
from copy import deepcopy

import dask
import dask.array as da
import numpy as np
import scipy
from dask.array import Array
from dask.array.overlap import ensure_minimum_chunksize
from loguru import logger as log
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components
from sklearn import metrics as sk_metrics

_SEG_DTYPE = np.uint32


def _rechunk_overlap(
    x: Array,
    depth: dict[int, int],
    chunks: str | int | tuple[int, ...] | None = None,
    allow_adjust_depth: bool = True,
) -> Array:
    # rechunk, so that we ensure minimum overlap

    assert len(depth) == x.ndim, (
        f"Please provide depth value for every dimension of x ({x.ndim}). Provided depth was '{depth}'"
    )

    if chunks is not None:
        x = x.rechunk(chunks)

    # rechunk if new chunks are needed to fit depth in every chunk,
    # this allows us to send allow_rechunk=False with map_overlap,
    # and have control of chunk sizes of input dask array and output dask array

    for i in range(len(depth)):
        if depth[i] != 0:
            if depth[i] > x.chunksize[i]:
                if allow_adjust_depth:
                    log.warning(
                        f"Depth for dimension {i} exceeds chunk size. Adjusting to a quarter of chunk size: {x.chunksize[i] / 4}"
                    )
                    depth[i] = int(x.chunksize[i] // 4)
                else:
                    raise ValueError(
                        f"Depth for dimension {i} exceeds chunk size. Consider increasing the chunksize or decreasing depth."
                    )

    new_chunks = tuple(ensure_minimum_chunksize(size + 1, c) for size, c in zip(depth.values(), x.chunks, strict=True))

    x = x.rechunk(new_chunks)  # this is a no-op if x.chunks == new_chunks

    return x


def _clean_up_masks(
    block: NDArray,
    block_id: tuple[int, int, int],
    block_info,
    depth: dict[int, int],
) -> NDArray:
    total_blocks = block_info[0]["num-chunks"]
    assert total_blocks[0] == 1, (
        "Dask arrays chunked in z dimension are not supported. Please only chunk in y and x dimensions."
    )
    total_blocks = total_blocks[1:]
    assert depth[0] == 0, "Depth not equal to 0 in z dimension is currently not supported."
    assert len(depth) == 3, "Please provide depth values for z,y and x."
    depth = deepcopy(depth)
    total_blocks = deepcopy(total_blocks)

    # remove z-dimension from depth
    depth[0] = depth[1]
    depth[1] = depth[2]
    del depth[2]

    # get the 'inside' region of the block, i.e. the original chunk without depth appended
    y_start, y_stop = depth[0], block.shape[1] - depth[0]
    x_start, x_stop = depth[1], block.shape[2] - depth[1]

    assert block_id[0] == 0, (
        "Dask arrays chunked in z dimension are not supported. Please only chunk in y and x dimensions."
    )
    block_id = block_id[1:]

    # get indices of all adjacent blocks
    adjacent_blocks = _get_ajdacent_block_ids(block_id, total_blocks)

    # get all masks id's that cross the boundary of original chunk (without depth appended)
    # masks that are on the boundary of the larger array (e.g. y==depth[0] axis are skipped)

    crossing_masks = set()

    if block_id[0] != 0:
        crossing_masks.update(np.unique(block[:, depth[0], :]))
    if block_id[1] != 0:
        crossing_masks.update(np.unique(block[:, :, depth[1]]))
    if block_id[0] != total_blocks[0] - 1:
        crossing_masks.update(np.unique(block[:, block.shape[1] - depth[0], :]))
    if block_id[1] != total_blocks[1] - 1:
        crossing_masks.update(np.unique(block[:, :, block.shape[2] - depth[1]]))

    def calculate_area(crd, mask_position):
        return np.sum(
            (crd[0] <= mask_position[0])
            & (mask_position[0] < crd[1])
            & (crd[2] <= mask_position[1])
            & (mask_position[1] < crd[3])
        )

    masks_to_reset = []
    for mask_label in crossing_masks:
        if mask_label == 0:
            continue
        mask_position = np.where(block == mask_label)
        # not interested in which z-slice these mask_positions are
        mask_position = mask_position[1:]

        inside_region = calculate_area((y_start, y_stop, x_start, x_stop), mask_position)

        for adjacent_block_id in adjacent_blocks:
            crd = _calculate_boundary_adjacent_block(block.shape[1:], depth, block_id, adjacent_block_id)

            outside_region = calculate_area(crd, mask_position)

            # if intersection with mask and region outside chunk is bigger than inside region, set values of chunk to 0 for this masks.
            # For edge case where inside region and outside region is the same, it will be assigned to both chunks.
            # Note that is better that both chunks claim the masks, than that no chunks are claiming the mask.
            if outside_region > inside_region:
                masks_to_reset.append(mask_label)
                break

    mask = np.isin(block, masks_to_reset)
    block[mask] = 0

    # Set all masks that are fully outside the region to zero, they will be covered by other chunks
    subset = block[:, depth[0] : block.shape[1] - depth[0], depth[1] : block.shape[2] - depth[1]]
    # Unique masks gives you all masks that are in 'original' array (i.e. without depth added)
    unique_masks = np.unique(subset)

    # Create a mask for labels that are NOT in the subset
    mask = ~np.isin(block, unique_masks)
    block[mask] = 0

    return block


def _merge_masks(
    array: NDArray,
    _depth: dict[int, int],
    num_blocks: tuple[int, int, int],
    block_id: tuple[int, int, int],
) -> NDArray:
    # helper function to merge the chunks

    assert num_blocks[0] == 1, (
        "Dask arrays chunked in z dimension are not supported. Please only chunk in y and x dimensions."
    )

    assert _depth[0] == 0, "Depth not equal to 0 in z dimension is currently not supported."
    assert len(_depth) == 3, "Please provide depth values for z,y and x."

    new_array = array[:, _depth[1] * 2 : -_depth[1] * 2, _depth[2] * 2 : -_depth[2] * 2]
    # y,x
    # upper ( y, x+1 )
    if block_id[2] + 1 != num_blocks[2]:
        overlap = array[:, _depth[1] * 2 : -_depth[1] * 2, -_depth[2] :]
        sliced_new_array = new_array[
            :,
            :,
            -_depth[2] :,
        ]
        non_zero_mask = (sliced_new_array == 0) & (overlap != 0)
        new_array[
            :,
            :,
            -_depth[2] :,
        ] = np.where(
            non_zero_mask,
            overlap,
            sliced_new_array,
        )
    # upper right ( y+1, x+1 )
    if block_id[1] + 1 != num_blocks[1] and block_id[2] + 1 != num_blocks[2]:
        overlap = array[:, -_depth[1] :, -_depth[2] :]
        sliced_new_array = new_array[
            :,
            -_depth[1] :,
            -_depth[2] :,
        ]
        non_zero_mask = (sliced_new_array == 0) & (overlap != 0)
        new_array[
            :,
            -_depth[1] :,
            -_depth[2] :,
        ] = np.where(
            non_zero_mask,
            overlap,
            sliced_new_array,
        )
    # right ( y+1, x )
    if block_id[1] + 1 != num_blocks[1]:
        overlap = array[:, -_depth[1] :, _depth[2] * 2 : -_depth[2] * 2]
        sliced_new_array = new_array[:, -_depth[1] :, :]
        non_zero_mask = (sliced_new_array == 0) & (overlap != 0)
        new_array[:, -_depth[1] :, :] = np.where(non_zero_mask, overlap, sliced_new_array)
    # under right ( y+1, x-1 )
    if block_id[1] + 1 != num_blocks[1] and block_id[2] != 0:
        overlap = array[:, -_depth[1] :, : _depth[2]]
        sliced_new_array = new_array[
            :,
            -_depth[1] :,
            : _depth[2],
        ]
        non_zero_mask = (sliced_new_array == 0) & (overlap != 0)
        new_array[
            :,
            -_depth[1] :,
            : _depth[2],
        ] = np.where(
            non_zero_mask,
            overlap,
            sliced_new_array,
        )
    # lower ( y, x-1 )
    if block_id[2] != 0:
        overlap = array[:, _depth[1] * 2 : -_depth[1] * 2, : _depth[2]]
        sliced_new_array = new_array[
            :,
            :,
            : _depth[2],
        ]
        non_zero_mask = (sliced_new_array == 0) & (overlap != 0)
        new_array[
            :,
            :,
            : _depth[2],
        ] = np.where(
            non_zero_mask,
            overlap,
            sliced_new_array,
        )
    # lower left ( y-1, x-1 )
    if block_id[1] != 0 and block_id[2] != 0:
        overlap = array[:, : _depth[1], : _depth[2]]
        sliced_new_array = new_array[
            :,
            : _depth[1],
            : _depth[2],
        ]
        non_zero_mask = (sliced_new_array == 0) & (overlap != 0)
        new_array[
            :,
            : _depth[1],
            : _depth[2],
        ] = np.where(
            non_zero_mask,
            overlap,
            sliced_new_array,
        )
    #  left ( y-1, x )
    if block_id[1] != 0:
        overlap = array[:, : _depth[1], _depth[2] * 2 : -_depth[2] * 2]
        sliced_new_array = new_array[
            :,
            : _depth[1],
            :,
        ]
        non_zero_mask = (sliced_new_array == 0) & (overlap != 0)
        new_array[
            :,
            : _depth[1],
            :,
        ] = np.where(non_zero_mask, overlap, sliced_new_array)
    # upper left ( y-1, x+1 )
    if block_id[1] != 0 and block_id[2] + 1 != num_blocks[2]:
        overlap = array[:, : _depth[1], -_depth[2] :]
        sliced_new_array = new_array[
            :,
            : _depth[1],
            -_depth[2] :,
        ]
        non_zero_mask = (sliced_new_array == 0) & (overlap != 0)
        new_array[
            :,
            : _depth[1],
            -_depth[2] :,
        ] = np.where(
            non_zero_mask,
            overlap,
            sliced_new_array,
        )

    return new_array


def _check_boundary(boundary: str) -> None:
    valid_boundaries = ["reflect", "periodic", "nearest"]

    if boundary not in valid_boundaries:
        raise ValueError(f"'{boundary}' is not a valid boundary. It must be one of {valid_boundaries}.")


def _add_depth_to_chunks_size(chunks: tuple[tuple[int, ...], ...], depth: dict[int, int, int]):
    result = []
    for i, item in enumerate(chunks):
        if i in depth:  # check if there's a corresponding depth value
            result.append(tuple(x + depth[i] * 2 for x in item))
        else:
            result.append(item)
    return tuple(result)


def _substract_depth_from_chunks_size(chunks: tuple[tuple[int, ...], ...], depth: dict[int, int]):
    result = []
    for i, item in enumerate(chunks):
        if i in depth:  # check if there's a corresponding depth value
            result.append(tuple(x - depth[i] * 2 for x in item))
        else:
            result.append(item)
    return tuple(result)


def _get_ajdacent_block_ids(block_id, total_blocks):
    y, x = block_id
    max_y, max_x = total_blocks

    potential_neighbors = [
        (y - 1, x - 1),  # top-left
        (y, x - 1),  # top
        (y + 1, x - 1),  # top-right
        (y - 1, x),  # left
        (y + 1, x),  # right
        (y - 1, x + 1),  # bottom-left
        (y, x + 1),  # bottom
        (y + 1, x + 1),  # bottom-right
    ]

    # Filter out neighbors that have negative IDs or exceed the total number of blocks
    neighbors = [neighbor for neighbor in potential_neighbors if 0 <= neighbor[0] < max_y and 0 <= neighbor[1] < max_x]
    return neighbors


def _calculate_boundary_adjacent_block(chunk_shape, depth, block_id, adjacent_block_id):
    if adjacent_block_id[0] > block_id[0]:
        y_start = chunk_shape[0] - depth[0]
        y_stop = chunk_shape[0]
    elif adjacent_block_id[0] == block_id[0]:
        y_start = depth[0]
        y_stop = chunk_shape[0] - depth[0]
    else:
        y_start = 0
        y_stop = depth[0]

    if adjacent_block_id[1] > block_id[1]:
        x_start = chunk_shape[1] - depth[1]
        x_stop = chunk_shape[1]
    elif adjacent_block_id[1] == block_id[1]:
        x_start = depth[1]
        x_stop = chunk_shape[1] - depth[1]
    else:
        x_start = 0
        x_stop = depth[1]

    return (y_start, y_stop, x_start, x_stop)


def _get_block_position(
    chunks: tuple[tuple[int, ...], ...], block_id: tuple[int, int, int]
) -> tuple[int, int, int, int]:
    """
    Given a block structure of a 4D Dask array and a block ID, return the start and stop positions in the full array for that block for the 1st (y) and 2nd (x) dimension.

    Parameters
    ----------
    block_structure: A tuple of tuples, where each inner tuple
                            represents the sizes of the blocks in that dimension.
    block_id: A tuple representing the position of the block in the
                     block structure.

    Returns
    -------
    A tuple (y_start, y_stop, x_start, x_stop)
    """
    y_structure, x_structure = chunks[1], chunks[2]
    _, i, j, _ = block_id

    y_start = sum(y_structure[:i])
    y_stop = y_start + y_structure[i]

    x_start = sum(x_structure[:j])
    x_stop = x_start + x_structure[j]

    return y_start, y_stop, x_start, x_stop


def _link_labels(block_labeled: Array, depth, iou_threshold: float = 1) -> Array:
    """
    Link labels

    Find the pairs of labels that match across block borders, group them into
    connected components, and relabel each block so that every component takes
    its smallest label. Labels that are not linked to another label keep their
    value, and the result keeps the dtype of `block_labeled`.

    Only the linked labels enter the graph and the mapping, so memory and time
    grow with the number of linked labels, not with the largest label value.
    """
    label_pairs = _linked_label_pairs(block_labeled, depth, iou_threshold)
    mapping = dask.delayed(_linked_label_mapping)(label_pairs)
    return da.map_blocks(_relabel_block, block_labeled, mapping=mapping, dtype=block_labeled.dtype)


def _linked_label_mapping(label_pairs: NDArray) -> tuple[NDArray, NDArray]:
    """
    Map each linked label to the smallest label of its connected component.

    `label_pairs` is a `(2, n_pairs)` array of labels that match across block
    borders. Returns `from_labels`, sorted, and `to_labels`, holding only the
    labels whose value changes; all other labels keep their value.

    The graph has one node per linked label, not one per label value, so its
    size does not depend on the largest label value. For example, with the pairs
    `(9, 9)`, `(70, 30)` and `(30, 50)`:

    - the pair `(9, 9)` links a label to itself and is dropped;
    - the linked labels `[30, 50, 70]` become nodes `[0, 1, 2]`, with edges
      `(2, 0)` and `(0, 1)`;
    - the three nodes form one component, whose smallest node, `0`, is label `30`;
    - the result is `from_labels = [50, 70]` and `to_labels = [30, 30]`.
    """
    label_pairs = np.asarray(label_pairs)
    # A label linked to itself keeps its value.
    label_pairs = label_pairs[:, label_pairs[0] != label_pairs[1]]
    if label_pairs.shape[1] == 0:
        empty = np.empty(0, dtype=label_pairs.dtype)
        return empty, empty

    # One node per linked label, in increasing label order.
    linked_labels, nodes = np.unique(label_pairs.ravel(), return_inverse=True)
    nodes = nodes.reshape(label_pairs.shape)
    label_groups = scipy.sparse.coo_matrix(
        (np.ones(nodes.shape[1]), (nodes[0], nodes[1])),
        shape=(linked_labels.size, linked_labels.size),
    ).tocsr()
    to_labels = linked_labels[_smallest_label_per_component(label_groups)]
    changed = to_labels != linked_labels
    return linked_labels[changed], to_labels[changed]


def _relabel_block(block: NDArray, mapping: tuple[NDArray, NDArray]) -> NDArray:
    """
    Relabel the pixels of one block whose label is in `from_labels` to the matching label in `to_labels`.

    Pixels with any other label keep it. `np.searchsorted` finds where each
    label would sit in the sorted `from_labels`; comparing the label found there
    with the pixel's label tells whether the pixel's label is linked, as in
    `harpy.image.segmentation._merge_masks._merge_candidate_into_priority_block`.
    """
    from_labels, to_labels = mapping
    if from_labels.size == 0:
        return block

    result = block.copy()
    foreground = block > 0
    values = block[foreground]
    positions = np.searchsorted(from_labels, values)
    # Labels above the largest linked label get a position past the end.
    positions[positions >= from_labels.size] = 0
    linked = from_labels[positions] == values
    values[linked] = to_labels[positions[linked]]
    result[foreground] = values
    return result


def _smallest_label_per_component(label_groups: scipy.sparse.csr_matrix) -> NDArray:
    """
    Map each node to the smallest node of its connected component.

    `label_groups` is an adjacency matrix with one node per label, in increasing
    label order, and an edge between two labels that were linked across a chunk
    border. The smallest node of a component is then its smallest label.

    Labels must keep their values unless they are linked: for example,
    `harpy.im.expand_labels` keeps the ids of the labels it expands, so that
    expanded label `k` still belongs to label `k`. The component numbers of
    `scipy.sparse.csgraph.connected_components` do not keep them. It walks the
    nodes `0, 1, 2, ...` and gives each node it has not reached yet the next
    free number, so one linked pair renumbers every label after it.

    For example, take labels `0` to `6`, where labels `2` and `4` were linked:

    - `connected_components` returns `components = [0, 1, 2, 3, 2, 4, 5]`, where
      `components[k]` is the number of the component that label `k` belongs to.
      Using these numbers as labels joins `4` into `2`, as intended, but also
      maps `5 -> 4` and `6 -> 5`, although `5` and `6` were not linked to
      anything.
    - `np.unique(components, return_index=True)` returns, for each component,
      the first node in it, which is its smallest label:
      `smallest_label = [0, 1, 2, 3, 5, 6]`.
    - `smallest_label[components] = [0, 1, 2, 3, 2, 5, 6]`: label `4` takes the
      smallest label of its component, `2`, and all other labels keep their
      value.

    Indexing `smallest_label` with `components` works because the components
    are numbered `0` to `n_components - 1` without gaps.
    """
    _, components = connected_components(label_groups, directed=False)
    # `np.unique` returns, for each component, the first node in it, which is its smallest label.
    _, smallest_label = np.unique(components, return_index=True)
    return smallest_label[components]


def _across_block_iou_delayed(face, axis, iou_threshold):
    """Delayed version of :func:`_across_block_label_grouping`."""
    _across_block_label_grouping_ = dask.delayed(_across_block_label_iou)
    grouped = _across_block_label_grouping_(face, axis, iou_threshold)
    # The pairs hold labels of `face`, so they have its dtype.
    return da.from_delayed(grouped, shape=(2, np.nan), dtype=face.dtype)


def _across_block_label_iou(face, axis, iou_threshold):
    unique = np.unique(face)
    face0, face1 = np.split(face, 2, axis)

    warnings.filterwarnings("ignore", message="A single label was found in 'y_true' and 'y_pred'")
    intersection = sk_metrics.confusion_matrix(face0.reshape(-1), face1.reshape(-1), labels=unique)
    sum0 = intersection.sum(axis=0, keepdims=True)
    sum1 = intersection.sum(axis=1, keepdims=True)

    # Note that sum0 and sum1 broadcast to square matrix size.
    union = sum0 + sum1 - intersection

    # Ignore errors with divide by zero, which the np.where sets to zero.
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(intersection > 0, intersection / union, 0)

    labels0, labels1 = np.nonzero(iou >= iou_threshold)

    labels0_orig = unique[labels0]
    labels1_orig = unique[labels1]
    grouped = np.stack([labels0_orig, labels1_orig])

    valid = np.all(grouped != 0, axis=0)  # Discard any mappings with bg pixels
    return grouped[:, valid]


def get_slices_and_axes(chunks, shape, depth):
    ndim = len(shape)
    depth = da.overlap.coerce_depth(ndim, depth)
    slices = da.core.slices_from_chunks(chunks)
    slices_and_axes = []
    for ax in range(ndim):
        for sl in slices:
            if sl[ax].stop == shape[ax]:
                continue
            slice_to_append = list(sl)
            slice_to_append[ax] = slice(sl[ax].stop - 2 * depth[ax], sl[ax].stop + 2 * depth[ax])
            slices_and_axes.append((tuple(slice_to_append), ax))
    return slices_and_axes


def _linked_label_pairs(labels: Array, depth, iou_threshold: float) -> Array:
    """
    Find the pairs of labels that match across block borders.

    Around every block border, the labels computed by the blocks on both sides
    are compared, and two labels whose IoU is at least `iou_threshold` form a
    pair (see :func:`_across_block_label_iou`). Returns a `(2, n_pairs)` array
    in the dtype of `labels`.
    """
    all_mappings = [da.empty((2, 0), dtype=labels.dtype, chunks=1)]
    for face_slice, axis in get_slices_and_axes(labels.chunks, labels.shape, depth):
        all_mappings.append(_across_block_iou_delayed(labels[face_slice], axis, iou_threshold))
    return da.concatenate(all_mappings, axis=1)
