"""Group the FOVs of a CosMx sample into tissue sections, by single linkage on the distances between FOVs.

:func:`_group_fovs` is the entry point: it returns the groups in mosaic order, sections first, then stray
sections, with the messages to log. The preview places each group in a mosaic of its own.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from harpy.io._cosmx._models import _CosmxFovPosition

# A group of fewer than min_section_fovs FOVs joins a section only across less than this fraction of the
# section gap; further away, it is a stray section. In #299, fragments of a section join it across at most
# 0.06 of the section gap, and the one stray lies at 0.63.
_STRAY_FRACTION = 0.25
# Below this margin, defined in the docstring of _section_grouping, the sections are hard to tell from
# gaps inside a section, and the grouping is logged with a warning.
_MARGIN_WARNING = 2.0


@dataclass(frozen=True)
class _FovGrouping:
    """The FOV groups of one sample, in mosaic order, with the messages to log.

    Attributes
    ----------
    groups
        Sorted FOV numbers of each group: the sections first, then the stray sections.
    diagnostics
        Messages to log at info level.
    warnings
        Messages to log as warnings.
    """

    groups: tuple[tuple[int, ...], ...]
    diagnostics: tuple[str, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class _Merge:
    """One merge of single linkage: its gap, the two FOVs it joins, and the FOV counts of their groups."""

    gap: float
    fov_a: int
    fov_b: int
    size_a: int
    size_b: int


class _UnionFind:
    """Groups of FOVs that are merged one pair at a time."""

    def __init__(self, fovs: tuple[int, ...]) -> None:
        self._parent = {fov: fov for fov in fovs}
        self._size = dict.fromkeys(fovs, 1)

    def find(self, fov: int) -> int:
        while self._parent[fov] != fov:
            self._parent[fov] = self._parent[self._parent[fov]]
            fov = self._parent[fov]
        return fov

    def size(self, fov: int) -> int:
        return self._size[self.find(fov)]

    def union(self, fov_a: int, fov_b: int) -> None:
        root_a, root_b = self.find(fov_a), self.find(fov_b)
        if root_a == root_b:
            return
        if self._size[root_a] < self._size[root_b]:
            root_a, root_b = root_b, root_a
        self._parent[root_b] = root_a
        self._size[root_a] += self._size[root_b]

    def groups(self) -> list[tuple[int, ...]]:
        members: dict[int, list[int]] = {}
        for fov in self._parent:
            members.setdefault(self.find(fov), []).append(fov)
        return [tuple(sorted(group)) for group in members.values()]


def _group_fovs(
    positions: Mapping[int, _CosmxFovPosition],
    *,
    tile_shape: tuple[int, int],
    sections: int,
    min_section_fovs: int,
) -> _FovGrouping:
    """Group the FOVs of one sample into ``sections`` sections, by single linkage.

    The distance between two FOVs is the edge-to-edge distance between their
    rectangles: 0 when they touch or overlap, also at a corner; the gap along
    one axis when they overlap along the other; and the distance between their
    nearest corners otherwise; see :func:`_fov_distances`. Single linkage
    merges the two closest groups, repeatedly, in the order of the gap, then
    of the two FOV numbers.

    With ``sections=1``, all FOVs form one group. The diagnostics report the
    largest gap bridged and how to change the grouping.

    With ``sections`` of 2 or more, a group of at least ``min_section_fovs``
    FOVs is a section candidate. The ``sections - 1`` largest merges of two
    candidates are the gaps between sections; the smallest of them is the
    section gap. The merges below the section gap are then repeated, except
    that a merge involving a group of fewer than ``min_section_fovs`` FOVs is
    refused when its gap is at least ``_STRAY_FRACTION`` times the section gap.
    The groups of at least ``min_section_fovs`` FOVs are the sections, the
    others stray sections.

    For example, with ``sections=2`` and ``min_section_fovs=5``::

        ┌──┬──┬──┐  ┌──┬──┐  ┌──┐                     ┌──┬──┬──┬──┐
        │ 1│ 2│ 3│  │ 4│ 5│  │ 6│                     │ 8│ 9│10│11│
        └──┴──┴──┘  └──┴──┘  └──┘                     ├──┼──┼──┴──┘
                                 ◄── section gap ──►  │12│13│
                                                      └──┴──┘
                   ┌──┐
                   │ 7│
                   └──┘

        mosaic 1   section         FOVs 1-6: FOVs 1-3 and 4-5 join across a hole,
                                   and the fragment 6 joins FOV 5, both across
                                   well under a quarter of the section gap,
                                   _STRAY_FRACTION.
        mosaic 2   section         FOVs 8-13.
        mosaic 3   stray section   FOV 7: fewer than min_section_fovs FOVs, and
                                   further from section 1 than a quarter of the
                                   section gap.

    The margin, the section gap over the largest gap bridged inside any
    section, here 2,150 / 150 px, the hole between FOVs 3 and 4, is logged,
    with a warning below ``_MARGIN_WARNING``; see :func:`_section_grouping`.
    Like any single linkage, the grouping chains: a line of FOVs running
    between two sections joins them; the margin shows how close a sample is
    to that.

    Parameters
    ----------
    positions
        Top-left position of each FOV, keyed by FOV number, in source pixels.
    tile_shape
        Common FOV shape as ``(height, width)``, in source pixels.
    sections
        Number of tissue sections, at least 1.
    min_section_fovs
        Smallest number of FOVs of a section, at least 1.

    Returns
    -------
    _FovGrouping
        The groups, sections first, each by decreasing FOV count, then top-most
        and left-most position, and the messages to log.

    Raises
    ------
    ValueError
        If ``sections`` or ``min_section_fovs`` is not a positive integer, if
        the FOVs cannot form ``sections`` sections of at least
        ``min_section_fovs`` FOVs, if the sections would touch, or if the
        grouping does not give exactly ``sections`` sections.
    """
    for name, value in (("sections", sections), ("min_section_fovs", min_section_fovs)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"CosMx {name} must be a positive integer, found {value!r}.")
    if not positions:
        return _FovGrouping(groups=(), diagnostics=(), warnings=())

    fovs = tuple(sorted(positions))
    distances = _fov_distances(positions, fovs, tile_shape=tile_shape)
    merges = _single_linkage_merges(fovs, distances)
    if sections == 1:
        diagnostic = _one_section_diagnostic(
            positions, fovs, merges, tile_shape=tile_shape, min_section_fovs=min_section_fovs
        )
        return _FovGrouping(groups=(fovs,), diagnostics=(diagnostic,), warnings=())
    return _section_grouping(positions, fovs, distances, merges, sections=sections, min_section_fovs=min_section_fovs)


def _fov_distances(
    positions: Mapping[int, _CosmxFovPosition],
    fovs: tuple[int, ...],
    *,
    tile_shape: tuple[int, int],
) -> np.ndarray:
    """Return the edge-to-edge distances between the FOV rectangles, in the order of ``fovs``.

    The distance between two FOVs is the shortest distance between their
    rectangles. ``gap_x`` is the space between them along x, 0 when they
    overlap or touch along x; ``gap_y`` likewise along y::

        side by side           diagonal                    touching, also at a corner

        ┌───┐   ┌───┐          ┌───┐                       ┌───┐
        │ a │   │ b │          │ a │                       │ a │
        └───┘   └───┘          └───┘·                      └───┼───┐
             ◄─►                     ·.                        │ b │
            gap_x                      ·┌───┐                  └───┘
                                        │ b │
                                        └───┘

        distance: gap_x        distance: √(gap_x² + gap_y²),   distance: 0
                               between the nearest corners

    All FOVs share ``tile_shape``, so the gap along x is
    ``max(0, |x_a − x_b| − width)``, and along y likewise with ``height``.
    """
    height, width = tile_shape
    x = np.array([positions[fov].x_px for fov in fovs], dtype=np.float64)
    y = np.array([positions[fov].y_px for fov in fovs], dtype=np.float64)
    gap_x = np.maximum(0.0, np.abs(x[:, None] - x[None, :]) - width)
    gap_y = np.maximum(0.0, np.abs(y[:, None] - y[None, :]) - height)
    return np.hypot(gap_x, gap_y)


def _single_linkage_merges(fovs: tuple[int, ...], distances: np.ndarray) -> tuple[_Merge, ...]:
    """Return the merges of single linkage, in increasing order of gap.

    They are the edges of a minimum spanning tree of the FOVs, built with Kruskal's algorithm over all
    pairs: each pair, in order of gap, joins two groups unless its FOVs already share one.

    For example, five FOVs in a row, 100 px wide, with gaps of 0, 50, 0 and 200 px::

        ┌───┬───┐      ┌───┬───┐         ┌───┐
        │ 1 │ 2 │  50  │ 3 │ 4 │   200   │ 5 │
        └───┴───┘      └───┴───┘         └───┘

        gap   pair    group sizes   result
          0   1, 2    1, 1          merge: {1, 2}
          0   3, 4    1, 1          merge: {3, 4}
         50   2, 3    2, 2          merge: {1, 2, 3, 4}
        150   1, 3    -             skipped: 1 and 3 already share a group
        150   2, 4    -             skipped
        200   4, 5    4, 1          merge: {1, 2, 3, 4, 5}; n - 1 merges, done

    Each merge is returned as ``_Merge(gap, fov_a, fov_b, size_a, size_b)``,
    with the sizes of the two groups just before it.
    """
    rows, columns = np.triu_indices(len(fovs), k=1)
    gaps = distances[rows, columns]
    # By gap, then by the two FOV numbers: fovs is sorted, so its indices order like the FOV numbers.
    order = np.lexsort((columns, rows, gaps))
    groups = _UnionFind(fovs)
    merges: list[_Merge] = []
    for index in order:
        fov_a, fov_b = fovs[rows[index]], fovs[columns[index]]
        root_a, root_b = groups.find(fov_a), groups.find(fov_b)
        if root_a == root_b:
            continue
        merges.append(
            _Merge(
                gap=float(gaps[index]),
                fov_a=fov_a,
                fov_b=fov_b,
                size_a=groups.size(root_a),
                size_b=groups.size(root_b),
            )
        )
        groups.union(root_a, root_b)
        if len(merges) == len(fovs) - 1:
            break
    return tuple(merges)


def _section_grouping(
    positions: Mapping[int, _CosmxFovPosition],
    fovs: tuple[int, ...],
    distances: np.ndarray,
    merges: tuple[_Merge, ...],
    *,
    sections: int,
    min_section_fovs: int,
) -> _FovGrouping:
    """Cut the merges into ``sections`` sections and stray sections.

    Two passes over the merges of :func:`_single_linkage_merges`:

    1. The section gap. A merge of two groups of at least ``min_section_fovs``
       FOVs each joins two section candidates. Single linkage ends with all
       FOVs in one group; undoing the ``sections - 1`` largest merges between
       section candidates leaves ``sections`` groups. The smallest of those
       undone merges is the section gap: the replay keeps every merge below
       it. In plain terms, it is the smallest gap single linkage must bridge to
       join two sections, between the nearest FOVs at that step, in source
       pixels: usually the smallest distance between two sections. A stray
       between two sections can make it smaller, as the chain through the stray
       is then the shorter bridge. The cut stays correct, but the stray
       threshold gets stricter and the margin lower, on the side of caution.
       The section gap is deliberately not recomputed without the strays: one
       number drives the cut, the stray threshold, the margin and the log, so
       that the log matches the rules applied. Merges of smaller groups do not
       count, so that a far stray cannot take the place of a gap between
       sections. The section gap is known only once all merges are, hence a
       second pass.

       For example, three blocks A, B and C of at least ``min_section_fovs``
       FOVs each, with a hole that splits A into two such halves::

           gap        merge between section candidates
           100 px     the two halves of A
           1,300 px   A with B
           2,000 px   A and B with C

       With ``sections=3``, the merges at 1,300 and 2,000 px are undone, and
       the section gap is 1,300 px: A, B and C remain. With ``sections=2``,
       only the merge at 2,000 px is undone, and the section gap is 2,000 px:
       A and B together, and C.
    2. The replay. The merges are repeated in increasing order of gap, with two
       rules:

       - Cut: the replay stops at the first merge at or above the section gap.
         The merges it leaves out are those that would join sections, so
         ``sections`` groups remain. This holds with or without strays.
       - Strays: a merge that involves a group of fewer than
         ``min_section_fovs`` FOVs is refused when its gap is at least
         ``_STRAY_FRACTION`` times the section gap, and that group stays apart
         as a stray section. The sizes are those of the replay, not of the
         first pass: a refused merge keeps its group small, and in the first
         pass a section may already have taken in a stray.

    In the example of :func:`_group_fovs`, the merge of FOV 7 with section 1,
    at 800 px, is refused, as it is at least a quarter of the section gap of
    2,150 px; the merge of FOVs 6 and 8, at the section gap, is not repeated.

    After the replay, the groups of at least ``min_section_fovs`` FOVs are the
    sections, the others stray sections. The merges the replay performs give
    the diagnostics: the largest gap bridged inside each section, and the
    margin.

    The margin measures how clearly the sections stand apart, as one number
    per sample::

        margin = section gap / max(largest gap bridged inside each section)

    In the example of :func:`_group_fovs`: 2,150 / 150 ≈ 14.3. Below
    ``_MARGIN_WARNING``, 2, the sections lie less than twice as far apart as
    the widest gap inside one of them, and the grouping is logged with a
    warning. When no section bridges a gap, there is no margin.

    Raises
    ------
    ValueError
        If fewer than ``sections - 1`` merges join two section candidates, if
        the section gap is 0, or if the replay does not give exactly
        ``sections`` sections.
    """
    candidate_gaps = sorted(merge.gap for merge in merges if min(merge.size_a, merge.size_b) >= min_section_fovs)
    if len(candidate_gaps) < sections - 1:
        raise ValueError(
            f"Cannot group {_count(len(fovs), 'FOV')} into {sections} sections of at least "
            f"min_section_fovs={min_section_fovs} FOVs: they form at most {len(candidate_gaps) + 1}. Pass a "
            "smaller sections, or a smaller min_section_fovs, in this sample's hp.io.CosmxSample."
        )
    section_gap = candidate_gaps[-(sections - 1)]
    if section_gap == 0:
        raise ValueError(
            f"Cannot group {_count(len(fovs), 'FOV')} into {sections} sections: the sections would touch, "
            "with a gap of 0 px between them. Pass a smaller sections in this sample's hp.io.CosmxSample, "
            "such as sections=1 for one section."
        )

    # The replay: cut at the section gap, and refuse merges of small groups across stray_gap or more.
    stray_gap = _STRAY_FRACTION * section_gap
    groups = _UnionFind(fovs)
    accepted: list[_Merge] = []
    for merge in merges:
        if merge.gap >= section_gap:
            break
        if min(groups.size(merge.fov_a), groups.size(merge.fov_b)) < min_section_fovs and merge.gap >= stray_gap:
            continue
        groups.union(merge.fov_a, merge.fov_b)
        accepted.append(merge)

    components = groups.groups()
    section_groups = _ordered_groups([group for group in components if len(group) >= min_section_fovs], positions)
    stray_groups = _ordered_groups([group for group in components if len(group) < min_section_fovs], positions)
    if len(section_groups) != sections:
        sizes = ", ".join(str(len(group)) for group in section_groups)
        raise ValueError(
            f"Grouping {_count(len(fovs), 'FOV')} into {sections} sections, cut at a section gap of "
            f"{_px(section_gap)}, gave {_count(len(section_groups), 'section')} of at least "
            f"min_section_fovs={min_section_fovs} FOVs, of {sizes} FOVs. Two gaps between sections may be "
            "equal, or a group may reach min_section_fovs only with FOVs that are split off as strays. Pass a "
            "different sections or min_section_fovs in this sample's hp.io.CosmxSample."
        )

    # The largest merge inside each group, keyed by the group's root.
    largest: dict[int, _Merge] = {}
    for merge in accepted:
        root = groups.find(merge.fov_a)
        if root not in largest or merge.gap >= largest[root].gap:
            largest[root] = merge
    inside = [largest[groups.find(group[0])] for group in section_groups if groups.find(group[0]) in largest]
    largest_inside = max(inside, key=lambda merge: merge.gap, default=None)

    diagnostics = [
        f"Grouped {_count(len(fovs), 'FOV')} into {_count(sections, 'section')} and "
        f"{_count(len(stray_groups), 'stray section')}, cut at a section gap of {_px(section_gap)}."
    ]
    for mosaic, group in enumerate(section_groups, start=1):
        merge = largest.get(groups.find(group[0]))
        bridged = (
            f"largest gap bridged inside it: {_px(merge.gap)}, between FOVs {merge.fov_a} and {merge.fov_b}"
            if merge is not None and merge.gap > 0
            else "no gap bridged inside it"
        )
        diagnostics.append(f"Mosaic {mosaic}: a section of {_count(len(group), 'FOV')}; {bridged}.")
    warnings = []
    if largest_inside is None or largest_inside.gap == 0:
        diagnostics.append("No gap inside the sections.")
    else:
        margin = section_gap / largest_inside.gap
        diagnostics.append(
            f"Margin: {margin:.1f}, the section gap, {_px(section_gap)}, over the largest gap bridged inside a "
            f"section, {_px(largest_inside.gap)}."
        )
        if margin < _MARGIN_WARNING:
            warnings.append(
                f"The section gap, {_px(section_gap)}, is only {margin:.1f} times the largest gap bridged inside "
                f"a section, {_px(largest_inside.gap)} between FOVs {largest_inside.fov_a} and "
                f"{largest_inside.fov_b}, so the sections are hard to tell from gaps inside a section. Check "
                f"that sections={sections} is the number of tissue sections on the slide, and leave FOVs that "
                "lie off the tissue out of fovs in this sample's hp.io.CosmxSample."
            )

    index = {fov: position for position, fov in enumerate(fovs)}
    section_indices = [index[fov] for group in section_groups for fov in group]
    for mosaic, group in enumerate(stray_groups, start=sections + 1):
        distance = float(distances[np.ix_([index[fov] for fov in group], section_indices)].min())
        diagnostics.append(
            f"Mosaic {mosaic}: a stray section of {_fov_names(group)}, {_px(distance)} from the nearest section, "
            f"{distance / section_gap:.2f} of the section gap."
        )
    return _FovGrouping(
        groups=(*section_groups, *stray_groups),
        diagnostics=tuple(diagnostics),
        warnings=tuple(warnings),
    )


def _one_section_diagnostic(
    positions: Mapping[int, _CosmxFovPosition],
    fovs: tuple[int, ...],
    merges: tuple[_Merge, ...],
    *,
    tile_shape: tuple[int, int],
    min_section_fovs: int,
) -> str:
    """Describe the one mosaic of ``sections=1``: the largest gap it bridges, and how to change the grouping."""
    height, width = tile_shape
    canvas_height = max(positions[fov].y_px for fov in fovs) - min(positions[fov].y_px for fov in fovs) + height
    canvas_width = max(positions[fov].x_px for fov in fovs) - min(positions[fov].x_px for fov in fovs) + width
    placed = f"Placed {_count(len(fovs), 'FOV')} in one mosaic of {canvas_height:,} × {canvas_width:,} px."
    if not merges or merges[-1].gap == 0:
        return f"{placed} No gap bridged."

    # The two groups that the largest merge joins: all merges but the last.
    largest = merges[-1]
    groups = _UnionFind(fovs)
    for merge in merges[:-1]:
        groups.union(merge.fov_a, merge.fov_b)
    members = groups.groups()
    group_a = next(group for group in members if largest.fov_a in group)
    group_b = next(group for group in members if largest.fov_b in group)
    smaller, larger = sorted((group_a, group_b), key=lambda group: (len(group), -group[0]))
    next_largest = f"; the next largest is {_px(merges[-2].gap)}" if len(merges) > 1 and merges[-2].gap > 0 else ""

    if len(smaller) < min_section_fovs:
        names = _fov_names(smaller)
        verb, pronoun, possessive = ("lies", "it", "its") if len(smaller) == 1 else ("lie", "them", "their")
        between = f"{_count(len(smaller), 'FOV')} ({names}) and {_count(len(larger), 'FOV')}"
        way_out = (
            f"If {names} {verb} off the tissue, leave {pronoun} out of fovs in this sample's hp.io.CosmxSample, "
            f"or give {pronoun} a mosaic of {possessive} own with sections=2 and min_section_fovs=1 instead of "
            "sections=1."
        )
    else:
        between = f"{_count(len(smaller), 'FOV')} and {_count(len(larger), 'FOV')}"
        way_out = (
            "If these are two tissue sections, pass sections=2 instead of sections=1 in this sample's "
            "hp.io.CosmxSample."
        )
    return f"{placed} Largest gap bridged: {_px(largest.gap)}, between {between}{next_largest}. {way_out}"


def _ordered_groups(groups: list[tuple[int, ...]], positions: Mapping[int, _CosmxFovPosition]) -> list[tuple[int, ...]]:
    """Order groups by decreasing FOV count, then top-most and left-most position, then FOV numbers."""
    return sorted(
        groups,
        key=lambda group: (
            -len(group),
            min(positions[fov].y_px for fov in group),
            min(positions[fov].x_px for fov in group),
            group,
        ),
    )


def _count(number: int, noun: str) -> str:
    return f"{number:,} {noun}" if number == 1 else f"{number:,} {noun}s"


def _px(gap: float) -> str:
    return f"{gap:,.0f} px"


def _fov_names(group: tuple[int, ...]) -> str:
    if len(group) == 1:
        return f"FOV {group[0]}"
    return f"FOVs {', '.join(str(fov) for fov in group[:-1])} and {group[-1]}"
