from __future__ import annotations

import pytest

from harpy.io._cosmx._models import _CosmxFovPosition
from harpy.io._cosmx._sections import _fov_distances, _group_fovs, _Merge, _single_linkage_merges

# The tile shape of the grouping tests, in pixels.
_TILE = (100, 100)


def test_fov_distances_are_edge_to_edge() -> None:
    # The three cases drawn in the docstring of _fov_distances: side by side, FOV 3 lies 30 px right of FOV 2;
    # diagonal, FOV 4 lies 30 px right of and 40 px below FOV 3; touching, FOV 2 along an edge of FOV 1,
    # and FOV 5 at a corner of FOV 1.
    positions = _positions({1: (0, 0), 2: (100, 0), 3: (230, 0), 4: (360, 140), 5: (100, 100)})

    distances = _fov_distances(positions, (1, 2, 3, 4, 5), tile_shape=_TILE)

    assert distances[1, 2] == 30
    assert distances[2, 3] == distances[3, 2] == 50
    assert distances[0, 1] == 0
    assert distances[0, 4] == 0


def test_single_linkage_merges_docstring_example() -> None:
    # The example in the docstring of _single_linkage_merges: five FOVs in a row with gaps of 0, 50, 0 and
    # 200 px. The pairs 1, 3 and 2, 4, both 150 px apart, are skipped; the pairs at gap 0 come in the order
    # of their FOV numbers.
    positions = _positions(_row(1, [0, 100, 250, 350, 650]))
    fovs = (1, 2, 3, 4, 5)

    merges = _single_linkage_merges(fovs, _fov_distances(positions, fovs, tile_shape=_TILE))

    assert merges == (
        _Merge(gap=0.0, fov_a=1, fov_b=2, size_a=1, size_b=1),
        _Merge(gap=0.0, fov_a=3, fov_b=4, size_a=1, size_b=1),
        _Merge(gap=50.0, fov_a=2, fov_b=3, size_a=2, size_b=2),
        _Merge(gap=200.0, fov_a=4, fov_b=5, size_a=4, size_b=1),
    )


@pytest.mark.parametrize(
    ("sections", "section_gap", "expected_groups"),
    [
        (3, "1,300 px", ((1, 2, 3, 4, 5, 6, 7, 8, 9, 10), (11, 12, 13, 14, 15), (16, 17, 18, 19, 20))),
        (2, "2,000 px", ((1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), (16, 17, 18, 19, 20))),
    ],
)
def test_section_grouping_docstring_example(
    sections: int, section_gap: str, expected_groups: tuple[tuple[int, ...], ...]
) -> None:
    # The example in the docstring of _section_grouping: blocks A (FOVs 1-10), B (11-15) and C (16-20) of
    # 5 FOVs or more, where a hole of 100 px splits A into two halves of 5, and the merges between section
    # candidates are at 100, 1,300 and 2,000 px.
    positions = _positions(
        {
            **_row(1, [0, 100, 200, 300, 400]),
            **_row(6, [600, 700, 800, 900, 1000]),
            **_row(11, [2400, 2500, 2600, 2700, 2800]),
            **_row(16, [4900, 5000, 5100, 5200, 5300]),
        }
    )

    grouping = _group_fovs(positions, tile_shape=_TILE, sections=sections, min_section_fovs=5)

    assert grouping.groups == expected_groups
    assert grouping.diagnostics[0].endswith(f"cut at a section gap of {section_gap}.")


def test_group_fovs_docstring_example() -> None:
    # The example drawn in the docstring of _group_fovs, and in the Notes of hp.io.CosmxSample: a change to
    # it changes both docstrings. The hole between FOVs 3 and 4 is 150 px, the gap to the fragment FOV 6
    # 100 px, and the section gap, between FOVs 6 and 8, 2,150 px. FOV 7 lies 800 px below FOV 3, 0.37 of
    # the section gap.
    positions = _positions(
        {
            **_row(1, [0, 100, 200]),
            **_row(4, [450, 550]),
            6: (750, 0),
            **_row(8, [3000, 3100, 3200, 3300]),
            **_row(12, [3000, 3100], y=100),
            7: (300, 900),
        }
    )

    grouping = _group_fovs(positions, tile_shape=_TILE, sections=2, min_section_fovs=5)

    assert grouping.groups == ((1, 2, 3, 4, 5, 6), (8, 9, 10, 11, 12, 13), (7,))
    assert grouping.diagnostics == (
        "Grouped 13 FOVs into 2 sections and 1 stray section, cut at a section gap of 2,150 px.",
        "Mosaic 1: a section of 6 FOVs; largest gap bridged inside it: 150 px, between FOVs 3 and 4.",
        "Mosaic 2: a section of 6 FOVs; no gap bridged inside it.",
        "Margin: 14.3, the section gap, 2,150 px, over the largest gap bridged inside a section, 150 px.",
        "Mosaic 3: a stray section of FOV 7, 800 px from the nearest section, 0.37 of the section gap.",
    )
    assert grouping.warnings == ()


def test_group_fovs_cuts_two_blocks_with_holes_apart() -> None:
    # Each block has a hole: 100 px inside the first, between FOVs 3 and 4; 50 px inside the second.
    positions = _positions({**_row(1, [0, 100, 200, 400, 500, 600]), **_row(7, [2000, 2100, 2200, 2350, 2450, 2550])})

    grouping = _group_fovs(positions, tile_shape=_TILE, sections=2, min_section_fovs=5)

    assert grouping.groups == ((1, 2, 3, 4, 5, 6), (7, 8, 9, 10, 11, 12))
    assert grouping.diagnostics == (
        "Grouped 12 FOVs into 2 sections and 0 stray sections, cut at a section gap of 1,300 px.",
        "Mosaic 1: a section of 6 FOVs; largest gap bridged inside it: 100 px, between FOVs 3 and 4.",
        "Mosaic 2: a section of 6 FOVs; largest gap bridged inside it: 50 px, between FOVs 9 and 10.",
        "Margin: 13.0, the section gap, 1,300 px, over the largest gap bridged inside a section, 100 px.",
    )
    assert grouping.warnings == ()


def test_group_fovs_joins_fovs_that_touch_at_a_corner() -> None:
    staircase = {1: (0, 0), 2: (100, 100), 3: (200, 200), 4: (300, 300), 5: (400, 400)}
    positions = _positions({**staircase, **_row(6, [3000, 3100, 3200, 3300, 3400])})

    grouping = _group_fovs(positions, tile_shape=_TILE, sections=2, min_section_fovs=5)

    assert grouping.groups == ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10))
    assert "No gap inside the sections." in grouping.diagnostics


def test_group_fovs_splits_off_a_stray_between_the_sections() -> None:
    # FOV 11 lies 900 px from the first block and 1,000 px from the second, which is the section gap: it
    # joins the first block only across 0.90 of the section gap, more than a quarter.
    positions = _positions(
        {**_row(1, [0, 100, 200, 300, 400]), **_row(6, [2500, 2600, 2700, 2800, 2900]), 11: (1400, 0)}
    )

    grouping = _group_fovs(positions, tile_shape=_TILE, sections=2, min_section_fovs=5)

    assert grouping.groups == ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11,))
    assert grouping.diagnostics[0] == (
        "Grouped 11 FOVs into 2 sections and 1 stray section, cut at a section gap of 1,000 px."
    )
    assert grouping.diagnostics[-1] == (
        "Mosaic 3: a stray section of FOV 11, 900 px from the nearest section, 0.90 of the section gap."
    )


def test_group_fovs_splits_off_a_stray_further_than_the_section_gap() -> None:
    positions = _positions(
        {**_row(1, [0, 100, 200, 300, 400]), **_row(6, [1000, 1100, 1200, 1300, 1400]), 11: (5000, 0)}
    )

    grouping = _group_fovs(positions, tile_shape=_TILE, sections=2, min_section_fovs=5)

    assert grouping.groups == ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11,))
    assert grouping.diagnostics[-1] == (
        "Mosaic 3: a stray section of FOV 11, 3,500 px from the nearest section, 7.00 of the section gap."
    )


@pytest.mark.parametrize("fragment_fovs", [1, 2, 3, 4])
def test_group_fovs_joins_a_small_fragment_close_to_a_section(fragment_fovs: int) -> None:
    # The fragment starts 100 px from the first block, well under a quarter of the section gap.
    fragment = _row(11, [600 + 100 * index for index in range(fragment_fovs)])
    positions = _positions({**_row(1, [0, 100, 200, 300, 400]), **_row(6, [2500, 2600, 2700, 2800, 2900]), **fragment})

    grouping = _group_fovs(positions, tile_shape=_TILE, sections=2, min_section_fovs=5)

    assert grouping.groups == ((1, 2, 3, 4, 5, *fragment), (6, 7, 8, 9, 10))


def test_group_fovs_joins_a_large_fragment_at_any_gap_below_the_section_gap() -> None:
    # The fragment of 5 FOVs lies 1,500 px from the first block, 0.43 of the section gap of 3,500 px.
    positions = _positions(
        {
            **_row(1, [0, 100, 200, 300, 400]),
            **_row(11, [2000, 2100, 2200, 2300, 2400]),
            **_row(6, [6000, 6100, 6200, 6300, 6400]),
        }
    )

    grouping = _group_fovs(positions, tile_shape=_TILE, sections=2, min_section_fovs=5)

    assert grouping.groups == ((1, 2, 3, 4, 5, 11, 12, 13, 14, 15), (6, 7, 8, 9, 10))
    assert grouping.warnings == ()


def test_group_fovs_joins_small_groups_through_a_joined_fragment() -> None:
    # FOV 12 lies 1,100 px from the first block, more than a quarter of the section gap of 4,000 px, but
    # 500 px from FOV 11, which joins the block across 500 px.
    positions = _positions(
        {**_row(1, [0, 100, 200, 300, 400]), 11: (1000, 0), 12: (1600, 0), **_row(6, [5700, 5800, 5900, 6000, 6100])}
    )

    grouping = _group_fovs(positions, tile_shape=_TILE, sections=2, min_section_fovs=5)

    assert grouping.groups == ((1, 2, 3, 4, 5, 11, 12), (6, 7, 8, 9, 10))


def test_group_fovs_with_one_section_names_a_far_fov_and_the_way_out() -> None:
    positions = _positions({**_row(1, [0, 100, 200]), **_row(4, [350, 450, 550]), 7: (5000, 0)})

    grouping = _group_fovs(positions, tile_shape=_TILE, sections=1, min_section_fovs=5)

    assert grouping.groups == ((1, 2, 3, 4, 5, 6, 7),)
    assert grouping.diagnostics == (
        "Placed 7 FOVs in one mosaic of 100 × 5,100 px. Largest gap bridged: 4,350 px, between 1 FOV (FOV 7) "
        "and 6 FOVs; the next largest is 50 px. If FOV 7 lies off the tissue, leave it out of fovs in this "
        "sample's hp.io.CosmxSample, or give it a mosaic of its own with sections=2 and min_section_fovs=1 "
        "instead of sections=1.",
    )
    assert grouping.warnings == ()
    # The way out works: the far FOV gets a mosaic of its own, and the rest stays together.
    split = _group_fovs(positions, tile_shape=_TILE, sections=2, min_section_fovs=1)
    assert split.groups == ((1, 2, 3, 4, 5, 6), (7,))


def test_group_fovs_with_one_section_suggests_two_sections_for_two_large_groups() -> None:
    positions = _positions({**_row(1, [0, 100, 200, 300, 400]), **_row(6, [1500, 1600, 1700, 1800, 1900])})

    grouping = _group_fovs(positions, tile_shape=_TILE, sections=1, min_section_fovs=5)

    assert grouping.diagnostics == (
        "Placed 10 FOVs in one mosaic of 100 × 2,000 px. Largest gap bridged: 1,000 px, between 5 FOVs and "
        "5 FOVs. If these are two tissue sections, pass sections=2 instead of sections=1 in this sample's "
        "hp.io.CosmxSample.",
    )


@pytest.mark.parametrize(
    ("coordinates", "expected"),
    [
        pytest.param({1: (0, 0)}, "Placed 1 FOV in one mosaic of 100 × 100 px. No gap bridged.", id="one-fov"),
        pytest.param(
            {1: (0, 0), 2: (100, 100), 3: (200, 200)},
            "Placed 3 FOVs in one mosaic of 300 × 300 px. No gap bridged.",
            id="touching",
        ),
        pytest.param(
            {1: (0, 0), 2: (130, 0)},
            "Placed 2 FOVs in one mosaic of 100 × 230 px. Largest gap bridged: 30 px, between 1 FOV (FOV 2) and "
            "1 FOV. If FOV 2 lies off the tissue, leave it out of fovs in this sample's hp.io.CosmxSample, or give "
            "it a mosaic of its own with sections=2 and min_section_fovs=1 instead of sections=1.",
            id="one-gap",
        ),
    ],
)
def test_group_fovs_with_one_section_edge_cases(coordinates: dict[int, tuple[int, int]], expected: str) -> None:
    grouping = _group_fovs(_positions(coordinates), tile_shape=_TILE, sections=1, min_section_fovs=5)

    assert grouping.groups == (tuple(sorted(coordinates)),)
    assert grouping.diagnostics == (expected,)


def test_group_fovs_with_a_lower_min_section_fovs_finds_small_sections() -> None:
    # Three cores of 2 FOVs each, such as on a TMA.
    positions = _positions({**_row(1, [0, 100]), **_row(3, [1000, 1100]), **_row(5, [2500, 2600])})

    grouping = _group_fovs(positions, tile_shape=_TILE, sections=3, min_section_fovs=2)

    assert grouping.groups == ((1, 2), (3, 4), (5, 6))
    with pytest.raises(ValueError, match=r"they form at most 1\. .*smaller min_section_fovs"):
        _group_fovs(positions, tile_shape=_TILE, sections=3, min_section_fovs=5)


def test_group_fovs_with_min_section_fovs_1_counts_every_group() -> None:
    positions = _positions(
        {**_row(1, [0, 100, 200, 300, 400]), **_row(6, [1000, 1100, 1200, 1300, 1400]), 11: (5000, 0)}
    )

    grouping = _group_fovs(positions, tile_shape=_TILE, sections=3, min_section_fovs=1)

    assert grouping.groups == ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11,))
    assert grouping.diagnostics[0].startswith("Grouped 11 FOVs into 3 sections and 0 stray sections")
    assert "Mosaic 3: a section of 1 FOV; no gap bridged inside it." in grouping.diagnostics


def test_group_fovs_orders_sections_by_size_then_stray_sections() -> None:
    # The stray FOV 12 lies top-most, but comes after the sections; the larger second block comes first.
    positions = _positions(
        {
            **_row(1, [0, 100, 200, 300, 400], y=5000),
            **_row(6, [2000, 2100, 2200, 2300, 2400, 2500], y=5000),
            12: (1000, 0),
        }
    )

    grouping = _group_fovs(positions, tile_shape=_TILE, sections=2, min_section_fovs=5)

    assert grouping.groups == ((6, 7, 8, 9, 10, 11), (1, 2, 3, 4, 5), (12,))


def test_group_fovs_warns_about_a_small_margin() -> None:
    # The first section bridges 600 px between its halves; the section gap is 1,000 px.
    positions = _positions(
        {
            **_row(1, [0, 100, 200, 300, 400]),
            **_row(6, [1100, 1200, 1300, 1400, 1500]),
            **_row(11, [2600, 2700, 2800, 2900, 3000]),
        }
    )

    grouping = _group_fovs(positions, tile_shape=_TILE, sections=2, min_section_fovs=5)

    assert grouping.groups == ((1, 2, 3, 4, 5, 6, 7, 8, 9, 10), (11, 12, 13, 14, 15))
    assert grouping.warnings == (
        "The section gap, 1,000 px, is only 1.7 times the largest gap bridged inside a section, 600 px between "
        "FOVs 5 and 6, so the sections are hard to tell from gaps inside a section. Check that sections=2 is the "
        "number of tissue sections on the slide, and leave FOVs that lie off the tissue out of fovs in this "
        "sample's hp.io.CosmxSample.",
    )


def test_group_fovs_raises_when_the_count_differs_on_a_tie() -> None:
    # Three blocks 1,000 px apart: both gaps are the section gap, so no merge below it joins two blocks.
    positions = _positions(
        {
            **_row(1, [0, 100, 200, 300, 400]),
            **_row(6, [1500, 1600, 1700, 1800, 1900]),
            **_row(11, [3000, 3100, 3200, 3300, 3400]),
        }
    )

    with pytest.raises(ValueError, match=r"gave 3 sections of at least min_section_fovs=5 FOVs"):
        _group_fovs(positions, tile_shape=_TILE, sections=2, min_section_fovs=5)


def test_group_fovs_raises_when_sections_exceed_the_candidates() -> None:
    positions = _positions(_row(1, [0, 100, 200, 300, 400]))

    with pytest.raises(ValueError, match=r"into 2 sections of at least min_section_fovs=5 FOVs: they form at most 1"):
        _group_fovs(positions, tile_shape=_TILE, sections=2, min_section_fovs=5)


def test_group_fovs_raises_when_the_sections_would_touch() -> None:
    # One row of touching FOVs, numbered so that FOVs 1-4 and 10, and FOVs 5-9, each form a group of 5
    # before the two groups merge at a gap of 0, between FOVs 9 and 10.
    xs = {1: 0, 2: 100, 3: 200, 4: 300, 10: 400, 9: 500, 8: 600, 7: 700, 6: 800, 5: 900}
    positions = _positions({fov: (x, 0) for fov, x in xs.items()})

    with pytest.raises(ValueError, match=r"the sections would touch.*such as sections=1"):
        _group_fovs(positions, tile_shape=_TILE, sections=2, min_section_fovs=5)


@pytest.mark.parametrize(
    ("sections", "min_section_fovs", "name"),
    [(0, 5, "sections"), (True, 5, "sections"), (2, 0, "min_section_fovs"), (2, 1.5, "min_section_fovs")],
)
def test_group_fovs_rejects_invalid_settings(sections: object, min_section_fovs: object, name: str) -> None:
    positions = _positions(_row(1, [0, 100]))

    with pytest.raises(ValueError, match=rf"CosMx {name} must be a positive integer"):
        _group_fovs(positions, tile_shape=_TILE, sections=sections, min_section_fovs=min_section_fovs)  # type: ignore[arg-type]


def test_group_fovs_without_fovs_is_empty() -> None:
    grouping = _group_fovs({}, tile_shape=_TILE, sections=2, min_section_fovs=5)

    assert grouping.groups == ()


def _positions(coordinates: dict[int, tuple[int, int]]) -> dict[int, _CosmxFovPosition]:
    """Return FOV positions from ``{fov: (x_px, y_px)}``, at 1 µm per pixel."""
    return {
        fov: _CosmxFovPosition(fov=fov, x_px=x, y_px=y, x_mm=x / 1000, y_mm=y / 1000)
        for fov, (x, y) in coordinates.items()
    }


def _row(first_fov: int, xs: list[int], *, y: int = 0) -> dict[int, tuple[int, int]]:
    """Return FOVs numbered from ``first_fov`` at the left edges ``xs`` of one row."""
    return {first_fov + index: (x, y) for index, x in enumerate(xs)}
