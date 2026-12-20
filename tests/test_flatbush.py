from __future__ import annotations

import numpy as np
import pytest

from fast_crossing import FastCrossing, FlatBush


@pytest.mark.parametrize("n", [1, 16, 17, 127, 128, 257, 2047, 2048, 4099])
def test_packed_queries_match_inclusive_box_scan(n):
    rng = np.random.default_rng(n)
    start = rng.integers(-100, 100, size=(n, 2))
    end = start + rng.integers(-4, 5, size=(n, 2))
    boxes = np.column_stack((start, end))
    tree = FlatBush(n)
    for i, box in enumerate(boxes.tolist()):
        assert tree.add(*box, label0=i // 11, label1=i % 11) == i
    tree.finish()

    # The full-extent shortcut and partial scans visit the same leaf order.
    order = tree.search(-np.inf, -np.inf, np.inf, np.inf)
    assert sorted(order) == list(range(n))
    lo, hi = np.minimum(start, end), np.maximum(start, end)
    for point in start[:12]:
        for span in [0, 15, 120]:
            a, b = point - span, point + span
            mask = ((lo <= b) & (hi >= a)).all(axis=1)
            assert tree.search(a, b) == [i for i in order if mask[i]]
    np.testing.assert_array_equal(tree.boxes(), boxes)
    np.testing.assert_array_equal(
        tree.labels(), np.column_stack(divmod(np.arange(n), 11))
    )


def test_outlier_refinement_preserves_ids_and_equal_keys():
    # A remote point collapses the other centers into a single 16-bit cell.
    rng = np.random.default_rng(35)
    points = rng.permutation(np.repeat(np.arange(1024), 3))
    tree = FlatBush()
    for x in points.tolist():
        tree.add(x, 1, x, 1)
    tree.finish()
    local_order = tree.search(0, 1, 1023, 1)
    tree.add(1e12, 1e12, 1e12, 1e12)
    tree.finish()
    assert tree.search(1e12, 1e12, 1e12, 1e12) == [len(points)]
    for x in (0, 19, 512, 1023):
        assert tree.search(x, 1, x, 1) == np.flatnonzero(points == x).tolist()
    # Re-ranking at the local extent recovers the order before the outlier.
    assert sorted(local_order) == list(range(len(points)))
    assert tree.search(0, 1, 1023, 1) == local_order


def test_empty_and_repeated_finish():
    tree = FlatBush()
    tree.finish()
    assert tree.boxes().shape == (0, 4)
    assert tree.labels().shape == (0, 2)
    assert tree.search(0, 0, 1, 1) == []
    assert tree.add([[3, 2], [1, 2], [1, -2]], label0=41) == 0
    assert tree.search(1, 2, 1, 2) == []
    tree.finish()
    tree.finish()
    assert tree.size() == 2
    assert sorted(tree.search(1, 2, 1, 2)) == [0, 1]
    assert tree.add(1, 2, 1, 2, label0=42) == 2
    assert tree.search(1, 2, 1, 2) == []
    tree.finish()
    assert tree.size() == 3
    assert sorted(tree.search([1, 2, 1, 2])) == [0, 1, 2]
    np.testing.assert_array_equal(tree.labels(), [[41, 0], [41, 1], [42, -1]])


@pytest.mark.parametrize("scale", [1e-317, 1.0, 1e306])
def test_vertical_extents(scale):
    ys = np.arange(-100, 101) * scale
    tree = FlatBush()
    for y in ys.tolist():
        tree.add(0, y, 0, y)
    tree.finish()
    assert sorted(tree.search(0, -scale, 0, scale)) == [99, 100, 101]


def test_fast_crossing_packed_segment_labels():
    fc = FastCrossing()
    x = np.arange(2500, -1, -1)
    fc.add_polyline(np.column_stack([x, np.zeros_like(x)]), index=73)
    fc.add_polyline([[0, 0]], index=13)
    fc.add_polyline([[1e10, 1e10], [1e10, 2e10]], index=91)
    tree = fc.bush()
    assert tree.size() == 2501
    hits = tree.search(12, 0, 12, 0)
    assert sorted(hits) == [2487, 2488]
    assert fc.within_segment_ranges(min=(12, 0), max=(12, 0)) == {73: (2487, 2488)}
    [hit] = fc.intersections([[12.5, -1], [12.5, 1]])
    assert tuple(hit[3]) == (73, 2487)
    assert fc.nearest_projection([12.5, 1, 0], radius=1).ref == (2487, 0.5)


@pytest.mark.parametrize("columns", [2, 4])
def test_search_batch_matches_scalar_and_owns_results(columns):
    rng = np.random.default_rng(42)
    corners = rng.integers(-25, 25, size=(2051, 2))
    tree = FlatBush(len(corners))
    for x, y in corners.tolist():
        tree.add(x + 2, y, x, y + 1)
    tree.finish()

    # Strided rows, shared corners, misses and a completely covered tree.
    lo = np.vstack(([100, 100], corners[:32], [-100, -100], [200, 200]))
    hi = lo + 8
    hi[-2] = 100
    windows = np.column_stack((lo, hi))[::-1, :columns]
    ids, offsets = tree.search_batch(windows)
    assert ids.dtype == offsets.dtype == np.intp
    assert ids.ndim == 1
    assert offsets.shape == (len(windows) + 1,)
    assert offsets[0] == offsets[1] == 0
    assert offsets[-1] == offsets[-2] == len(ids)
    expected = [
        tree.search(np.tile(row, 2) if columns == 2 else row) for row in windows
    ]
    del tree, windows
    for i, hits in enumerate(expected):
        assert ids[offsets[i] : offsets[i + 1]].tolist() == hits


def test_search_batch_empty_and_invalid():
    tree = FlatBush()
    for windows in ([], np.empty((0, 2)), np.empty((0, 4))):
        ids, offsets = tree.search_batch(windows)
        assert ids.shape == (0,)
        assert ids.dtype == offsets.dtype == np.intp
        assert offsets.tolist() == [0]

    tree.add(0, 0, 1, 1)
    assert tree.search_batch([[0, 0]])[1].tolist() == [0, 0]
    tree.finish()
    for invalid in ([[0, 1, 2]], [[1, 1, 0, 0]], [[np.nan, 1]], [0, 1]):
        with pytest.raises(ValueError, match="Expected"):
            tree.search_batch(invalid)
    ids, offsets = tree.search_batch([[-np.inf, -np.inf, np.inf, np.inf]])
    assert ids.tolist() == [0]
    assert offsets.tolist() == [0, 1]
    ids[0] = 8
    assert tree.search(1, 1, 1, 1) == [0]
