from __future__ import annotations

import numpy as np
import pytest

from fast_crossing import FastCrossing, PolylineRuler


def test_ruler_projection():
    ruler = PolylineRuler([[0, 0, 0], [10, 0, 0], [10, 10, 0], [10, 10, 0]])
    q = (8, 3, 0)
    point, distance, seg, t = ruler.nearest(q)
    np.testing.assert_allclose(point, [10, 3, 0])
    assert (distance, seg, t) == pytest.approx((2, 1, 0.3))
    point, distance, seg, t = ruler.nearest(q, 0, 0)
    np.testing.assert_allclose(point, [8, 0, 0])
    assert (distance, seg, t) == pytest.approx((3, 0, 0.8))
    assert ruler.nearest_under_dir(q, (1, 0, 0), 5, 1, 2) is None
    assert ruler.nearest_under_dir(q, (2, 0, 0), 0)[2] == 0
    assert ruler.nearest(q, 2, 2)[2:] == (2, 0)
    with pytest.raises(ValueError, match="segment range"):
        ruler.nearest(q, 0, 3)


def test_projection_query_and_bbox():
    fc = FastCrossing()
    fc.add_polyline([[-100, 1], [100, 1]], index=7)
    fc.add_polyline([[3, 0], [3, 1], [3, 10]], index=9)
    q = (0, 0, 0)
    assert tuple(fc.nearest(q)[0]) == (9, 0)  # Stored vertex, not projection.
    assert fc.within_segment_ranges(min=(-4, -4), max=(4, 4)) == {7: (0, 0), 9: (0, 1)}
    assert [
        tuple(label)
        for label in fc.within(
            min=np.array([2.0, -1.0]), max=np.array([4.0, 2.0]), segment_wise=False
        )
    ] == [(9, 0), (9, 1)]
    hits = fc.query(q, 3)
    assert [hit.polyline_index for hit in hits] == [7, 9]
    assert [hit.distance for hit in hits] == pytest.approx([1, 3])
    best = fc.nearest_projection(q)
    np.testing.assert_allclose(best.position, [0, 1, 0])
    assert best.ref == (0, 0.5)
    assert best.offset == hits[0].offset == 100
    assert fc.nearest_projection(q, radius=0.9) is None
    assert fc.nearest_projection(q, radius=1).polyline_index == 7
    fc.add_polyline([[-10, 0], [10, 0]], index=12)
    assert fc.nearest_projection(q, radius=0).polyline_index == 12


def test_query_filters_before_selecting_nearest():
    fc = FastCrossing()
    fc.add_polyline([[-10, 0, 2], [10, 0, 2], [10, 3, 0], [-10, 3, 0]])
    q = (0, 0, 0)
    assert fc.query(q, 5)[0].segment_index == 0
    assert fc.query(q, 5, max_z_offset=1)[0].segment_index == 2
    assert (
        fc.query(q, 5, direction=(-1, 0, 0), max_angle_offset=5)[0].segment_index == 2
    )
    assert fc.query(q, 5, direction=(0, 0, 1), max_angle_offset=5) == []
    with pytest.raises(ValueError, match="together"):
        fc.query(q, 5, direction=(1, 0, 0))


def test_query_distinct_polylines_across_disjoint_candidate_runs():
    fc = FastCrossing()
    # Two visits to the query box, with the closest point on the second.
    fc.add_polyline(
        [[-4, 2], [0, 2], [4, 2], [4, 10], [5, 10], [5, 0], [1, 0], [-4, 0]],
        index=42,
    )
    fc.add_polyline([[-4, -1], [4, -1]], index=9)
    fc.add_polyline([[-4, 1], [4, 1]], index=3)
    # This box overlaps, but the segment itself misses the radius.
    fc.add_polyline([[1.9, 1.9], [3, 3]], index=2)
    q = (0, 0, 0)
    hits = fc.query(q, 2)
    assert [h.polyline_index for h in hits] == [42, 3, 9]
    assert hits[0].ref == pytest.approx((6, 0.2))
    assert hits[0].offset == pytest.approx(32)
    assert fc.nearest_projection(q).ref == hits[0].ref
    for k in (0, 1, 2, 3, 4):
        assert [h.polyline_index for h in fc.query(q, 2, k=k)] == [42, 3, 9][:k]
    with pytest.raises(ValueError, match="non-negative"):
        fc.query(q, 2, k=-1)
    with pytest.raises(ValueError, match="finite"):
        fc.query((np.nan, 0, 0), 1, k=0)


def test_query_filters_within_a_contiguous_run_before_top_k():
    fc = FastCrossing()
    fc.add_polyline([[-3, 0, 1], [3, 0, 1], [3, 2, 0], [-3, 2, 0]])
    fc.add_polyline([[3, -3, 0], [-3, -3, 0]])
    q = (0, 0, 0)
    assert fc.query(q, 4, k=1)[0].segment_index == 0
    for filters in (
        {"max_z_offset": 0.5},
        {"direction": (-1, 0, 0), "max_angle_offset": 0},
    ):
        [hit] = fc.query(q, 4, k=1, **filters)
        assert hit.polyline_index == 0
        assert hit.ref == (2, 0.5)
        assert hit.offset == pytest.approx(9 + np.sqrt(5))


def test_projection_empty():
    fc = FastCrossing()
    q = (0, 0, 0)
    assert fc.within_segment_ranges(min=(-1, -1), max=(1, 1)) == {}
    assert fc.query(q, 1) == []
    assert fc.nearest_projection(q) is None
    fc.add_polyline([[0, 0, 0]])  # A vertex with no segments.
    assert fc.nearest_projection(q) is None
    assert fc.query(q, 1) == []


def test_projection_wgs84():
    fc = FastCrossing(is_wgs84=True)
    fc.add_polyline([[120, 30, 5], [120.001, 30, 5]], index=3)
    q = (120.0005, 30.0001, 5)
    hit = fc.nearest_projection(q)
    assert hit.polyline_index == 3
    assert hit.distance == pytest.approx(11.085, abs=0.01)
    assert hit.t == pytest.approx(0.5)
    assert hit.offset == pytest.approx(fc.polyline_ruler(3).length() / 2)
    np.testing.assert_allclose(hit.position, [120.0005, 30, 5], rtol=0, atol=1e-10)
    assert fc.query(q, 10) == []
    assert fc.query(q, 12)[0].distance == pytest.approx(hit.distance)


def test_indexed_nearest_matches_a_full_ruler_scan():
    # Nonsequential ids and many overlapping boxes exercise grouping independently
    # of insertion order and FlatBush traversal order.
    rng = np.random.default_rng(228)
    fc = FastCrossing()
    for pid in rng.permutation(12):
        line = rng.uniform(-10, 10, (30, 3))
        line[3] = line[2]
        fc.add_polyline(line, index=int(pid) * 11)
    rulers = fc.polyline_rulers()
    for q in rng.uniform(-9, 9, (20, 3)):
        expected = []
        for pid, ruler in rulers.items():
            foot, distance, seg, t = ruler.nearest(q)
            expected.append((distance, pid, ruler.range(segment_index=seg, t=t), foot))
        expected.sort(key=lambda row: row[:2])
        best = fc.nearest_projection(q)
        assert best.polyline_index == expected[0][1]
        assert best.distance == pytest.approx(expected[0][0])
        hits = fc.query(q, 4, k=5)
        nearby = [row for row in expected if row[0] <= 4][:5]
        assert [hit.polyline_index for hit in hits] == [row[1] for row in nearby]
        for hit, (distance, _, offset, foot) in zip(hits, nearby):
            assert hit.distance == pytest.approx(distance)
            assert hit.offset == pytest.approx(offset)
            np.testing.assert_allclose(hit.position, foot, atol=1e-12)
