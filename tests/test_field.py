from __future__ import annotations

import numpy as np
import pytest

from fast_crossing import (
    FastCrossing,
    Polyline,
    PolylineField,
    PolylineRuler,
    PolylineSlice,
    crop,
    crop_labels,
)


def test_field_nearest_snapshot_and_ties():
    a = np.array([[-20, 1], [0, 1], [20, 1]])
    b = [[-10, -1], [10, -1]]
    c = [[-2, 0, 2], [2, 0, 2]]
    field = PolylineField(iter([a, b, c]))
    a[:] = 0
    first, second = field.nearest([0, 0], radius=1)
    assert first.item is a and second.item is b
    assert first.distance == second.distance == 1
    assert first.offset == 20 and second.offset == 10
    assert field.nearest([0, 0], 5, k=1)[0].item is a
    assert field.nearest([0, 0], 5, k=0) == []
    assert field.nearest([0, 0, 2], 0)[0].item is c
    assert field.nearest([0, 0], 0) == []


def test_slice_projections_query_only_the_indexed_visit():
    line = Polyline(
        [[0, 0], [10, 0], [0, 0], [10, 0]],
        attributes={"time": [0, 10, 30, 60]},
    )
    item = {"visit": PolylineSlice(line, (22, 28))}
    field = PolylineField([item], geometry=lambda entry: entry["visit"])
    assert field.nearest([1, 0], radius=0.5) == []
    [hit] = field.nearest([4, 1], radius=1)
    assert hit.item is item
    assert hit.offset == 2
    np.testing.assert_allclose(hit.geometry, [4, 0, 0])
    visit = hit.item["visit"]
    assert visit.attribute_at("time", hit.offset) == 42
    assert visit.to_source_offset(hit.offset) == 24


def test_slice_end_offset_stays_in_attribute_domain():
    line = Polyline([[0, 0, 0], [10, 0, 10]], attributes={"time": [0, 10]})
    part = PolylineSlice(line, (1.3, 8.1))
    field = PolylineField([part])
    [hit] = field.nearest(part.coords[-1], 0)
    assert hit.offset == part.length
    assert part.attribute_at("time", hit.offset) == part.attributes["time"][-1]
    [chunk] = field.crops([[-1, -1], [9, -1], [9, 1], [-1, 1], [-1, -1]])
    assert chunk.offset_range == (0, part.length)


def test_intersections_distinguish_revisits_from_a_shared_query_vertex():
    item = Polyline([[0, -3, 0], [0, 3, 8]])
    field = PolylineField([item])
    query = PolylineSlice(Polyline([[-4, 0], [2, 0], [-2, 0]]), (1, 9))
    hits = field.intersections(query)
    assert [h.query_offset for h in hits] == [3, 7]
    for hit in hits:
        assert hit.item is item and hit.offset == 5
        np.testing.assert_allclose(hit.geometry, [0, 0, 4])
    query = PolylineRuler([[-1, 0, 10], [0, 0, 10], [1, 0, 10]])
    hits = PolylineField([item, item]).intersections(query, no_geom=True)
    assert len(hits) == 2
    assert all(h.geometry is None and h.query_offset == 1 for h in hits)


def test_crops_keep_slice_offsets_at_a_repeated_endpoint():
    line = Polyline([[0, 0], [4, 0], [4, 0]], attributes={"time": [0, 4, 7]})
    part = PolylineSlice(line, (1, 4))
    ring = np.array([[2, -1], [5, -1], [5, 1], [2, 1], [2, -1]], dtype=float)
    field = PolylineField([part])
    [chunk] = field.crops(ring)
    assert chunk.item is part
    np.testing.assert_allclose(chunk.geometry, [[2, 0, 0], [4, 0, 0]])
    [label] = field.crops(ring, no_geom=True)
    assert label.geometry is None
    assert chunk.offset_range == label.offset_range == (1, 3)
    np.testing.assert_array_equal(part.to_source_offset(chunk.offset_range), [2, 4])
    fc = FastCrossing()
    fc.add_polyline(part.coords)
    assert (
        crop_labels(fc, ring)[0] == list(crop(fc, ring)[0]) == [(0, 1 / 3, 1, 1, 1, 3)]
    )
    collapsed = PolylineField([[[3, 0], [3, 0]]])
    [inside] = collapsed.crops(ring)
    np.testing.assert_array_equal(inside.geometry, [[3, 0, 0], [3, 0, 0]])


def test_empty_field_still_validates_queries():
    field = PolylineField([])
    assert field.nearest([0, 0], 0) == []
    assert field.intersections([[0, 0], [1, 1]]) == []
    assert field.crops([[0, 0], [1, 1], [0, 1], [0, 0]]) == []
    for point in ([0], [0, np.inf], [[0, 0]]):
        with pytest.raises(ValueError, match="finite XY"):
            field.nearest(point, 1)
    for radius in (-1, np.nan, np.inf):
        with pytest.raises(ValueError, match="radius"):
            field.nearest([0, 0], radius)
    with pytest.raises(ValueError, match="non-negative"):
        field.nearest([0, 0], 1, k=-1)
    with pytest.raises(ValueError, match="closed"):
        field.crops([[0, 0], [1, 0], [1, 1]])
    with pytest.raises(ValueError, match="two vertices"):
        PolylineField([[[0, 0]]])
    with pytest.raises(ValueError, match="Cartesian"):
        field.intersections(PolylineRuler([[0, 0, 0], [1, 0, 0]], is_wgs84=True))
