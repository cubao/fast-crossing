from __future__ import annotations

import numpy as np
import pytest

from fast_crossing import IntervalMap, Polyline, PolylineRuler, PolylineSlice, as_xyz


def test_interval_map_both_directions():
    source = np.array([6, 4, 0])
    target = np.array([0, 4, 5])
    mapping = IntervalMap(source, target)
    source[:] = target[:] = 0
    assert mapping.forward(5) == 2
    assert mapping.inverse(4.5) == 2
    values = np.array([[0, 1, 4], [5, 6, 3]])
    np.testing.assert_allclose(mapping.inverse(mapping.forward(values)), values)
    assert mapping.forward(np.empty((2, 0))).shape == (2, 0)
    for invalid in (-1, 7, np.nan, np.inf):
        with pytest.raises(ValueError, match="outside"):
            mapping.forward([0, invalid])
    with pytest.raises(ValueError, match="monotone"):
        IntervalMap([0, 2, 1], [0, 1, 2])
    with pytest.raises(ValueError, match="finite"):
        IntervalMap([0, 1], [1, np.inf])


def test_repeated_knots_check_interior_and_interpolate_on_either_side():
    mapping = IntervalMap([4, 3, 3, 3, 1], [0, 5, 6, 5, 10])
    np.testing.assert_allclose(mapping.forward([2, 3.5]), [7.5, 2.5])
    with pytest.raises(ValueError, match="ambiguous"):
        mapping.forward([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="monotone"):
        mapping.inverse(4)
    constant = IntervalMap([1, 1], [2, 2])
    assert constant.forward(1) == 2
    assert constant.inverse(2) == 1


def test_xyz_attribute_snapshot_and_slice():
    coords = np.array([[0, 0, 0], [0, 0, 3], [3, 4, 3]])
    samples = np.array([20, 14, 9])
    line = Polyline(coords, attributes={"remaining": samples})
    coords[:] = samples[:] = 0
    assert line.length == 8
    part = PolylineSlice(line, (1, 5.5))
    assert part.source is line
    np.testing.assert_allclose(part.coords, [[0, 0, 1], [0, 0, 3], [1.5, 2, 3]])
    np.testing.assert_array_equal(part.offsets, [0, 2, 4.5])
    np.testing.assert_array_equal(part.attributes["remaining"], [18, 14, 11.5])
    assert part.attribute_at("remaining", 1) == 16
    assert part.offset_at("remaining", 13) == 3
    assert part.to_source_offset(3) == 4
    np.testing.assert_array_equal(part.from_source_offset([1, 5.5]), [0, 4.5])
    for current in (line, part):
        for data in (current.coords, current.offsets, current.attributes["remaining"]):
            assert not data.flags.writeable
        with pytest.raises(TypeError):
            current.attributes["other"] = samples
        with pytest.raises(KeyError):
            current.attribute_at("other", 0)
    with pytest.raises(ValueError, match="outside"):
        part.to_source_offset(5)
    with pytest.raises(ValueError, match="outside"):
        part.from_source_offset(0)


def test_stationary_vertices_survive_both_slice_boundaries():
    line = Polyline(
        [[0, 0], [1, 0], [1, 0], [3, 0], [3, 0], [4, 0]],
        attributes={"time": [0, 1, 5, 7, 12, 13]},
    )
    part = PolylineSlice(line, (1, 3))
    np.testing.assert_array_equal(part.offsets, [0, 0, 2, 2])
    np.testing.assert_array_equal(part.attributes["time"], [1, 5, 7, 12])
    np.testing.assert_allclose(part.offset_at("time", [2, 6, 8]), [0, 1, 2])
    assert part.attribute_at("time", 1) == 6
    for offset in (0, 2):
        with pytest.raises(ValueError, match="ambiguous"):
            part.attribute_at("time", offset)
    middle = PolylineSlice(part, (0.5, 1.5))
    np.testing.assert_allclose(middle.attributes["time"], [5.5, 6.5])
    np.testing.assert_allclose(middle.coords, [[1.5, 0, 0], [2.5, 0, 0]])


def test_polyline_validation():
    xy = np.arange(6).reshape(2, 3).T
    assert as_xyz(xy).flags.c_contiguous
    assert as_xyz(xy).dtype == np.float64
    np.testing.assert_array_equal(as_xyz(xy)[:, 2], 0)
    for coords in (np.empty((0, 2)), [[0, 0]], [[0, np.nan], [1, 0]], [1, 2]):
        with pytest.raises(ValueError, match="vertices|shape|NaN"):
            Polyline(coords)
    for samples in ([1, 2], [1, 2, np.nan], [[0, 1, 2]]):
        with pytest.raises(ValueError, match="sample"):
            Polyline(xy, attributes={"time": samples})
    line = Polyline(xy)
    for bounds in ((0, 0), (2, 1), (-1, 1), (0, 10), (0, np.nan)):
        with pytest.raises(ValueError, match="start < stop"):
            PolylineSlice(line, bounds)


def test_short_slice_at_the_start_of_a_long_segment():
    line = Polyline([[0, 0], [1e18, 0]], attributes={"time": [0, 1e18]})
    part = PolylineSlice(line, (1, 2))
    np.testing.assert_allclose(part.coords[:, 0], [1, 2])
    np.testing.assert_allclose(part.attributes["time"], [1, 2])


def test_slice_endpoints_match_the_ruler_exactly():
    line = Polyline([[0, 0], [3, 4]], attributes={"time": [0, 17]})
    ruler = PolylineRuler(line.coords)
    part = PolylineSlice(line, (2.9, 3.3))
    for i, offset in enumerate(part.offset_range):
        np.testing.assert_array_equal(part.coords[i], ruler.along(offset))
        assert part.attributes["time"][i] == line.attribute_at("time", offset)
