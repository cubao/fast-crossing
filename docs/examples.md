# Project a point onto a polyline

`FastCrossing.nearest()` searches stored vertices. For a point near the
middle of a long segment, use `nearest_projection()` for a single result or
`query()` for the closest point on each nearby polyline.

```python
from fast_crossing import FastCrossing

crossing = FastCrossing()
crossing.add_polyline([(0, 0), (100, 0)], index=7)
crossing.add_polyline([(0, 5), (100, 5)], index=9)
q = (40, 2, 0)

hit = crossing.nearest_projection(q, radius=3)
assert hit.polyline_index == 7
assert hit.position.tolist() == [40, 0, 0]
assert hit.distance == 2
assert hit.offset == 40
assert hit.ref == (0, 0.4)  # segment index and fraction along it

assert [p.polyline_index for p in crossing.query(q, radius=3)] == [7, 9]
[closest] = crossing.query(q, radius=3, k=1)
assert closest.offset == hit.offset
```

The radius includes its boundary. `query()` sorts by XYZ distance, breaking
ties by polyline index. It returns all matching lines by default, up to
`k` distinct lines when specified, and an empty list for `k=0` or a miss.
`nearest_projection()` returns `None` on a miss. Omit its radius for a global
nearest search.

For direction filtering, pass `direction` and `max_angle_offset` (degrees)
together to `query()`. A positive `max_z_offset` limits the vertical distance
to the projected point. Filtering happens before picking a winner for each
line and before applying `k`.

For `FastCrossing(is_wgs84=True)`, positions are `(lon, lat, z)`. Radius,
distance, offset and height limits are in meters using each ruler's local
scale. Directions are east/north/up vectors.

## How the segment bounds work

The index stores one XY bounding box per segment. A radius query searches
the enclosing box and groups the matching segment indices by polyline.
For hits on segments 2, 3 and 40 of a line that loops back, the ruler
searches the inclusive ranges `[2, 3]` and `[40, 40]`. It skips the intervening
segments. A height filter checks individual candidates so that a nearby
segment on another level cannot hide a valid hit. Exact 3D distances exclude
box hits outside the radius.

For a custom Cartesian bbox, `within_segment_ranges()` returns a single
inclusive envelope per polyline. Use it with `PolylineRuler.nearest()` when
including gaps in that envelope is acceptable:

```python
for pid, (first, last) in crossing.within_segment_ranges(
    min=(37, -1), max=(43, 5)
).items():
    ruler = crossing.polyline_ruler(pid)
    foot, distance, segment, t = ruler.nearest(q, first, last)
    offset = ruler.range(segment_index=segment, t=t)
```

Use `within(min=..., max=..., segment_wise=True)` for the individual
`(polyline_index, segment_index)` labels.

## Search multiple windows

`FastCrossing.bush()` gives access to the segment index. Use
`FlatBush.search_batch()` with an N × 4 array of `[xmin, ymin, xmax, ymax]`
windows or an N × 2 array of `[x, y]` points. A boundary touch counts as a
hit. A hit identifies a segment whose XY **bounding box** meets the window.

```python
import numpy as np

tree = crossing.bush()
windows = np.array([[40, 0, 41, 1], [40, 2, 41, 3], [40, 5, 41, 6]])
ids, offsets = tree.search_batch(windows)
assert offsets.tolist() == [0, 1, 1, 2]  # The middle window has no hits.
assert tree.labels()[ids].tolist() == [[7, 0], [9, 0]]
for i, window in enumerate(windows):
    assert ids[offsets[i] : offsets[i + 1]].tolist() == tree.search(window)
```

Both output arrays have dtype `np.intp` and remain valid after the tree
is released. The search copies the windows and releases the Python GIL
during traversal. IDs refer to insertion order in `boxes()` and `labels()`.
Reacquire the tree and its box and label views after adding polylines.
Traversal order can change when the tree is rebuilt.

## Attach attributes and index a slice

`Polyline` takes a snapshot of Cartesian XY or XYZ coordinates and one
finite scalar per vertex per attribute. XY input gets Z=0. Its read-only
`offsets` are cumulative XYZ lengths from `PolylineRuler`.

```python
from fast_crossing import Polyline, PolylineField, PolylineSlice

track = Polyline([[0, 0], [10, 0], [0, 0]], attributes={"time": [0, 20, 50]})
inbound = PolylineSlice(track, (12, 18))
field = PolylineField([inbound])
[hit] = field.nearest([6, 1], radius=1, k=1)

assert hit.item is inbound
assert hit.offset == 2
assert inbound.to_source_offset(hit.offset) == 14
assert inbound.from_source_offset(14) == 2
assert inbound.attribute_at("time", hit.offset) == 32
assert inbound.offset_at("time", 32) == 2
```

Only the return trip is indexed here. The same XY point occurs earlier on
the track, at offset 6 and time 12. Mapping the local offset back to the
source preserves the visit that produced the hit.

Slices require `0 <= start < stop <= length`. They keep all vertices within
the closed interval and interpolate coordinates and attributes at cuts
inside segments. `IntervalMap` exposes the same scalar or array interpolation
independently. The input samples must be monotone, ascending or descending.
An inverse lookup also requires monotone output samples. Extrapolation and
ambiguous lookups raise `ValueError`.

```python
from fast_crossing import IntervalMap

# A stop at offset 5 lasts from time 10 to time 15.
time_by_offset = IntervalMap([0, 5, 5, 10], [0, 10, 15, 25])
assert time_by_offset.inverse([10, 12, 15]).tolist() == [5, 5, 5]
# time_by_offset.forward(5) raises ValueError because the time is ambiguous.
```

## Intersections and crops on the same field

`PolylineField` accepts lines, slices, coordinate arrays, Cartesian rulers
or objects with a `geometry=` function. It snapshots the indexed coordinates
and returns the original items. For `nearest()`, ties follow input order.
Intersections and crops use XY, with XYZ geometry on the indexed item and
offsets local to the supplied lines. Use `no_geom=True` to skip output
geometry. Crops follow the boundary conventions of `crop_labels()`.

```python
trip = {"line": inbound}
field = PolylineField([trip], geometry=lambda item: item["line"])
[hit] = field.intersections([[6, -1], [6, 1]])
assert hit.item is trip
assert (hit.query_offset, hit.offset) == (1, 2)

ring = [[4, -1], [7, -1], [7, 1], [4, 1], [4, -1]]
[chunk] = field.crops(ring, no_geom=True)
assert chunk.offset_range == (1, 4)
assert inbound.to_source_offset(chunk.offset_range).tolist() == [13, 16]
```
