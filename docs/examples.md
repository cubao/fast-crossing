# Project a point onto a polyline

`FastCrossing.nearest()` finds the nearest **stored vertex**. Use
`nearest_projection()` to find the nearest point **anywhere on a segment**:

```python
from fast_crossing import FastCrossing

crossing = FastCrossing()
crossing.add_polyline([(0, 0), (10, 0)], index=7)
q = (4, 2, 0)

hit = crossing.nearest_projection(q, radius=3.0)
if hit is not None:
    segment, t = hit.ref
    ruler = crossing.polyline_ruler(hit.polyline_index)
    offset = ruler.range(segment_index=segment, t=t)
    print(hit.position, hit.distance, hit.polyline_index, offset)
    # [4. 0. 0.] 2.0 7 4.0
```

Omit `radius` to search for the global nearest projection. With a radius,
`nearest_projection()` returns `None` if no segment is close enough.
`crossing.query(q, radius=3.0)` returns the closest eligible projection per
polyline, sorted by distance. To filter by direction, pass `direction` and
`max_angle_offset` (degrees) together. A positive `max_z_offset` rejects
projections whose vertical offset exceeds that limit before selecting the
closest hit per polyline.

Distances include Z. With `is_wgs84=True`, positions are `(lon, lat, z)`,
distances and radius are in meters (using each ruler's local scale), and the
filter direction is an east/north/up vector.

## Project over a segment range

For a custom Cartesian bbox, use `within_segment_ranges()` to get
`{polyline_index: (seg_min, seg_max)}` and pass the inclusive bounds directly to
the ruler:

```python
px, py, _ = q
R = 3.0
for pid, (seg_min, seg_max) in crossing.within_segment_ranges(
    min=(px - R, py - R), max=(px + R, py + R)
).items():
    ruler = crossing.polyline_ruler(pid)
    foot, distance, segment, t = ruler.nearest(q, seg_min, seg_max)
    if distance <= R:
        offset = ruler.range(segment_index=segment, t=t)
```

A segment range is an envelope of overlapping segment boxes and may include
segments in between that did not hit the box. The existing
`within(min=..., max=..., segment_wise=True)` still returns individual
`(polyline_index, segment_index)` labels. For a radius search, prefer `query()`
or `nearest_projection()`: they project only onto segments whose boxes hit.
