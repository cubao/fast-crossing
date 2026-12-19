from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, Iterable, TypeVar, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._core import FastCrossing, PolylineRuler, crop, crop_labels
from ._core import KdTree as _KdTree
from .polyline import Polyline, PolylineSlice, as_xyz

_T = TypeVar("_T")


class KDTree:
    def __init__(self, data: np.ndarray, leafsize: int = 10, *args, **kwargs):
        data = np.asarray(data, dtype=np.float64)
        self.tree: _KdTree = _KdTree(data)
        self.tree.set_leafsize(leafsize)

    @staticmethod
    def vec3(arr: np.ndarray):
        return np.r_[arr, 0.0] if len(arr) == 2 else np.asarray(arr, dtype=np.float64)

    def count_neighbors(self, *args, **kwargs):
        raise NotImplementedError

    def query(self, x, k=1, *args, **kwargs):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            xyz = self.vec3(x)
            ii, dd = self.tree.nearest(xyz, k=k)
            return dd, ii
        if isinstance(k, (int, np.integer)):
            ret_ii, ret_dd = [], []
            for xyz in x:
                xyz = self.vec3(xyz)  # noqa: PLW2901
                if k == 1:
                    ii, dd = self.tree.nearest(xyz)
                else:
                    ii, dd = self.tree.nearest(xyz, k=k)
                    ii = ii.tolist()
                    dd = dd.tolist()
                ret_ii.append(ii)
                ret_dd.append(dd)
            return ret_dd, ret_ii
        K = max(k)
        ret_ii, ret_dd = [], []
        for xyz in x:
            xyz = self.vec3(xyz)  # noqa: PLW2901
            ii, dd = self.tree.nearest(xyz, k=K)
            ii = [ii[kk - 1] for kk in k]
            dd = [dd[kk - 1] for kk in k]
            ret_ii.append(ii)
            ret_dd.append(dd)
        return ret_dd, ret_ii

    def query_ball_point(
        self,
        x,
        r,
        p=2.0,
        eps=0,
        workers=1,
        return_sorted=None,
        return_length=False,
        *args,
        **kwargs,
    ):
        """
        https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.query_ball_point.html#scipy.spatial.cKDTree.query_ball_point
        """
        x = np.asarray(x, dtype=np.float64)
        if return_sorted is None:
            # If None, does not sort single point queries, but does sort
            # multi-point queries which was the behavior before this option was
            # added.
            return_sorted = x.ndim != 1
        if x.ndim == 1:
            xyz = self.vec3(x)
            ii, _ = self.tree.nearest(
                xyz,
                radius=r,
                sort=return_sorted,
                return_squared_l2=True,
            )
            if return_length:
                return len(ii)
            return ii.tolist()
        if return_sorted is None:
            return_sorted = True
        if isinstance(r, (int, float, np.number)):
            r = [r] * len(x)
        ret_ii = []
        for pp, rr in zip(x, r):
            xyz = self.vec3(pp)
            ii, _ = self.tree.nearest(
                xyz,
                radius=rr,
                sort=return_sorted,
                return_squared_l2=True,
            )
            ret_ii.append(ii.tolist())
        if return_length:
            ret_ii = [len(ii) for ii in ret_ii]
        return ret_ii

    def query_ball_tree(self, *args, **kwargs):
        raise NotImplementedError

    def query_pairs(self, *args, **kwargs):
        raise NotImplementedError

    def query_distance_matrix(self, *args, **kwargs):
        raise NotImplementedError


# create alias
cKDTree = KDTree


@dataclass(frozen=True, eq=False)
class PolylineProjection(Generic[_T]):
    """Closest point on an indexed item and its local XYZ arc length."""

    item: _T
    distance: float
    offset: float
    geometry: NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class PolylineHit(Generic[_T]):
    """An XY crossing, with separate distances along the query and the item."""

    item: _T
    query_offset: float
    offset: float
    geometry: NDArray[np.float64] | None


@dataclass(frozen=True, eq=False)
class PolylineCrop(Generic[_T]):
    """One interval of an indexed item inside a polygon."""

    item: _T
    offset_range: tuple[float, float]
    geometry: NDArray[np.float64] | None


def _coords(line: ArrayLike | Polyline | PolylineRuler) -> NDArray[np.float64]:
    if isinstance(line, Polyline):
        return line.coords
    if isinstance(line, PolylineRuler):
        if line.is_wgs84():
            raise ValueError("PolylineField requires Cartesian coordinates")
        line = line.polyline()
    xyz = as_xyz(line)
    if len(xyz) < 2:
        raise ValueError("a polyline needs at least two vertices")
    return xyz


def _offset(offsets: NDArray[np.float64], segment: int, t: float) -> float:
    # Slice offsets come from the source. Remeasuring the clipped geometry
    # can round past the endpoint and make an attribute lookup fail.
    a, b = offsets[segment], offsets[segment + 1]
    return float(b if t == 1 else a + t * (b - a))


class PolylineField(Generic[_T]):
    """Index Cartesian lines once, retaining the original items in results.

    Pass XY/XYZ arrays, Polyline objects, slices, or a geometry function that
    extracts a line from each item. Coordinates are captured at construction.
    Every returned offset is measured from the start of the indexed geometry.
    """

    def __init__(
        self,
        items: Iterable[_T],
        *,
        geometry: Callable[[_T], ArrayLike | Polyline | PolylineRuler] | None = None,
    ):
        self._items = tuple(items)
        self._index = FastCrossing()
        self._slice_offsets: dict[int, NDArray[np.float64]] = {}
        for i, item in enumerate(self._items):
            line = (
                geometry(item)
                if geometry is not None
                else cast("ArrayLike | Polyline | PolylineRuler", item)
            )
            self._index.add_polyline(_coords(line), index=i)
            if isinstance(line, PolylineSlice):
                self._slice_offsets[i] = line.offsets
        self._index.finish()

    @property
    def items(self) -> tuple[_T, ...]:
        return self._items

    def nearest(
        self, pt: ArrayLike, radius: float, k: int | None = None
    ) -> list[PolylineProjection[_T]]:
        """Project within an inclusive XYZ radius, breaking ties by input order.

        XY queries use Z=0. Return one hit per item, up to k items (default all).
        """
        point = np.asarray(pt, dtype=np.float64)
        if point.shape not in ((2,), (3,)) or not np.isfinite(point).all():
            raise ValueError("expected a finite XY or XYZ query point")
        if point.size == 2:
            point = np.array([point[0], point[1], 0.0])
        if not np.isfinite(radius) or radius < 0:
            raise ValueError("radius must be finite and non-negative")
        result = []
        for hit in self._index.query(point, radius, k=k):
            i = hit.polyline_index
            offset = hit.offset
            if i in self._slice_offsets:
                offset = _offset(self._slice_offsets[i], hit.segment_index, hit.t)
            result.append(
                PolylineProjection(self._items[i], hit.distance, offset, hit.position)
            )
        return result

    def intersections(
        self, line: ArrayLike | Polyline | PolylineRuler, *, no_geom: bool = False
    ) -> list[PolylineHit[_T]]:
        """Find crossings in XY. The optional XYZ point lies on the indexed item."""
        coords = _coords(line)
        if not self._items:
            return []
        if isinstance(line, Polyline):
            offsets = line.offsets
        elif isinstance(line, PolylineRuler):
            offsets = line.ranges()
        else:
            offsets = PolylineRuler._ranges(coords)
        result = []
        for hit in self._index.intersections(coords):
            _, (t, u), (_, query_seg), (i, seg) = hit
            if i in self._slice_offsets:
                offset = _offset(self._slice_offsets[i], seg, u)
            else:
                ruler = self._index.polyline_ruler(i)
                assert ruler is not None  # label returned by this index
                offset = ruler.range(segment_index=seg, t=u)
            point = None if no_geom else self._index.coordinates(hit)
            result.append(
                PolylineHit(
                    self._items[i], _offset(offsets, query_seg, t), offset, point
                )
            )
        return result

    def crops(
        self, polygon: ArrayLike, *, no_geom: bool = False
    ) -> list[PolylineCrop[_T]]:
        """Clip to a closed XY ring using the boundary rules of crop_labels."""
        ring = np.ascontiguousarray(as_xyz(polygon)[:, :2])
        if len(ring) < 4 or not np.array_equal(ring[0], ring[-1]):
            raise ValueError(
                "expected a closed polygon ring with at least three vertices"
            )
        result = []
        chunks = crop_labels(self._index, ring) if no_geom else crop(self._index, ring)
        for i, parts in chunks.items():
            for label in parts:
                a, t, start, b, u, stop = label
                if i in self._slice_offsets:
                    s = self._slice_offsets[i]
                    interval = (_offset(s, a, t), _offset(s, b, u))
                else:
                    interval = (start, stop)
                coords = parts[label] if isinstance(parts, dict) else None
                result.append(PolylineCrop(self._items[i], interval, coords))
        return result
