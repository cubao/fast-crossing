"""Cartesian polylines with attributes indexed by distance along the line."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._core import PolylineRuler
from .interval import IntervalMap


def as_xyz(coords: ArrayLike) -> NDArray[np.float64]:
    """Return contiguous, finite XYZ coordinates, padding XY input with zero Z."""
    xyz = np.asarray(coords, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] not in (2, 3):
        raise ValueError("expected an array of shape (N, 2) or (N, 3)")
    if not np.isfinite(xyz).all():
        raise ValueError("coordinates contain NaN or infinity")
    if xyz.shape[1] == 2:
        padded = np.zeros((len(xyz), 3))
        padded[:, :2] = xyz
        return padded
    return np.ascontiguousarray(xyz)


@dataclass(frozen=True, eq=False, init=False)
class Polyline:
    """An immutable Cartesian XYZ snapshot with named scalar samples per vertex."""

    coords: NDArray[np.float64]
    offsets: NDArray[np.float64]
    attributes: Mapping[str, NDArray[np.float64]]
    _maps: Mapping[str, IntervalMap] = field(repr=False)

    def __init__(
        self, coords: ArrayLike, *, attributes: Mapping[str, ArrayLike] | None = None
    ):
        xyz = as_xyz(coords)
        if len(xyz) < 2:
            raise ValueError("a polyline needs at least two vertices")
        ruler = PolylineRuler(xyz)
        # Both views keep the native snapshot alive.
        self._init_line(ruler.polyline(), ruler.ranges(), attributes or {})

    def _init_line(
        self,
        coords: NDArray[np.float64],
        offsets: NDArray[np.float64],
        attributes: Mapping[str, ArrayLike],
    ) -> None:
        if not np.isfinite(offsets).all():
            raise ValueError("polyline length must be finite")
        coords.flags.writeable = offsets.flags.writeable = False
        maps = {
            name: IntervalMap._attribute(offsets, values)
            for name, values in attributes.items()
        }
        samples = {name: mapping._target for name, mapping in maps.items()}
        object.__setattr__(self, "coords", coords)
        object.__setattr__(self, "offsets", offsets)
        object.__setattr__(self, "attributes", MappingProxyType(samples))
        object.__setattr__(self, "_maps", maps)

    @property
    def length(self) -> float:
        """Total XYZ arc length."""
        return float(self.offsets[-1])

    def attribute_at(self, name: str, offset: ArrayLike) -> float | NDArray[np.float64]:
        """Look up an attribute at local arc length(s)."""
        return self._maps[name].forward(offset)

    def offset_at(self, name: str, value: ArrayLike) -> float | NDArray[np.float64]:
        """Look up local arc length(s) from a monotone attribute."""
        return self._maps[name].inverse(value)


@dataclass(frozen=True, eq=False, init=False)
class PolylineSlice(Polyline):
    """A closed interval of a polyline, with its own zero-based offsets."""

    source: Polyline
    offset_range: tuple[float, float]
    _source_map: IntervalMap = field(repr=False)

    def __init__(self, polyline: Polyline, offset_range: tuple[float, float]):
        start, stop = map(float, offset_range)
        if not 0 <= start < stop <= polyline.length:
            raise ValueError("expected 0 <= start < stop <= source length")

        # Include every vertex at either boundary, even during a stop. For
        # boundaries inside a segment, replace the outer bracketing sample.
        s = polyline.offsets
        first = int(np.searchsorted(s, start, side="left"))
        last = int(np.searchsorted(s, stop, side="right")) - 1
        if s[first] > start:
            first -= 1
        if s[last] < stop:
            last += 1

        cuts = []
        for i, j, offset in ((first, first + 1, start), (last, last - 1, stop)):
            if s[i] == offset:
                continue
            # Interpolate from the closer endpoint to retain small offsets
            # even when the enclosing segment is very long.
            a, b = (i, j) if abs(offset - s[i]) <= abs(offset - s[j]) else (j, i)
            t = (offset - s[a]) / (s[b] - s[a])
            cuts.append((i - first, a, b, t))

        def cut(values: NDArray[np.float64]) -> NDArray[np.float64]:
            part = values[first : last + 1].copy()
            for i, a, b, t in cuts:
                part[i] = values[a] + t * (values[b] - values[a])
            return part

        local = s[first : last + 1] - start
        local[0], local[-1] = 0.0, stop - start
        samples = {name: cut(y) for name, y in polyline.attributes.items()}
        self._init_line(cut(polyline.coords), local, samples)
        object.__setattr__(self, "source", polyline)
        object.__setattr__(self, "offset_range", (start, stop))
        object.__setattr__(
            self, "_source_map", IntervalMap([0, self.length], [start, stop])
        )

    def to_source_offset(self, offset: ArrayLike) -> float | NDArray[np.float64]:
        """Convert local offsets to distances along the source polyline."""
        return self._source_map.forward(offset)

    def from_source_offset(self, offset: ArrayLike) -> float | NDArray[np.float64]:
        """Convert source offsets inside this slice to local distances."""
        return self._source_map.inverse(offset)
