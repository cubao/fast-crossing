"""Piecewise linear maps between scalar samples."""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np

_Vector = Union[np.ndarray, Sequence[float]]
_Values = Union[float, _Vector, Sequence[_Vector]]


class _Axis:
    """One direction of an interval map, in increasing input order."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        if x[0] > x[-1]:
            x, y = x[::-1], y[::-1]
        self.monotone = bool(np.all(x[1:] >= x[:-1]))
        self.strict = bool(np.all(x[1:] > x[:-1]))
        self.x, self.y = x, y
        # Check every adjacent pair, including the interior of a stationary run.
        self.ambiguous = x[1:][(x[1:] == x[:-1]) & (y[1:] != y[:-1])]

    def __call__(self, values: _Values) -> float | np.ndarray:
        q = np.asarray(values, dtype=np.float64)
        x, y = self.x, self.y
        if not np.all((x[0] <= q) & (q <= x[-1])):
            raise ValueError("query outside the finite sample domain")
        if self.strict:
            result = np.interp(q, x, y)
            return float(result) if q.ndim == 0 else result
        if self.ambiguous.size and np.isin(q, self.ambiguous).any():
            raise ValueError("ambiguous value at a repeated sample")
        # Use the adjacent samples on each side of a repeated knot. Exact
        # matches keep the original sample and never divide by a zero span.
        flat = q.ravel()
        right = np.searchsorted(x, flat)
        result = y[right]
        between = x[right] != flat
        if between.any():
            hi = right[between]
            lo = hi - 1
            t = (flat[between] - x[lo]) / (x[hi] - x[lo])
            result[between] = (1 - t) * y[lo] + t * y[hi]
        return float(result[0]) if q.ndim == 0 else result.reshape(q.shape)


class IntervalMap:
    """Interpolate paired 1D samples without extrapolation.

    Source samples must be monotone in either direction. The target only needs
    to be monotone for inverse queries. At repeated inputs the paired outputs
    must agree for the mapping to be defined there.
    """

    def __init__(self, source: _Vector, target: _Vector):
        x = np.array(source, dtype=np.float64, copy=True)
        self._init_samples(x, target)

    def _init_samples(self, x: np.ndarray, target: _Vector) -> None:
        y = np.array(target, dtype=np.float64, copy=True)
        if x.ndim != 1 or x.shape != y.shape or x.size < 2:
            raise ValueError(
                "expected equal sample counts in two 1D arrays of size >= 2"
            )
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("samples must be finite")
        y.flags.writeable = False
        self._target = y
        self._forward = _Axis(x, y)
        if not self._forward.monotone:
            raise ValueError("source samples must be monotone")
        self._inverse = _Axis(y, x)

    @classmethod
    def _attribute(cls, offsets: np.ndarray, samples: _Vector) -> IntervalMap:
        # All attributes on a line share its immutable ruler offsets.
        mapping = cls.__new__(cls)
        mapping._init_samples(offsets, samples)
        return mapping

    def forward(self, values: _Values) -> float | np.ndarray:
        """Convert one or more source values, preserving the query shape."""
        return self._forward(values)

    def inverse(self, values: _Values) -> float | np.ndarray:
        """Convert one or more target values to the source domain."""
        if not self._inverse.monotone:
            raise ValueError("target samples must be monotone for inverse queries")
        return self._inverse(values)
