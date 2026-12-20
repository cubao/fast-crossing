"""Run `python benchmarks/benchmark_flatbush.py` with each wheel installed.

Search times are per window. Batch times cover the entire input, including
both output arrays. Versions without search_batch use scalar calls and
assemble the same arrays in Python. Checks run outside the timer.
"""

from __future__ import annotations

import csv
import sys
from functools import partial
from itertools import chain
from statistics import median
from timeit import Timer

import numpy as np

from fast_crossing import FastCrossing, FlatBush, __version__


def measure(name, fn, units=1):
    timer = Timer(fn)
    number = max(1, min(1000, int(0.01 / max(timer.timeit(1), 1e-9))))
    us = 1e6 * median(timer.repeat(7, number)) / (number * units)
    csv.writer(sys.stdout).writerow([__version__, name, round(us, 3)])


def search_all(tree, windows):
    return [tree.search(w) for w in windows]


def scalar_batch(tree, windows):
    rows = search_all(tree, windows)
    offsets = np.cumsum([0, *map(len, rows)], dtype=np.intp)
    return np.fromiter(chain.from_iterable(rows), np.intp, offsets[-1]), offsets


def run():
    rng = np.random.default_rng(31)
    x = np.linspace(0, 1024, 1001)
    y = np.arange(100)[:, None] * 10 + 120 * np.sin(
        x / 53 + rng.uniform(0, 6, (100, 1))
    )
    roads = np.stack(np.broadcast_arrays(x, y), axis=-1)

    def build():
        fc = FastCrossing()
        for road in roads:
            fc.add_polyline(road)
        fc.finish()
        return fc

    def flat():
        tree = FlatBush(100_000)
        for road in roads:
            tree.add(road)
        tree.finish()
        return tree

    csv.writer(sys.stdout).writerow(["version", "operation", "median_us"])
    measure("FastCrossing.build", build)
    measure("FlatBush.build", flat)

    starts = rng.uniform(100, 900, (1024, 2))
    small = np.column_stack([starts, starts + 10])
    wide = np.column_stack([starts[:8], starts[:8] + 500])
    fc = build()
    tree = fc.bush()
    assert tree.size() == 100_000
    boxes = tree.boxes()
    xmin, ymin = np.minimum(boxes[:, :2], boxes[:, 2:]).T
    xmax, ymax = np.maximum(boxes[:, :2], boxes[:, 2:]).T
    batch = getattr(tree, "search_batch", partial(scalar_batch, tree))
    for name, windows in [("small", small), ("wide", wide)]:
        ids, offsets = batch(windows)
        expected, positions = scalar_batch(tree, windows)
        np.testing.assert_array_equal(ids, expected)
        np.testing.assert_array_equal(offsets, positions)
        for i, (x, y, u, v) in enumerate(windows):
            mask = (xmin <= u) & (ymin <= v) & (xmax >= x) & (ymax >= y)
            result = ids[offsets[i] : offsets[i + 1]]
            np.testing.assert_array_equal(np.sort(result), np.flatnonzero(mask))
        measure(f"search.{name}", partial(search_all, tree, windows), len(windows))
        measure(f"batch.{name}.{len(windows)}", partial(batch, windows))

    # A distant point puts the shuffled points into a single global Hilbert cell.
    points = rng.uniform(0, 1024, (100_000, 2))
    for case in ["points", "outlier"]:
        if case == "outlier":
            points[-1] += 1e9
        tree = FlatBush(len(points))
        for x0, y0 in points.tolist():
            tree.add(x0, y0, x0, y0)
        tree.finish()
        probes = small[:32]
        for q in probes:
            inside = ((points >= q[:2]) & (points <= q[2:])).all(axis=1)
            np.testing.assert_array_equal(
                sorted(tree.search(q)), np.flatnonzero(inside)
            )
        measure(f"search.{case}", partial(search_all, tree, probes), len(probes))


if __name__ == "__main__":
    run()
