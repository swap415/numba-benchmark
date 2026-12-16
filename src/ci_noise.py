"""Compare warm Numba timings under ordinary and randomized input placement."""

import json
import os
import platform
import random
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import numba
import numpy as np
from benchx.methods.paired_relative import multiplier

from benchmark_utils import REPEATS, calibrate
from cases import build_case, seed_for, select_cases


def relocate(x, offset):
    """Preserve strides, including negative strides, at a chosen byte offset mod 64."""
    spans = [(n - 1) * stride for n, stride in zip(x.shape, x.strides)]
    low = sum(min(0, s) for s in spans)
    size = sum(map(abs, spans)) + x.itemsize
    buf = np.empty(size + 63, dtype=np.uint8)
    start = -low + (offset - buf.ctypes.data + low) % 64
    y = np.ndarray(x.shape, x.dtype, buf, start, x.strides)
    y[...] = x
    return y


def elapsed(fn, args, count):
    start = perf_counter_ns()
    for _ in range(count):
        fn(*args)
    return perf_counter_ns() - start


def batches(fn, args):
    fn(*args)
    n = calibrate(fn, args)
    return [elapsed(fn, args, n) // n for _ in range(REPEATS)]


def run(index):
    cases, skipped = select_cases(numba.__version__)
    assert len(cases) == 30 and not skipped
    for case in cases:
        seed = seed_for(case.id)
        ref, fn, original = build_case(case, np.random.RandomState(seed))
        expected = ref(*original)
        rng = random.Random(seed + index)
        modes = ["native", "shifted"]
        if (seed + index) % 2:
            modes.reverse()
        for mode in modes:
            args = original
            if mode == "shifted":
                args = tuple(
                    relocate(x, rng.randrange(0, 64, x.itemsize)) if isinstance(x, np.ndarray) else x
                    for x in original
                )
            actual = fn(*args)
            assert fn.nopython_signatures
            if np.asarray(expected).dtype.kind in "iu":
                np.testing.assert_array_equal(actual, expected)
            else:
                tol = 1e-4 if np.asarray(expected).dtype.itemsize == 4 else 1e-10
                np.testing.assert_allclose(actual, expected, rtol=tol, atol=1e-12)
            del actual
            samples = [batches(fn, args) for _ in range(2)]
            counts = (101, 100) if index % 2 else (100, 101)
            yield {
                "case": case.id, "mode": mode, "round": index,
                "samples": samples,
                "times": {str(n): elapsed(fn, args, n) for n in counts},
                "offsets": [x.ctypes.data % 64 for x in args if isinstance(x, np.ndarray)],
            }


def effects(row):
    first, second = row["samples"]
    a, b = (second, first) if row["round"] % 2 else (first, second)
    return {
        "fixed": min(second) / min(first) - 1,
        "alternating": min(b) / min(a) - 1,
        "median": statistics.median(b) / statistics.median(a) - 1,
        "extra": row["times"]["101"] / row["times"]["100"] - 1,
    }


def summary(rows):
    groups = {}
    for row in rows:
        key = row["case"], row["mode"]
        pairs = groups.setdefault(key, {})
        assert row["round"] not in pairs
        pairs[row["round"]] = effects(row)
    assert len(groups) == 60
    for (case, mode), pairs in groups.items():
        assert sorted(pairs) == list(range(6))
        for method in pairs[0]:
            values = [p[method] for p in pairs.values()]
            se = statistics.stdev(values) / len(values)**0.5
            yield dict(case=case, mode=mode, method=method,
                       effect=statistics.fmean(values), threshold=multiplier(3, 5) * se)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        rows = [json.loads(line) for line in Path("raw.jsonl").read_text().splitlines()]
        print(json.dumps(list(summary(rows))))
    else:
        print(platform.machine(), platform.python_version(), numba.__version__,
              np.__version__, os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None,
              file=sys.stderr)
        for row in run(int(sys.argv[1])):
            print(json.dumps(row), flush=True)
