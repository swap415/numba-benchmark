"""BenchX controls for independent Python workers on GitHub-hosted runners."""

import re
import sys
from functools import cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import build_case, iter_cases, seed_for  # noqa: E402


@cache
def prepare(name):
    case = next(c for c in iter_cases() if c.id == name)
    ref, fn, args = build_case(case, np.random.RandomState(seed_for(name)))
    expected = ref(*args)
    tol = 1e-4 if np.asarray(expected).dtype.itemsize == 4 else 1e-10
    np.testing.assert_allclose(fn(*args), expected, rtol=tol, atol=1e-12)
    assert fn.nopython_signatures
    return fn, args


def bench_calls(name, extra, side):
    fn, args = prepare(name)
    for _ in range(100 + extra * side):
        fn(*args)


bench_calls.params = [
    [case.id for case in iter_cases()],
    [0, 1],
    [0, 1],
]
bench_calls.param_names = ["name", "extra", "side"]


def shard_filter(index):
    return "|".join(re.escape(repr(name)) for name in bench_calls.params[0][index::5])


if __name__ == "__main__":
    print(shard_filter(int(sys.argv[1])))
