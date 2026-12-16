"""BenchX controls for independent Python workers on GitHub-hosted runners."""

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
    np.testing.assert_allclose(fn(*args), ref(*args), rtol=1e-10)
    assert fn.nopython_signatures
    return fn, args


def bench_calls(name, extra, side):
    fn, args = prepare(name)
    for _ in range(100 + extra * side):
        fn(*args)


bench_calls.params = [
    ["sum/float64/C", "mean/float64/F", "add/float64/C"],
    [0, 1],
    [0, 1],
]
bench_calls.param_names = ["name", "extra", "side"]
