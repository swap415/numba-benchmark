"""Synthetic inputs and NumPy references for the kernels in THIRD_PARTY.md."""

from . import case


@case("downstream/umap/canberra")
def canberra(rng):
    import numpy as np

    from ._downstream import canberra

    def reference(x, y):
        denom = np.abs(x) + np.abs(y)
        return np.divide(np.abs(x - y), denom, out=np.zeros_like(x), where=denom > 0).sum()

    x, y = rng.standard_normal((2, 100_000))
    x[::10] = y[::10] = 0  # Exercise the shared-zero branch.
    return reference, canberra, (x, y)


@case("downstream/pynndescent/intersection")
def intersection(rng):
    import numpy as np

    from ._downstream import fast_intersection_size

    def reference(x, y):
        return np.intersect1d(x, y, assume_unique=True).size

    # The merge assumes sorted sets and uses uint16 cursors.
    args = tuple(np.unique(rng.randint(100_000, size=32_000, dtype=np.int32)) for _ in range(2))
    return reference, fast_intersection_size, args


@case("downstream/stumpy/welford_nanvar")
def welford_nanvar(rng):
    import numpy as np

    from ._downstream import _welford_nanvar

    def reference(a, w, finite):
        return np.nanvar(np.lib.stride_tricks.sliding_window_view(a, w), axis=1)

    a = rng.standard_normal(16_384)
    a[::1024] = np.nan  # Exercise both recomputation and incremental updates.
    w = 32
    finite = np.lib.stride_tricks.sliding_window_view(np.isfinite(a), w).all(axis=1)
    return reference, _welford_nanvar, (a, w, finite)
