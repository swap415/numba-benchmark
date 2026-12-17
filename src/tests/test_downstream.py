import os
import sys
import unittest
from importlib.util import find_spec

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cases import build_case, iter_cases, seed_for


@unittest.skipUnless(find_spec("numba"), "requires numba")
class DownstreamTest(unittest.TestCase):
    def test_against_numpy(self):
        import numpy as np

        cases = [c for c in iter_cases() if c.id.startswith("downstream/")]
        self.assertEqual(len(cases), 3)
        for case in cases:
            with self.subTest(case=case.id):
                ref, kernel, args = build_case(case, np.random.RandomState(seed_for(case.id)))
                np.testing.assert_allclose(kernel(*args), ref(*args), rtol=1e-10, atol=1e-12)
