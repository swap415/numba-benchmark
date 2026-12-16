import os
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from benchmark_utils import measure  # noqa: E402


class TimingTest(unittest.TestCase):
    def test_batch_averages_in_execution_order(self):
        fn = Mock()
        ticks = [0, 25_000_000, 0, 11, 20, 26, 30, 39, 40, 54, 60, 72]
        with patch("benchmark_utils.time.perf_counter_ns", side_effect=ticks):
            self.assertEqual(measure(fn, ()), [5, 3, 4, 7, 6])
        self.assertEqual(fn.call_count, 12)  # warm-up, calibration, 5 × 2 calls
