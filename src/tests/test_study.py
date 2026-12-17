import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bench  # noqa: E402
import study  # noqa: E402
from benchmark_utils import randomized_inputs  # noqa: E402


@unittest.skipUnless(find_spec("numpy"), "requires numpy")
class LayoutTest(unittest.TestCase):
    def test_views_and_scalar_arguments(self):
        import numpy as np

        x = np.arange(48).reshape(6, 8)
        args = (x.T, x[::-1, ::2], x[:, 1:], 1)
        first = randomized_inputs(args, 42)
        second = randomized_inputs(args, 42)
        self.assertEqual(first[-1], 1)
        for original, a, b in zip(args[:-1], first, second):
            np.testing.assert_array_equal(original, a)
            self.assertEqual(a.strides, original.strides)
            self.assertEqual(a.ctypes.data % 64, b.ctypes.data % 64)


def document(commit, cpu, ns):
    case = dict(id="sum", order=10, numpy_ns=200, numba_ns=ns, speedup=200 / ns,
                compile_ns=0, samples=dict(numpy_ns=[200] * 5, numba_ns=[ns] * 5,
                                           input_offsets_mod64=[0]))
    entry = dict(python="3.13", numpy="2.2", numba="0.68", llvmlite="0.50",
                 sysinfo={"CPU Name": cpu}, cases=[case])
    return dict(commit=commit, date="2026-12-16", measurements={"linux|3.13|2.2": entry})


class ComparisonTest(unittest.TestCase):
    def test_previous_matching_cpu(self):
        history = [document("a", "one", 100), document("b", "two", 40),
                   document("c", "one", 105)]
        text = bench.comparison_markdown(history, "c")
        self.assertIn("Baseline: `a`", text)
        self.assertIn("+5.00%", text)
        text = bench.comparison_markdown(history, "b")
        self.assertIn("No earlier result", text)
        self.assertIn("| sum |", text)

    def test_no_duplicate_commit_or_legacy_samples_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in (1, 2):
                d = document("a", "cpu", i)
                entry = d["measurements"]["linux|3.13|2.2"]
                entry["timestamp"] = str(i)
                del entry["cases"][0]["samples"]
                bench.write_json(Path(tmp) / f"{i}.json", d)
            data = bench.report_payload(bench.load_results(tmp))
            self.assertEqual(data["commits"], ["a"])
            point, = data["data"]["linux|3.13|2.2"]["sum"]
            self.assertEqual(point["numba_ns"], 2)
            self.assertNotIn("study", point)


@unittest.skipUnless(find_spec("scipy"), "requires scipy")
class StudyTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        for i in range(6):
            for mode in ("native", "shifted"):
                for slot in (0, 1):
                    d = document("a", "cpu", 100 + slot)
                    if mode == "shifted":
                        d["measurements"]["linux|3.13|2.2"]["layout_seed"] = i
                    bench.write_json(self.path / f"{mode}-{i}-{slot}.json", d)

    def test_same_revision_pairs(self):
        d = study.summarize(self.path)
        point = bench.report_payload([d])["data"]["linux|3.13|2.2"]["sum"][0]
        methods = point["study"]["native"]
        self.assertAlmostEqual(methods["Fixed best"]["Numba"]["effect"], 0.01)
        self.assertAlmostEqual(methods["Alternating best"]["Numba"]["effect"],
                               (1.01 + 100 / 101) / 2 - 1)
        self.assertNotIn("Compile", methods["Alternating median"])
        self.assertIn("6 pairs", bench.summary_markdown([d]))
        self.assertEqual(point["numba_ns"], 100)

    def test_unmatched_layout(self):
        path = self.path / "shifted-3-1.json"
        d = json.loads(path.read_text())
        row = d["measurements"]["linux|3.13|2.2"]["cases"][0]
        row["samples"]["input_offsets_mod64"] = [8]
        bench.write_json(path, d)
        with self.assertRaisesRegex(ValueError, "unmatched"):
            study.summarize(self.path)

    def test_missing_slot(self):
        (self.path / "native-1-0.json").unlink()
        with self.assertRaisesRegex(ValueError, "complete rounds"):
            study.summarize(self.path)

    def test_mixed_cpu(self):
        path = self.path / "native-0-1.json"
        d = json.loads(path.read_text())
        d["measurements"]["linux|3.13|2.2"]["sysinfo"]["CPU Name"] = "other"
        bench.write_json(path, d)
        with self.assertRaisesRegex(ValueError, "CPU"):
            study.summarize(self.path)
