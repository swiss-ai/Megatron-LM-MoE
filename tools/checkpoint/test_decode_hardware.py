"""Run from tools/checkpoint with python -m unittest test_decode_hardware."""
import csv
import tempfile
import unittest
from pathlib import Path

from decode_hardware import METRICS, WIDTHS, estimate, parse_profile
from block_memory import SIZES, summarize_times


class TestHardware(unittest.TestCase):
    def test_model(self):
        for size, (width, _) in SIZES.items():
            for mode in WIDTHS[size][1]:
                data = estimate(size, mode, "attention", 8, 8192)
                block = estimate(size, mode, "block", 8, 8192)
                extra = width // 128 if mode == "lb-decoupled" else 0
                self.assertEqual(data["cache_bytes"], (width + 2 * extra) * 8 * 8192)
                self.assertGreater(block["modeled_matmul_flops"], data["modeled_matmul_flops"])
        for mode, intensity in (("gqa", 4), ("lb-gqa", 4), ("mla", 23), ("lb-decoupled", 35328/1560)):
            self.assertAlmostEqual(estimate("8.7b", mode, "attention", 1, 8192)
                                   ["ideal_core_flops_per_cache_byte"], intensity)

    def test_one_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.csv"
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["ID", *METRICS.values()])
                w.writerow(["", "byte", "byte", "nsecond", "%", "%", "%"])
                w.writerow(["0", "1,000", "200", "12", "50", "24", "n/a"])
            result = parse_profile(path)
            self.assertEqual(result["profiled_GB_s"], 100)
            self.assertEqual(result["tensor_active_pct"], "")
            with path.open("a", newline="") as f:
                csv.writer(f).writerow(["1", "300", "400", "5", "80", "50", "20"])
            with self.assertRaises(ValueError):
                parse_profile(path)

    def test_decode_rate(self):
        self.assertEqual(summarize_times([100, 300], 8)["tokens_per_s"], 40000)


if __name__ == "__main__":
    unittest.main()
