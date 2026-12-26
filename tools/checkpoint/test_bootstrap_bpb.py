import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bootstrap_bpb import MODELS, analyze, paired


class BootstrapTest(unittest.TestCase):
    def test_pairing(self):
        lb = {(0, "a"): (1, 1), (1, "b"): (27, 9)}
        baseline = {(1, "b"): (31.5, 9), (0, "a"): (1.5, 1)}
        scores, samples = paired([lb, baseline], 500, np.random.default_rng(5))
        np.testing.assert_allclose(scores, [2.8, 3.3])
        np.testing.assert_allclose(samples, .5)
        with self.assertRaisesRegex(ValueError, "hashes"):
            paired([lb, {(0, "z"): (1, 1)}], 1, np.random.default_rng())
        with self.assertRaisesRegex(ValueError, "byte counts"):
            paired([lb, {**lb, (0, "a"): (1, 2)}], 1, np.random.default_rng())

    def test_full_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, model in enumerate(MODELS):
                path = root / "eval" / ("3b-" + model) / "step_17345/full"
                path.mkdir(parents=True)
                data = {"groups": {"uncheatable_eval": {"bits_per_byte,none": 8+i}},
                        "results": {}, "n-samples": {}}
                for j in range(1, 16):
                    task = f"UE_{j}"
                    data["results"][task] = {"bits_per_byte,none": j+i}
                    data["n-samples"][task] = {"original": 2, "effective": 2}
                    with (path / f"samples_{task}_stamp.jsonl").open("w") as f:
                        for d in range(2):
                            print(json.dumps({"doc_id": d, "doc_hash": str(d),
                                              "bits_per_byte": [-math.log(2)*j*(j+i), j]}), file=f)
                (path / "results_stamp.json").write_text(json.dumps(data))
            rows = list(analyze(root, "3b", 100, 42))
            self.assertEqual(len(rows), 32)
            np.testing.assert_allclose(rows[-1][4:9], [8, 10, 2, 2, 2])
            candidate = root / "new" / "eval" / "3b-lb-gqa"
            candidate.parent.mkdir(parents=True)
            import shutil
            shutil.copytree(root / "eval" / "3b-lb", candidate)
            rows = list(analyze(root / "new", "3b", 100, 42, ("lb-gqa", *MODELS), root))
            self.assertEqual(len(rows), 48)
            np.testing.assert_allclose(rows[-3][4:9], [8, 8, 0, 0, 0])
            (path / "samples_UE_1_stamp.jsonl").unlink()
            with self.assertRaisesRegex(ValueError, "sample log"):
                list(analyze(root, "3b", 100, 42))


if __name__ == "__main__":
    unittest.main()
