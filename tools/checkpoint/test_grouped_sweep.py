"""Run with Spellbook on PYTHONPATH. No cluster or GPUs required."""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import submit_latent_capture as launcher
from latent_runs import LADDER, VARIANTS
from report_latent_intervention import report


class GroupedSweepTest(unittest.TestCase):
    def test_grouping(self):
        from evals import megatron_eval as ev

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpts = root / "_research/results/ckpts/scaling-ladder-v3"
            for size, (step, _, _) in LADDER.items():
                for variant in VARIANTS:
                    folder = ckpts / f"{size}-{variant}-muonmd-test-megachonk/iter_{step:07d}"
                    folder.mkdir(parents=True)
                    (folder / ".metadata").touch()

            def submit(cfg, ckpt_step):
                expected = "afterany:" + str(ids[-3]) if len(ids) >= 3 else None
                self.assertEqual(ev._clean_sbatch_env().get("SBATCH_DEPENDENCY"), expected)
                ids.append(1000 + len(ids))
                self.assertEqual(len(cfg.eval_runs), count)
                size = cfg.model_name.split("-")[0]
                for run in cfg.eval_runs:
                    env = run.env_vars
                    mode = env["LB_INTERVENTION"]
                    audit = Path(env["LB_AUDIT_DIR"])
                    self.assertEqual((audit / f"{mode}.run").read_text(), run.name)
                    row = dict(tokens=30, calls=2, digest="same", mode=mode, fraction=.1, seed=11,
                               subspace_rank=int(env["LB_SUBSPACE_RANK"]), width=LADDER[size][2],
                               layer=int(env["LB_WRITE_LAYER"]), write_sq=1,
                               delta_sq=0 if mode == "clean" else .01)
                    for i in range(4):
                        (audit / f"{mode}-{i}.json").write_text(json.dumps(row))
                    path = Path(cfg.output_dir) / cfg.model_name / f"step_{ckpt_step}" / run.name
                    path.mkdir(parents=True)
                    (path / "results.json").write_text(json.dumps(
                        {"groups": {"uncheatable_eval": {"bits_per_byte,none": .72}}}))
                return str(ids[-1])

            with patch.object(launcher, "ROOT", root), patch.object(ev, "submit", submit):
                for rank, count in (("64", 20), ("normalized", 20), ("both", 40)):
                    out = root / rank
                    ids = []
                    argv = ["test", "--intervene", "--sweep", "--sizes", "0.6b", "8.7b",
                            "--out", str(out), "--rank", rank, "--submit"]
                    with patch.object(sys, "argv", argv):
                        launcher.main()
                    self.assertEqual(len(ids), 6)
                    self.assertEqual(len(list(out.glob("*.sh"))), 6)
                    for script in out.glob("*.sh"):
                        text = script.read_text()
                        self.assertEqual(text.count("LB_INTERVENTION"), count)
                        self.assertLess(len(text.encode()), 125000)
                    missing = next(out.glob("*/audit/*/null-1.json"))
                    missing.unlink()
                    ids = []
                    count = 1
                    with patch.object(sys, "argv", argv + ["--resume"]):
                        launcher.main()
                        launcher.main()
                    self.assertEqual(len(ids), 1)
                    with redirect_stdout(io.StringIO()):
                        for folder in out.glob("*-k*-layer-*"):
                            report(folder)


if __name__ == "__main__":
    unittest.main()
