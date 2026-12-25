"""CPU checks for the sampled MuonMD gradient diagnostics."""

import unittest
from unittest.mock import patch

import torch

from megatron.core.optimizer import md_grad_norm_logging as log


def parameter(kind, values, axis=None):
    grad = torch.tensor(values, dtype=torch.float32)
    param = torch.nn.Parameter(torch.zeros_like(grad))
    setattr(param, f"is_md_{kind}_parameter", True)
    param.grad = grad
    param.partition_dim = axis
    return param


class TestMDGradNormLogging(unittest.TestCase):
    def tearDown(self):
        log.set_active(False)

    def test_preclip(self):
        head = parameter("output", [[3, 4]])
        embedding = parameter("embedding", [[6, 8]])
        norm = parameter("final_norm", [12, 5])
        log.set_active(True)
        log.record_parameters([head, embedding, norm], torch.tensor([10.0]), 2.0)
        coeff = 2.0 / (10.0 + 1e-6)
        row = torch.tensor([7.0]) * coeff
        col = torch.tensor([8.0, 15.0]) * coeff
        log.record_head_gains({"row_gain": row, "col_gain": col}, None)
        stats = log.collect("cpu", 1)
        self.assertEqual(stats["md_grad_norm/embedding"], 10)
        self.assertEqual(stats["md_grad_norm/lm_head"], 5)
        self.assertEqual(stats["md_grad_norm/final_rmsnorm_gain"], 13)
        self.assertAlmostEqual(stats["md_grad_norm/lm_head_row_gain"], 7, places=5)
        self.assertAlmostEqual(stats["md_grad_norm/lm_head_col_gain"], 17, places=5)
        self.assertEqual(head.grad.tolist(), [[3, 4]])
        self.assertEqual(log.collect("cpu", 1), {})

    def test_shards_and_replicas(self):
        contributions = []
        with patch.object(torch.distributed, "is_initialized", return_value=True), patch.object(
            torch.distributed, "all_reduce", side_effect=contributions.append
        ):
            for value in (3, 4, 3, 4):
                log.set_active(True)
                log.record_parameters([parameter("output", [[value]], 0)], 1, 0)
                log.record_head_gains(
                    {"row_gain": torch.tensor([float(value)]), "col_gain": torch.tensor([7.0])},
                    0,
                )
                log.collect("cpu", 2)
            # A pipeline rank without the head receives the same global metrics.
            log.set_active(True)
            with patch.object(torch.distributed, "all_reduce", lambda x: x.add_(sum(contributions))):
                stats = log.collect("cpu", 2)
        self.assertEqual(stats, {
            "md_grad_norm/lm_head": 5,
            "md_grad_norm/lm_head_row_gain": 5,
            "md_grad_norm/lm_head_col_gain": 7,
        })

    def test_disabled_and_discarded_step(self):
        log.set_active(True)
        log.record_parameters([parameter("output", [[9]])], 10, 1)
        log.set_active(False)
        with patch.object(torch.distributed, "all_reduce") as reduce:
            self.assertEqual(log.collect("cpu", 1), {})
            reduce.assert_not_called()
        log.set_active(True)
        self.assertEqual(log.collect("cpu", 1), {})


if __name__ == "__main__":
    unittest.main()
