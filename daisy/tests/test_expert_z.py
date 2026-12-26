from types import SimpleNamespace

import torch

from daisy.expert_z import ExpertZ


def test_selected_expert_means(monkeypatch):
    router = SimpleNamespace(layer_number=2)
    tracker = ExpertZ([router])
    logits = torch.tensor([[[1., 2., 3.]], [[3., 4., 1.]], [[99., 99., 99.]]], requires_grad=True)
    z = logits.detach().logsumexp(-1).square().flatten()
    mask = torch.tensor([[False], [False], [True]])
    for selected in ([[0, 0, 1], [0, 0, 1]], [[1, 1, 0], [1, 0, 0]], [[1, 0, 0], [0, 1, 0]]):
        tracker.begin()
        routes = torch.tensor(selected + [[0, 1, 1]], dtype=torch.bool)
        router.routing_observer(2, logits, routes, mask)
        tracker.end()
        assert not hasattr(router, "routing_observer")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def reduce(stats, group):
        assert group == "dp"
        stats[0, :, 0] += torch.tensor([5., 1.])

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    stats = tracker.finish(2, "dp")
    assert not stats.requires_grad
    values, counts = tracker.report(stats)
    assert counts == {2: [4, 2, 0]}
    assert len(values) == 2
    torch.testing.assert_close(torch.tensor(values["router_z_loss/layer_02/expert_000"]),
                               (2 * z[0] + z[1] + 5) / 4)
    torch.testing.assert_close(torch.tensor(values["router_z_loss/layer_02/expert_001"]), z[:2].mean())
