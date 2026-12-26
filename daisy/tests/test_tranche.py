import json

import numpy as np
import pytest
import torch

from daisy.stream import DocStream, SelectingStream
from daisy.targets import heldout_groups, target_groups
from daisy.tranche import TranchePool
from megatron.core.datasets.indexed_dataset import IndexedDatasetBuilder


@pytest.fixture
def root(tmp_path):
    for i in range(2):
        path = str(tmp_path / f"{i:05}")
        builder = IndexedDatasetBuilder(path + ".bin", dtype=np.int32)
        for j in range(12):
            builder.add_item(torch.tensor([1, 10 + i * 12 + j, 2]))
            builder.end_document()
        builder.finalize(path + ".idx")
        x = np.arange(12, dtype=np.float32) + 10 + i * 12
        (np.repeat(x, 768).view(np.uint32) >> 16).astype("<u2").tofile(path + ".mmbert")
        (tmp_path / f"{i:05}.mmbert.stats.json").write_text(json.dumps(
            {"count": 12, "missing": 0, "bytes": 12 * 1536}))
    (tmp_path / "daisy.json").write_text(json.dumps(dict(
        complete=True, dtype="bfloat16", byte_order="little", dim=768, mean=[2]*768, std=[2]*768)))
    return tmp_path


def test_packed_alignment_and_resume(root):
    pool = TranchePool(root, chunk_size=3)
    for rank in range(2):
        def stream():
            docs = DocStream(pool, rank, 2, open_chunks=1, prefetch=0)
            return SelectingStream(docs, 1, 5, 2, 42, rank)
        s = stream()
        s.set_weights(np.ones(769))
        batch = next(s)
        for key, phi in zip(batch["daisy_key"].tolist(), batch["daisy_phi"]):
            token = 10 + (key >> 48) * 12 + ((key >> 8) & 255)
            assert torch.all(phi == (token - 2) / 2)
        assert batch["tokens"][0, 1] == batch["daisy_phi"][0, 0]*2 + 2
        restored = stream()
        restored.mult = 3
        with pytest.raises(ValueError, match="configuration changed"):
            restored.load_state_dict(s.state_dict())
        restored.mult = 2
        restored.load_state_dict(s.state_dict())
        for _ in range(4):
            assert torch.equal(next(s)["tokens"], next(restored)["tokens"])


def test_mixed_and_uniform(root):
    (root / "daisy.json").unlink()
    pool = TranchePool(root, embeddings=False)
    assert not pool.load_phi(0).any()
    groups, limit = heldout_groups(root, 2048)
    assert limit is None and list(groups) == [root.name]
    assert len(groups[root.name]) == 24
    assert target_groups(root)[root.name][-1].tolist() == [1, 33, 2]


@pytest.mark.parametrize("bad", ["short", "missing", "count"])
def test_bad_sidecar(root, bad):
    if bad == "short":
        (root / "00001.mmbert").write_bytes(b"")
    else:
        (root / "00001.mmbert.stats.json").write_text(json.dumps(
            {"count": 11 if bad == "count" else 12, "missing": int(bad == "missing")}))
    with pytest.raises(ValueError, match="mmBERT rows"):
        TranchePool(root)


@pytest.mark.parametrize("logical,physical,mb", [(2, 4, 20), (4, 5, 20), (5, 4, 20)])
@pytest.mark.parametrize("mult,learn", [(1, False), (4, False), (4, True)])
def test_resize_roundtrip(root, logical, physical, mb, mult, learn, monkeypatch):
    from types import SimpleNamespace
    from daisy.controller import DaisyController
    from daisy.resize import ResizedStream, checkpoint_stream_count

    pool = TranchePool(root, chunk_size=2, embeddings=learn)

    def factory(i, n):
        docs = DocStream(pool, i, n, open_chunks=2, prefetch=0)
        return SelectingStream(docs, 1, 3, mult, 42, i)

    def controller(rank, stream):
        c = DaisyController.__new__(DaisyController)
        c.rank, c.master, c.stream = rank, rank == 0, stream
        c.mix = np.array([rank + 1], dtype=np.int64)
        c.scorer = SimpleNamespace(state_dict=lambda: {"updates": 7}) if learn and not rank else None
        return c

    original = [factory(i, logical) for i in range(logical)]
    for i, stream in enumerate(original):
        if learn:
            stream.set_weights(np.ones(769))
        next(stream)
        controller(i, stream).save(root, 5000)
    assert checkpoint_stream_count(root, 5000) == logical
    live = [controller(r, ResizedStream(factory, logical, physical, r, mb)) for r in range(physical)]
    for ctl in live:
        ctl.load(root, 5000)
    assert sum(c.mix.item() for c in live) == sum(range(1, logical + 1))

    def compare(streams):
        expected = [next(s) for s in original for _ in range(mb // logical)]
        actual = [next(s) for s in streams for _ in range(mb // len(streams))]
        for a, b in zip(expected, actual, strict=True):
            for key in a:
                assert torch.equal(a[key], b[key]), key

    for step in range(2):
        compare([c.stream for c in live])
        if learn:
            for s in original + [c.stream for c in live]:
                s.set_weights(-np.ones(769))
        assert sum(c.stream.totals()["microbatches"] for c in live) == logical + (step + 1) * mb

    # Simulate the checkpoint histogram reduction on CPU.
    monkeypatch.setattr(torch.Tensor, "cuda", lambda t: t.clone())
    total = sum(c.mix.item() for c in live)
    monkeypatch.setattr(torch.distributed, "reduce", lambda t, dst: t.fill_(total))
    for c in live:
        c.save(root, 5002)
    assert checkpoint_stream_count(root, 5002) == logical
    restored = [controller(i, factory(i, logical)) for i in range(logical)]
    for c in restored:
        c.load(root, 5002)
    assert sum(c.mix.item() for c in restored) == total
    if learn:
        assert restored[0]._pending_scorer_state == {"updates": 7}
    compare([c.stream for c in restored])


def test_production_layouts():
    from daisy.resize import partition

    for logical, physical, mb in [(32, 64, 320), (2048, 2560, 10240), (2560, 2048, 10240)]:
        slices = [list(partition(logical, physical, r, mb)) for r in range(physical)]
        assert all(sum(b - a for _, a, b in parts) == mb // physical for parts in slices)
        assert [i for parts in slices for i, a, _ in parts if a == 0] == list(range(logical))
        assert [i * (mb // logical) + j for parts in slices for i, a, b in parts
                for j in range(a, b)] == list(range(mb))
    with pytest.raises(ValueError, match="GBS/MBS"):
        list(partition(2048, 2560, 0, 6144))
