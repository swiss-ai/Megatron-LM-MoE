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
