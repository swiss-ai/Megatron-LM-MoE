"""Numbered Megatron shards with one little-endian BF16 mmBERT row per indexed sequence."""
import json
from pathlib import Path

import numpy as np

from daisy.pool import PHI_DIM, Pool


def prefixes(root):
    return sorted(p.with_suffix("") for p in Path(root).glob("*.idx") if p.stem.isdecimal())


def _paths(root):
    paths = prefixes(root)
    if not paths or {p.stem for p in Path(root).glob("*.bin") if p.stem.isdecimal()} != {p.name for p in paths}:
        raise ValueError(f"{root}: expected matching numbered .bin/.idx shards")
    return paths


def _open(prefix):
    from megatron.core.datasets.indexed_dataset import IndexedDataset

    ds = IndexedDataset(str(prefix), mmap=True)
    if not len(ds):
        raise ValueError(f"{prefix}: empty shard")
    end = int(ds.index.sequence_pointers[-1]) + int(ds.sequence_lengths[-1]) * np.dtype(ds.index.dtype).itemsize
    if end != prefix.with_suffix(".bin").stat().st_size:
        raise ValueError(f"{prefix}: token file size disagrees with index")
    return ds


def documents(root):
    """Small mixed target or evaluation tranche only."""
    result = []
    for p in _paths(root):
        # Keep the mmap owner alive until the last view has been copied.
        ds = _open(p)
        result.extend(doc.copy() for doc in ds[:])
    if not result:
        raise ValueError(f"{root}: no indexed sequences")
    return result


class TranchePool(Pool):
    def __init__(self, root, cap=8192, embeddings=True, chunk_size=4096):
        root = Path(root)
        paths = _paths(root)
        if cap <= 0 or chunk_size <= 0:
            raise ValueError("cap and chunk_size must be positive")
        self.cap = cap
        self.names = [p.name for p in paths]
        self.shards, self.chunks, self.bits = [], [], []
        if embeddings:
            meta = json.loads((root / "daisy.json").read_text())
            if (meta["complete"], meta["dim"], meta["dtype"], meta["byte_order"]) != (True, PHI_DIM, "bfloat16", "little"):
                raise ValueError(f"{root}: expected complete little-endian BF16 mmBERT data")
            self.mean, self.std = (np.asarray(meta[k], dtype=np.float32) for k in ("mean", "std"))
            if any(x.shape != (PHI_DIM,) or not np.isfinite(x).all() for x in (self.mean, self.std)) or (self.std <= 0).any():
                raise ValueError(f"{root}: invalid feature statistics")
        for i, p in enumerate(paths):
            ds = _open(p)
            self.shards.append(ds)
            n = len(ds)
            self.chunks.extend((i, j, min(j + chunk_size, n)) for j in range(0, n, chunk_size))
            if embeddings:
                stats = json.loads(p.with_suffix(".mmbert.stats.json").read_text())
                file = p.with_suffix(".mmbert")
                size = n * PHI_DIM * 2
                if (stats.get("sequences", stats.get("count")) != n or stats.get("missing", 0)
                        or stats.get("bytes", size) != size or file.stat().st_size != size):
                    raise ValueError(f"{p}: mmBERT rows must match all {n} indexed sequences")
                self.bits.append(np.memmap(file, dtype="<u2", mode="r", shape=(n, PHI_DIM)))

        self.identity = (str(root.resolve()), cap, chunk_size, embeddings,
                         [(name, len(ds)) for name, ds in zip(self.names, self.shards)])

    def chunk_rows(self, c):
        return self.chunks[c]

    def load_tokens(self, c):
        i, start, end = self.chunk_rows(c)
        ds = self.shards[i]
        lengths = ds.sequence_lengths[start:end]
        offsets = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
        ptr = ds.index.sequence_pointers[start:end]
        dtype = ds.index.dtype
        if (lengths <= 0).any() or not np.array_equal(ptr, ptr[0] + offsets[:-1] * np.dtype(dtype).itemsize):
            raise ValueError(f"{self.names[i]} rows {start}:{end}: empty or noncontiguous sequences")
        tokens = ds.bin_reader.read(dtype=dtype, count=int(offsets[-1]), offset=int(ptr[0]))
        return tokens, offsets

    def load_phi(self, c, standardize=True):
        i, start, end = self.chunk_rows(c)
        if not self.bits:
            return np.broadcast_to(np.float16(0), (end - start, PHI_DIM))
        phi = (self.bits[i][start:end].astype(np.uint32) << 16).view(np.float32)
        if standardize:
            phi = (phi - self.mean) / self.std
        if not np.isfinite(phi).all() or np.abs(phi).max() > 65504:
            raise ValueError(f"{self.names[i]} rows {start}:{end}: invalid features")
        return phi.astype(np.float16)
