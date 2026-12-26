"""Keep indexed DAiSY streams stable when resuming on a different DP layout."""

import os

import torch
import torch.distributed as dist


def state_path(root, iteration, stream_id):
    return os.path.join(root, "daisy_state", f"iter_{iteration:07d}", f"rank{stream_id:05d}.pt")


def checkpoint_stream_count(root, iteration):
    # Only rank zero reads the (potentially large) ridge state to discover the layout.
    count = 0
    distributed = dist.is_initialized()
    if not distributed or dist.get_rank() == 0:
        state = torch.load(state_path(root, iteration, 0), map_location="cpu", weights_only=False)
        config = state["stream"].get("tranche")
        if config:
            count = int(config[1])
    if distributed:
        buf = torch.tensor(count, device="cuda" if dist.get_backend() == "nccl" else "cpu")
        dist.broadcast(buf, 0)
        count = int(buf.item())
    if count <= 0:
        raise ValueError("Expected an indexed DAiSY tranche checkpoint with a saved stream count")
    return count


def partition(streams, world, rank, microbatches):
    """Intersect the physical rank's slice with the original stream-major global batch."""
    if min(streams, world, microbatches) <= 0 or microbatches % world or microbatches % streams:
        raise ValueError(f"GBS/MBS ({microbatches}) must divide evenly across both "
                         f"{streams} saved streams and {world} DP ranks")
    per_rank, per_stream = microbatches // world, microbatches // streams
    start, stop = rank * per_rank, (rank + 1) * per_rank
    for i in range(start // per_stream, (stop - 1) // per_stream + 1):
        yield i, max(0, start - i * per_stream), min(per_stream, stop - i * per_stream)


class ResizedStream:
    """Replay selection plans on overlapping ranks, packing only the local slice.

    Every copy advances through the entire logical step before the scorer changes.
    Only the copy containing offset zero contributes statistics and checkpoints.
    """

    def __init__(self, factory, streams, world, rank, microbatches):
        self.parts = list(partition(streams, world, rank, microbatches))
        self.streams = {i: factory(i, streams) for i, _, _ in self.parts}
        self.owners = [i for i, start, _ in self.parts if start == 0]
        self.per_stream = microbatches // streams
        self.per_rank = microbatches // world
        self.position = 0
        self.schedule = [(i, start if j == start else 0,
                          self.per_stream - end if j == end - 1 else 0)
                         for i, start, end in self.parts for j in range(start, end)]

    def __iter__(self):
        return self

    def __next__(self):
        i, before, after = self.schedule[self.position]
        stream = self.streams[i]
        for _ in range(before):
            stream.plan()
        batch = next(stream)
        for _ in range(after):
            stream.plan()
        self.position = (self.position + 1) % self.per_rank
        return batch

    def check_boundary(self):
        if self.position:
            raise RuntimeError("DAiSY stream resize requires a complete optimizer batch")

    def set_weights(self, weights):
        self.check_boundary()
        for stream in self.streams.values():
            stream.set_weights(weights)

    def totals(self, docs=False):
        def counters(stream):
            return stream.docs.stats if docs else stream.stats
        keys = counters(next(iter(self.streams.values())))
        return {k: sum(counters(self.streams[i])[k] for i in self.owners) for k in keys}
