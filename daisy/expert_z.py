"""Sample unweighted router z-loss on DAiSY training microbatches."""

import torch
import torch.distributed as dist


class ExpertZ:
    def __init__(self, routers):
        self.routers = sorted(routers, key=lambda r: r.layer_number)
        self.layers = [r.layer_number for r in self.routers]
        if not self.layers or len(set(self.layers)) != len(self.layers):
            raise ValueError("Expected one DAiSY router per MoE layer")
        self.batches = []
        self.active = False

    def begin(self):
        # Install only around the training forward, excluding backward recomputation.
        self.active = True
        self.batches.append({})
        for router in self.routers:
            router.routing_observer = self.record

    def end(self):
        for router in self.routers:
            del router.routing_observer
        self.active = False

    @torch.no_grad()
    def record(self, layer, logits, routing_map, padding_mask):
        selected = routing_map.reshape(-1, logits.size(-1))
        z = logits.reshape_as(selected).float().logsumexp(-1).square()
        if padding_mask is not None:
            pad = padding_mask.reshape(-1)
            selected = selected & ~pad[:, None]
            z.masked_fill_(pad, 0)
        assignments = selected.float()
        self.batches[-1][layer] = torch.stack((assignments.T @ z, assignments.sum(0)))

    def finish(self, num_microbatches, group):
        # A rerun replaces the previous attempt. Reduce sums and counts together.
        batches = self.batches[-num_microbatches:]
        self.batches = []
        if len(batches) != num_microbatches:
            raise RuntimeError("Missing training microbatches for expert z-loss")
        stats = torch.stack([torch.stack([b[i] for i in self.layers]) for b in batches]).sum(0)
        if dist.is_initialized():
            dist.all_reduce(stats, group=group)
        return stats

    def report(self, stats):
        values, counts = {}, {}
        for layer, (sums, totals) in zip(self.layers, stats.tolist()):
            counts[layer] = [int(n) for n in totals]
            for expert, (s, n) in enumerate(zip(sums, totals)):
                if n:
                    values[f"router_z_loss/layer_{layer:02d}/expert_{expert:03d}"] = s / n
        return values, counts
