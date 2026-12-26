"""DAiSY around Megatron's training loop (one instance per process).

Fixed points (step t = the number of optimizer steps already taken, i.e. Megatron's `iteration` before the step):
  before_step(t)   every R steps from the label start on: target gradient -> reference directions (Muon geometry) ->
                   label gates; held-out losses (every R steps from step 0, also for runs without labels)
  forward hook     on label steps (t >= label_start, t % L == 0, references ready) each micro-batch opens a gate sink
  after_step(t)    gather the step's labelled documents (phi, label) to rank 0 -> ridge; every U steps refit and
                   broadcast w to every rank's selector (from the scorer start t0 on); metrics
  save / load      the selector and stream state of every rank and the ridge (rank 0), next to Megatron's checkpoint

Labels are per-token utilities of the document (gradient of its mean token loss): raw gate sums x
(micro-batch loss tokens x number of micro-batches) / the document's loss tokens, undoing Megatron's loss
normalization. Only their per-step ranks enter the ridge.
"""

import json
import os
import time

import numpy as np
import torch
import torch.distributed as dist

from daisy.gates import LabelGates
from daisy.resize import ResizedStream, state_path
from daisy.precond import reference_directions
from daisy.ridge import OnlineScorer
from daisy.targets import RowSet, heldout_losses, heldout_groups, target_gradient, target_groups

_CTL = None


def get_controller():
    return _CTL


def set_controller(c):
    global _CTL
    _CTL = c


def _gather_to0(t, world):
    if world == 1:
        return t
    n = torch.tensor([t.shape[0]], device=t.device)
    sizes = [torch.zeros_like(n) for _ in range(world)]
    dist.all_gather(sizes, n)
    sizes = [int(s) for s in sizes]
    mx = max(sizes)
    pad = torch.zeros((mx - t.shape[0],) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device)
    tp = torch.cat([t, pad]) if mx > t.shape[0] else t
    if dist.get_rank() == 0:
        bufs = [torch.empty_like(tp) for _ in range(world)]
        dist.gather(tp.contiguous(), bufs, dst=0)
        return torch.cat([b[:s] for b, s in zip(bufs, sizes)])
    dist.gather(tp.contiguous(), None, dst=0)
    return None


class DaisyController:
    def __init__(self, args, stream, n_datasets, dataset_names):
        self.args, self.stream = args, stream
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.master = self.rank == 0
        self.learn = bool(args.daisy_learn)
        self.R, self.L, self.U = int(args.daisy_refresh), int(args.daisy_label_every), int(args.daisy_update_every)
        self.label_start, self.t0 = int(args.daisy_label_start), int(args.daisy_scorer_start)
        self.out_dir = args.daisy_out_dir
        self.dataset_names = dataset_names
        self.mix = np.zeros(n_datasets, dtype=np.int64)          # trained tokens per dataset since the last record
        self.ready = False
        self.gates = None
        self.scorer = None
        self.step = None
        self.micro = []                                        # labelled micro-batches of the current step
        self.label_step = False
        self.metrics_f = None
        self.expert_z = None
        self.t_last = time.time()
        if self.master:
            os.makedirs(self.out_dir, exist_ok=True)
            self.metrics_f = open(os.path.join(self.out_dir, "metrics.jsonl"), "a")

    # ------------------------------------------------------------------ setup (first train_step)
    def setup(self, model_chunks, optimizer):
        from megatron.core import parallel_state as ps
        from megatron.core.utils import get_attr_wrapped_model  # noqa: F401
        self.model_chunks, self.optimizer = model_chunks, optimizer
        self.dp_group = ps.get_data_parallel_group()
        self.gate_moe = bool(getattr(self.args, "daisy_gate_moe", False))
        self.expert_dp_group = ps.get_expert_data_parallel_group() if self.gate_moe else None
        self.ep_group = ps.get_expert_model_parallel_group() if self.gate_moe else None
        unwrapped = model_chunks[0]
        while hasattr(unwrapped, "module"):
            unwrapped = unwrapped.module
        self.unwrapped = unwrapped
        if getattr(self.args, "daisy_log_expert_z_loss", False):
            from daisy.expert_z import ExpertZ
            from megatron.core.transformer.moe.router import TopKRouter

            self.expert_z = ExpertZ([m for m in unwrapped.modules() if isinstance(m, TopKRouter)])
        a = self.args
        dev = torch.cuda.current_device()
        dp_rank, dp_world = ps.get_data_parallel_rank(), ps.get_data_parallel_world_size()
        # target rows (labels) and held-out rows (evaluation only)
        self.target_rows = None
        if self.learn:
            # the whole target set, every token read (the last row of each domain padded with masked filler); the
            # target loss is its mean token loss. --daisy-target-tokens (the earlier per-task cap) is not used.
            groups = target_groups(a.daisy_target_dir, a.daisy_targets.split(","))
            self.target_rows = RowSet(groups, a.seq_length, a.micro_batch_size, dp_rank, dp_world, seed=0,
                                      whole_rows=False)
            self.gates = LabelGates(unwrapped, moe=self.gate_moe)
            self.scorer = OnlineScorer(768, self.t0, self.U, a.daisy_ridge_reg, a.daisy_ridge_decay, dev) \
                if self.master else None
            self._log({"event": "gates", "gated_layers": len(self.gates.layers),
                       "gated_params": self.gates.n_gated_params, "gate_moe": self.gate_moe,
                       "moe_layers": len(self.gates.moe_layers), "routers": len(self.gates.router_keys),
                       "expert_matrices": len(self.gates.expert_keys), "moe_params_this_rank": self.gates.n_moe_params,
                       "not_gated_2d": [(n, list(s), k) for n, s, k in self.gates.skipped][:50],
                       "target_rows": self.target_rows.n_rows, "target_groups": self.target_rows.names,
                       "target_docs": [len(groups[g]) for g in self.target_rows.names],
                       "target_tokens": self.target_rows.tokens_per_group.tolist(), "target_read": "whole set"})
        self.heldout = []
        for spec in [s for s in a.daisy_eval.split(",") if s]:
            name, path = spec.split("=", 1)
            groups, limit = heldout_groups(path, a.daisy_eval_max_doc_tokens)
            rs = RowSet(groups, a.seq_length, a.micro_batch_size, dp_rank, dp_world,
                        max_doc_tokens=limit, seed=0, whole_rows=False)
            self.heldout.append((name, rs))
        self._log({"event": "setup", "learn": self.learn, "lambda": a.daisy_select_mult, "R": self.R, "L": self.L,
                   "U": self.U, "label_start": self.label_start, "t0": self.t0, "precond": a.daisy_precond,
                   "heldout": {n: {"groups": rs.names, "rows": rs.n_rows, "tokens": rs.tokens_per_group.tolist()}
                               for n, rs in self.heldout}})
        self.ready = True
        if self._pending_scorer_state is not None and self.master:
            self.scorer.load_state_dict(self._pending_scorer_state)
        self._pending_scorer_state = None

    _pending_scorer_state = None

    # ------------------------------------------------------------------ logging
    def _log(self, rec):
        if self.master and self.metrics_f is not None:
            rec = {"step": self.step, "time": time.time(), **rec}
            self.metrics_f.write(json.dumps(rec, default=float) + "\n")
            self.metrics_f.flush()

    # ------------------------------------------------------------------ train-step hooks
    def before_step(self, t, get_batch_fn):
        self.step = t
        self.micro = []
        if self.scorer is not None:
            self.scorer.before_step(t)
        if t % self.R == 0 or (self.learn and not self.gates.ready() and t >= self.label_start):
            rec = {"event": "refresh"}
            t1 = time.time()
            if self.learn and t >= self.label_start:
                grads, tl = target_gradient(self.model_chunks, self.target_rows, self.gates.weights(),
                                            get_batch_fn, self.dp_group, expert_dp_group=self.expert_dp_group)
                refs, info = reference_directions(self.optimizer, self.gates.weights(), grads,
                                                  mode=self.args.daisy_precond, dp_group=self.dp_group,
                                                  expert_dp_group=self.expert_dp_group)
                cos = self._cos(grads, refs)
                if self.gate_moe:           # rank 0's share: dense + routers, its own local experts
                    moe = set(self.gates.router_keys) | self.gates.expert_keys
                    for tag, keys in (("router", set(self.gates.router_keys)), ("experts", self.gates.expert_keys),
                                      ("dense", set(grads) - moe)):
                        rec[f"cos_grad_ref_{tag}"] = self._cos({k: grads[k] for k in keys}, {k: refs[k] for k in keys})
                        rec[f"grad_norm_{tag}"] = sum(float(grads[k].float().pow(2).sum()) for k in keys) ** 0.5
                self.gates.set_refs(refs)
                del grads, refs
                # target_mean: the loss the gradient is of, the token-weighted mean over the groups (domains)
                rec.update({"target_loss": tl, "target_mean": float(np.average(list(tl.values()),
                                                                              weights=self.target_rows.tokens_per_group)),
                            "precond": info,
                            "cos_grad_ref": cos})
            rec["seconds_target"] = time.time() - t1
            t2 = time.time()
            for name, rs in self.heldout:
                hl = heldout_losses(self.model_chunks[0], rs, get_batch_fn, self.dp_group)
                rec[f"heldout/{name}"] = hl
                rec[f"heldout_mean/{name}"] = float(np.average(list(hl.values()), weights=rs.tokens_per_group))
            rec["seconds_heldout"] = time.time() - t2
            self._log(rec)
        self.label_step = (self.learn and t >= self.label_start and t % self.L == 0 and self.gates.ready())
        chk, chk_ranks = (getattr(self.args, "daisy_check_gates", False),
                          getattr(self.args, "daisy_check_gates_ranks", False))
        if self.label_step and (chk or chk_ranks) and not getattr(self, "_checked", False):
            self._checked = True
            if chk:
                self.check_gates(get_batch_fn)
            if chk_ranks:
                self.check_gates_ranks(get_batch_fn)

    def check_gates_ranks(self, get_batch_fn, n_docs=4):
        """Per-rank attribution check (once, --daisy-check-gates-ranks; 2026-12-04, before the expert/router runs).
        check_gates gives every rank the same documents and compares labels summed over the EP group, which cannot
        see a label term returned to the wrong rank. Here every rank labels its OWN documents (distinct across all
        ranks, as on a real label step), in one forward/backward with all ranks' losses, exactly as training does.
        Each (rank, document) gate label is compared, without any summation over ranks, with an explicit label: a
        backward in which only that rank's document carries loss (every rank runs the forward and backward, so the
        expert all-to-all completes), its local gated-weight gradients dotted with the references and summed over
        ALL ranks (dense and router gradients sit on the source rank, expert gradients on the ranks holding the
        experts it routed to). A shifted comparison (rank r's gate labels against rank r+1's explicit labels) shows
        how far apart distinct documents' labels are, i.e. how large a misattribution would look."""
        from daisy.targets import pack_docs, rows_to_batch, model_losses, frozen_routers
        a = self.args
        dev = torch.cuda.current_device()
        t_start = time.time()
        world, rank = self.world, self.rank
        pool = [d for docs in target_groups(a.daisy_target_dir, a.daisy_targets.split(",")).values() for d in docs]
        if len(pool) < world * n_docs:
            raise RuntimeError(f"check_gates_ranks: {len(pool)} target documents for {world} ranks x {n_docs}")
        docs = [d[:1500] for d in pool[rank * n_docs:(rank + 1) * n_docs]]
        # the documents really differ across ranks: gather a hash of each and require them all distinct
        h = torch.tensor([hash(tuple(int(x) for x in d)) & 0x7FFFFFFFFFFF for d in docs], device=dev, dtype=torch.long)
        hs = [torch.zeros_like(h) for _ in range(world)]
        dist.all_gather(hs, h)
        hs = torch.cat(hs).tolist()
        distinct = len(set(hs)) == len(hs)
        rows, slot = pack_docs(docs, a.seq_length, seed=0, whole_rows=False)
        n = torch.tensor([min(rows.shape[0], a.micro_batch_size)], device=dev)
        dist.all_reduce(n, op=dist.ReduceOp.MIN)                 # the same number of rows on every rank
        rows, slot = rows[:int(n)], slot[:int(n)]
        batch, tslot = rows_to_batch(rows, slot)
        tslot = tslot.to(dev).long()
        mask = batch["loss_mask"].reshape(-1).to(dev)
        model = self.model_chunks[0]
        refs = {k: r.float() for k, r in self.gates.refs.items()}
        weights = self.gates.weights()
        kind = {k: ("router" if k in self.gates.router_keys else "expert" if k in self.gates.expert_keys else "dense")
                for k in weights}
        # (1) gate labels: every rank's own documents in one pass, as on a label step
        for m in self.model_chunks:
            m.zero_grad_buffer()
        with model.no_sync(), frozen_routers(model):
            sink = self.gates.open(rows.shape[0] * a.seq_length, dev)
            tl = model_losses(model, batch, get_batch_fn)
            self.gates.close()
            (tl * mask).sum().backward()
        ids = torch.where(tslot >= 0, tslot, torch.full_like(tslot, n_docs))
        gate = torch.zeros(n_docs + 1, device=dev, dtype=torch.float64).index_add_(
            0, ids, (sink.acc * mask).double())[:n_docs]
        ntok = torch.zeros(n_docs + 1, device=dev).index_add_(0, ids, mask)[:n_docs]
        gate_all = [torch.zeros_like(gate) for _ in range(world)]
        dist.all_gather(gate_all, gate)
        gate_all = torch.stack(gate_all)                          # (world, n_docs)
        # (2) explicit labels: one source (rank, document) at a time, summed over every rank's local weights
        expl = torch.zeros(world, n_docs, 3, device=dev, dtype=torch.float64)   # dense, router, expert parts
        parts = ("dense", "router", "expert")
        for src in range(world):
            for d in range(n_docs):
                for m in self.model_chunks:
                    m.zero_grad_buffer()
                with model.no_sync(), frozen_routers(model):
                    tl = model_losses(model, batch, get_batch_fn)
                    w_src = 1.0 if rank == src else 0.0
                    (tl * mask * (tslot == d).float() * w_src).sum().backward()
                loc = torch.zeros(3, device=dev, dtype=torch.float64)
                for k, w in weights.items():
                    loc[parts.index(kind[k])] += float((w.main_grad.float() * refs[k]).sum())
                dist.all_reduce(loc)
                expl[src, d] = loc
        for m in self.model_chunks:
            m.zero_grad_buffer()
        tot = expl.sum(-1)
        rel = ((gate_all - tot).abs() / tot.abs().clamp_min(1e-12))
        shifted = ((gate_all - tot.roll(-1, dims=0)).abs() / tot.roll(-1, dims=0).abs().clamp_min(1e-12))
        rec = {"event": "check_gates_ranks", "world": world, "n_docs": n_docs, "gate_moe": self.gate_moe,
               "docs_distinct": distinct, "rows": int(n), "doc_tokens_rank0": ntok.tolist(),
               "gate": gate_all.tolist(), "explicit": tot.tolist(),
               "explicit_parts": {p: expl[..., i].tolist() for i, p in enumerate(parts)},
               "rel_err": rel.tolist(), "rel_err_max": float(rel.max()), "rel_err_median": float(rel.median()),
               "shifted_rel_err_min": float(shifted.min()), "shifted_rel_err_median": float(shifted.median()),
               "moe_share_median": float((expl[..., 1:].sum(-1).abs() / tot.abs().clamp_min(1e-12)).median()),
               "seconds": time.time() - t_start}
        self._log(rec)
        if self.master:
            print(f"[daisy] check_gates_ranks: world {world} x {n_docs} docs (distinct {distinct}), rel err max "
                  f"{rec['rel_err_max']:.2e} median {rec['rel_err_median']:.2e}; shifted (rank r vs r+1) min "
                  f"{rec['shifted_rel_err_min']:.2e} median {rec['shifted_rel_err_median']:.2e}; router+expert share "
                  f"of |label| median {rec['moe_share_median']:.3f}; {rec['seconds']:.0f} s", flush=True)

    def check_gates(self, get_batch_fn, n_docs=4):
        """Self-check inside the real model (once, --daisy-check-gates): (1) the gate labels of a few packed target
        documents against explicit per-document weight gradients (main_grad, one backward per document) dotted with
        the references; (2) the Muon VJP against central finite differences of the optimizer's orthogonalization."""
        from daisy.precond import muon_state_map, muon_vjp
        from daisy.targets import pack_docs, rows_to_batch, model_losses, frozen_routers
        a = self.args
        dev = torch.cuda.current_device()
        pool = [d for docs in target_groups(a.daisy_target_dir, a.daisy_targets.split(",")).values() for d in docs]
        docs = [d[:1500] for d in pool[:n_docs]]
        rows, slot = pack_docs(docs, a.seq_length, seed=0, whole_rows=False)
        rows, slot = rows[:a.micro_batch_size], slot[:a.micro_batch_size]
        batch, tslot = rows_to_batch(rows, slot)
        tslot = tslot.to(dev).long()
        model = self.model_chunks[0]
        refs = {n: r.float() for n, r in self.gates.refs.items()}
        weights = self.gates.weights()
        for m in self.model_chunks:
            m.zero_grad_buffer()
        with model.no_sync(), frozen_routers(model):       # MoE: no router state / metric updates
            sink = self.gates.open(rows.shape[0] * a.seq_length, dev)
            tl = model_losses(model, batch, get_batch_fn)
            self.gates.close()
            mask = batch["loss_mask"].reshape(-1).to(dev)
            (tl * mask).sum().backward()
        ids = torch.where(tslot >= 0, tslot, torch.full_like(tslot, n_docs))
        gate = torch.zeros(n_docs + 1, device=dev).index_add_(0, ids, sink.acc * mask)[:n_docs]
        expl = torch.zeros(n_docs, device=dev, dtype=torch.float64)
        for d in range(n_docs):
            for m in self.model_chunks:
                m.zero_grad_buffer()
            with model.no_sync(), frozen_routers(model):
                tl = model_losses(model, batch, get_batch_fn)
                (tl * mask * (tslot == d).float()).sum().backward()
            expl[d] = sum(float((w.main_grad.float() * refs[n]).sum()) for n, w in weights.items())
        for m in self.model_chunks:
            m.zero_grad_buffer()
        rec = {"event": "check_gates"}
        if self.gate_moe and self.ep_group is not None and dist.is_initialized():
            # every EP rank labels the same documents: a rank's expert gradients hold its EP peers' tokens and its
            # gate sums hold its own tokens' expert terms (carried back), so the two agree summed over the EP group
            rec["gate_rank"], rec["explicit_rank"] = gate.tolist(), expl.tolist()
            gate = gate.double()
            dist.all_reduce(gate, group=self.ep_group)
            dist.all_reduce(expl, group=self.ep_group)
            rec["ep_summed"] = True
        rel = (gate.double() - expl).abs() / expl.abs().clamp_min(1e-12)
        rec.update({"gate": gate.tolist(), "explicit": expl.tolist(), "rel_err": rel.tolist()})
        if self.args.daisy_precond == "md_vjp":
            # md_decoupling: simulated optimizer steps (finite differences) against the reference formula, on up to
            # three matrices this rank owns (one of them QKV-split when there is one)
            from daisy.precond import md_state_map, md_step_fd_check
            mmap = md_state_map(self.optimizer)
            vj, kinds = [], set()
            for n, w in weights.items():
                ent = mmap.get(id(w))
                if ent is None or ent[0].state.get(ent[1], {}).get("exp_avg") is None:
                    continue
                inner, main_p, group = ent
                kind = ("router" if n in self.gates.router_keys else "expert" if n in self.gates.expert_keys else
                        "qkv" if inner.is_qkv_fn(main_p) else "other")
                if kind in kinds and len(vj) >= 2:
                    continue
                kinds.add(kind)
                try:
                    vj.append({"layer": n, "kind": kind, **md_step_fd_check(inner, main_p, group, seed=len(vj))})
                except Exception as e:  # noqa: BLE001 -- a failed check is logged, never fatal
                    vj.append({"layer": n, "kind": kind, "error": repr(e)})
                if len(vj) == (5 if self.gate_moe else 3):
                    break
            rec["md_step_check"] = vj
            self._log(rec)
            if self.master:
                print(f"[daisy] check_gates: gate {rec['gate']} explicit {rec['explicit']} rel {rec['rel_err']}; "
                      f"md step check {vj}", flush=True)
            return
        # Muon VJP vs finite differences on two owned matrices with momentum (highest fp32 matmul precision)
        smap = muon_state_map(self.optimizer)
        vj = []
        for n, w in weights.items():
            ent = smap.get(id(w))
            if ent is None or ent[1] is None:
                continue
            inner, buf = ent
            old = getattr(inner, "fp32_matmul_prec", "medium")
            inner.fp32_matmul_prec = "highest"
            try:
                g = torch.Generator(device=dev).manual_seed(len(vj))
                G = torch.randn(w.shape, device=dev, generator=g)
                E = torch.randn(w.shape, device=dev, generator=g)
                K = muon_vjp(inner, w, buf, G)
                eps = 1e-3 * float(buf.float().norm()) / float(E.norm())
                old_mode = inner.mode
                inner.mode = "blockwise"
                try:
                    from daisy.precond import _matmul_precision
                    with torch.no_grad(), _matmul_precision("highest"):
                        fp = inner.orthogonalize(w, (buf.float() + eps * E))
                        fm = inner.orthogonalize(w, (buf.float() - eps * E))
                finally:
                    inner.mode = old_mode
                fd = float((G * (fp - fm)).sum()) / (2 * eps)
                vj.append({"layer": n, "vjp": float((K * E).sum()), "fd": fd})
            finally:
                inner.fp32_matmul_prec = old
            if len(vj) == 2:
                break
        rec["muon_vjp_check"] = vj
        self._log(rec)
        if self.master:
            print(f"[daisy] check_gates: gate {rec['gate']} explicit {rec['explicit']} rel {rec['rel_err']}; "
                  f"vjp {vj}", flush=True)

    @staticmethod
    def _cos(a, b):
        num = sum(float((a[n].float() * b[n].float()).sum()) for n in a)
        na = sum(float(a[n].float().pow(2).sum()) for n in a) ** 0.5
        nb = sum(float(b[n].float().pow(2).sum()) for n in b) ** 0.5
        return num / max(na * nb, 1e-30)

    def on_microbatch(self, meta, loss_mask):
        """forward_step, before the model's forward: record the micro-batch; open its gate sink on label steps."""
        if self.expert_z is not None and (self.step + 1) % self.args.daisy_metrics_every == 0:
            self.expert_z.begin()
        keys = meta["daisy_key"]
        ds = (keys >> 48).numpy()
        slot = meta["daisy_slot"]
        ntok = np.bincount(slot.numpy(), minlength=len(keys))
        np.add.at(self.mix, ds, ntok)
        if self.args.daisy_log_keys:          # order-sensitive hash of the trained items (resume exactness checks)
            h = int(np.bitwise_xor.reduce((keys.numpy().astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15))
                                          ^ np.arange(len(keys), dtype=np.uint64))) if len(keys) else 0
            self.key_hash = (getattr(self, "key_hash", 0) * 1000003 + (h & 0x7FFFFFFF)) % 2147483647
        if not self.label_step:
            return
        dev = loss_mask.device
        sink = self.gates.open(loss_mask.numel(), dev)
        self.micro.append({"sink": sink, "slot": slot.to(dev, non_blocking=True).long(),
                           "mask": loss_mask.reshape(-1).float(), "phi": meta["daisy_phi"], "key": keys,
                           "random": meta["daisy_random"]})

    def after_forward(self):
        if self.expert_z is not None and self.expert_z.active:
            self.expert_z.end()
        if self.gates is not None:
            self.gates.close()

    def after_step(self, t, num_microbatches):
        """t = the step just trained (Megatron iteration before the increment)."""
        done = t + 1
        if isinstance(self.stream, ResizedStream):
            self.stream.check_boundary()
            if num_microbatches != self.stream.per_rank:
                raise ValueError("DAiSY microbatch count changed during resized training")
        if self.label_step and self.micro:
            phis, ys, keys, ntgts = [], [], [], []
            for mb in self.micro:
                sink, slot, mask = mb["sink"], mb["slot"], mb["mask"]
                n_items = len(mb["key"])
                ntgt = torch.zeros(n_items, device=slot.device).index_add_(0, slot, mask)
                raw = torch.zeros(n_items, device=slot.device).index_add_(0, slot, sink.acc * mask)
                scale = float(mask.sum()) * num_microbatches
                live = ntgt > 0
                y = raw * scale / ntgt.clamp_min(1)
                phis.append(mb["phi"].to(slot.device)[live].float())
                ys.append(y[live])
                keys.append(mb["key"].to(slot.device)[live])
                ntgts.append(ntgt[live])
            phi = _gather_to0(torch.cat(phis), self.world)
            y = _gather_to0(torch.cat(ys), self.world)
            k = _gather_to0(torch.cat(keys), self.world)
            if self.master:
                self.scorer.on_labels(phi, y)
                if self.args.daisy_dump_labels:
                    self._dump(t, k, y)
        self.micro = []
        if self.learn and done % self.U == 0:
            # rank 0 refits the ridge; with selection on (lambda > 1) every rank's selector gets its weights
            buf = torch.full((769,), float("nan"), device=torch.cuda.current_device())
            if self.master:
                self.scorer.maybe_update(done)
                if self.scorer.weights() is not None:
                    buf.copy_(self.scorer.weights())
            if float(self.args.daisy_select_mult) > 1 and done >= self.t0:
                if self.world > 1:
                    dist.broadcast(buf, 0)
                if not torch.isnan(buf).any():
                    self.stream.set_weights(buf.cpu().numpy())
        if self.args.daisy_log_keys:
            kh = torch.tensor([getattr(self, "key_hash", 0)], dtype=torch.float64, device=torch.cuda.current_device())
            allh = [torch.zeros_like(kh) for _ in range(self.world)]
            if self.world > 1:
                dist.all_gather(allh, kh)
            else:
                allh = [kh]
            self._log({"event": "keys", "done": done, "hash": [int(x.item()) for x in allh]})
            self.key_hash = 0
        if done % self.args.daisy_metrics_every == 0:
            if self.expert_z is not None:
                from megatron.training.global_vars import get_wandb_writer

                stats = self.expert_z.finish(num_microbatches, self.dp_group)
                writer = get_wandb_writer()
                if self.master or writer is not None:
                    values, counts = self.expert_z.report(stats)
                    self._log(dict(event="expert_z_loss", done=done, values=values, counts=counts))
                    if writer is not None:
                        writer.log(values, done)
            self._metrics(done)

    def _metrics(self, done):
        mix = torch.from_numpy(self.mix).cuda()
        if isinstance(self.stream, ResizedStream):
            stats, docs = self.stream.totals(), self.stream.totals(docs=True)
        else:
            stats, docs = self.stream.stats, self.stream.docs.stats
        st = torch.tensor([float(v) for v in stats.values()], device=mix.device, dtype=torch.float64)
        dst = torch.tensor([float(v) for v in docs.values()], device=mix.device,
                           dtype=torch.float64)
        if self.world > 1:
            dist.all_reduce(mix)
            dist.all_reduce(st)
            dist.all_reduce(dst)
        rec = {"event": "metrics", "done": done,
               "mix_tokens": {self.dataset_names[i]: int(v) for i, v in enumerate(mix.tolist()) if v},
               "stream": dict(zip(stats.keys(), st.tolist())),
               "docs": dict(zip(docs.keys(), dst.tolist())),
               "seconds": time.time() - self.t_last}
        if self.scorer is not None and self.master:
            rec["scorer"] = self.scorer.pop_metrics()
        self._log(rec)
        self.mix[:] = 0
        self.t_last = time.time()

    def _dump(self, t, keys, y):
        d = os.path.join(self.out_dir, "labels")
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, f"step{t:07d}.npz"), key=keys.cpu().numpy(), y=y.float().cpu().numpy())

    # ------------------------------------------------------------------ checkpoint
    def save(self, ckpt_dir, iteration):
        mix = self.mix
        if isinstance(self.stream, ResizedStream):
            self.stream.check_boundary()
            # Some physical ranks own no checkpoint. Preserve the pending global
            # dataset histogram on logical stream zero, without changing live counters.
            pending = torch.from_numpy(self.mix).cuda()
            dist.reduce(pending, dst=0)
            mix = pending.cpu().numpy() if self.master else np.zeros_like(mix)
            owned = {i: self.stream.streams[i] for i in self.stream.owners}
        else:
            owned = {self.rank: self.stream}
        for i, stream in owned.items():
            p = state_path(ckpt_dir, iteration, i)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            st = {"stream": stream.state_dict(), "mix": mix}
            if i == 0 and self.scorer is not None:
                st["scorer"] = self.scorer.state_dict()
            torch.save(st, p + ".tmp")
            os.replace(p + ".tmp", p)
            mix = np.zeros_like(mix)

    def load(self, ckpt_dir, iteration):
        resized = isinstance(self.stream, ResizedStream)
        streams = self.stream.streams if resized else {self.rank: self.stream}
        self.mix.fill(0)
        for i, stream in streams.items():
            p = state_path(ckpt_dir, iteration, i)
            if not os.path.exists(p):
                raise FileNotFoundError(f"DAiSY state for iteration {iteration} not found: {p}")
            st = torch.load(p, weights_only=False)
            stream.load_state_dict(st["stream"])
            if not resized or i in self.stream.owners:
                self.mix += st["mix"]
                if i == 0:
                    self._pending_scorer_state = st.get("scorer")
