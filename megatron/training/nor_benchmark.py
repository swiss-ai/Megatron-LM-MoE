"""Opt-in v4 training throughput measurements, one record per synchronized window."""

import json
import os
import time

import torch
import torch.distributed as dist


class NORBenchmark:
    def __init__(self, args, model, iteration):
        from megatron.core.transformer.residual_gate import NestedResidualGate, ResidualGate

        run, size, mode = args.nor_benchmark.split("/")
        world = dist.get_world_size()
        if iteration or args.consumed_train_samples or args.train_iters != 120:
            raise ValueError("Benchmark requires a fresh 120-step run")
        if world != {"0.6b": 32, "3b": 64, "8.7b": 96}[size]:
            raise ValueError("Unexpected benchmark world size")
        layers = args.num_layers
        modules = [m for chunk in model for m in chunk.modules()]
        gates = [m for m in modules if type(m) is ResidualGate]
        outer = [m for m in modules if isinstance(m, NestedResidualGate)]
        nested = mode in ("noentrynoscale", "norfast")
        expected = 0 if mode == "plain" else (3 if nested else 2) * layers
        if len(gates) != expected or any(m.fast != mode.endswith("fast") for m in gates):
            raise ValueError("Unexpected gate count or implementation")
        if len(outer) != layers * nested or (nested and not (
            args.nor_skip_entry_norm and args.nor_skip_entry_scale and not args.nor_skip_exit_norm
        )):
            raise ValueError("Unexpected NOR layout")
        # No benchmark checkpoints, including the usual final save.
        args.save = None
        args.eval_interval = args.train_iters + 1
        self.batch = args.global_batch_size
        self.meta = dict(
            run=run, size=size, mode=mode, job=os.getenv("SLURM_JOB_ID"), world=world,
            gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), dtype=str(args.params_dtype),
            batch=self.batch, seq=args.seq_length, micro=args.micro_batch_size,
            tp=args.tensor_model_parallel_size, pp=args.pipeline_model_parallel_size,
            ep=args.expert_model_parallel_size, cp=args.context_parallel_size,
            layers=layers, width=args.hidden_size, seed=args.seed, optimizer=args.optimizer,
            log_interval=args.log_interval, recompute=args.recompute_granularity,
        )
        self.step = 0
        self.skips = 0

    def record(self, step, skipped, samples):
        self.skips += int(skipped)
        if step != self.step + 1 or samples != step * self.batch:
            raise RuntimeError("Non-contiguous benchmark steps or unexpected batch size")
        self.step = step
        if step not in (20, 45, 70, 95, 120):
            return
        torch.cuda.synchronize()
        if step > 20:
            elapsed = time.perf_counter() - self.start
            metrics = torch.tensor(
                [elapsed, torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(),
                 self.skips], dtype=torch.float64, device="cuda"
            )
            dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
            seconds, allocated, reserved, skips = metrics.tolist()
            if skips:
                raise RuntimeError("Skipped optimizer update in benchmark")
            if dist.get_rank() == 0:
                row = dict(self.meta, step=step, seconds=seconds, allocated=allocated,
                           reserved=reserved)
                print("NOR_BENCH " + json.dumps(row), flush=True)
        if step < 120:
            torch.cuda.reset_peak_memory_stats()
            dist.barrier()
            torch.cuda.synchronize()
            self.start = time.perf_counter()
