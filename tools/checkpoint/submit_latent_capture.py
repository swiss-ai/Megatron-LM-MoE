"""Run inside Spellbook via uv run python /absolute/path/to/submit_latent_capture.py."""
import argparse
import os
import sys
from pathlib import Path

from latent_runs import LADDER, ROOT, runs

DEPTHS = {"0.6b": (2, 3, 4, 5), "3b": (3, 5, 7, 9), "8.7b": (4, 7, 10, 13)}

WIDTHS = {
    "0.6b": "0 1088 1088 1088 1088 1088 1088",
    "3b": "0 2032 2032 2016 2032 2032 2016 2032 2032 2016 2032 2032",
    "double-lb": "0 2336 2352 2320 2352 2336 2336 2336 2352 2320 2352 2336",
    "8.7b": "0 2960 2976 2960 2960 2976 2960 2976 2960 2960 2976 2960 2960 2976 2960 2976 2960",
}


def flags(size, model):
    extra = "--no-rope-fusion"
    if model != "gqa-lmoe":
        extra += " --rope-type rope"
    if model in ("lb", "double-lb"):
        widths = WIDTHS["double-lb" if model == "double-lb" else size]
        extra += (" --shared-latent-block --shared-latent-block-norm-position latent"
                  " --shared-latent-block-subtract-input none"
                  f" --shared-latent-block-shared-expert-widths {widths}")
        if model == "double-lb":
            extra += " --shared-latent-block-pair-layers"
    return extra


def main():
    sys.path.insert(0, str(Path.cwd()))
    from evals.megatron_eval import LMEvalRunConfig, MegatronEvalConfig, submit, _render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", choices=LADDER, default=["3b"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-paired", action="store_true")
    parser.add_argument("--intervene", action="store_true", help="Matched perturbation suite")
    parser.add_argument("--models", nargs="+", choices=["lb", "double-lb", "mla-lmoe", "gqa-lmoe"])
    depth = parser.add_mutually_exclusive_group()
    depth.add_argument("--layer", type=int)
    depth.add_argument("--sweep", action="store_true", help="Four depths per selected scale")
    parser.add_argument("--rank", choices=["64", "normalized"], default="64",
                        help="64 or one eighth of latent width")
    parser.add_argument("--max-active", type=int, default=3, help="Concurrent sweep allocations")
    parser.add_argument("--fraction", type=float, default=.10)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--limit", type=int, default=32, help="Intervention documents per task")
    parser.add_argument("--submit", action="store_true", help="Otherwise render scripts only")
    args = parser.parse_args()
    if args.sweep and not args.intervene:
        parser.error("--sweep requires --intervene")
    if not 0 < args.fraction <= 1 or args.limit < 1 or args.max_active < 1:
        parser.error("Invalid fraction, document limit or concurrency")
    base = args.out.resolve()
    base.mkdir(exist_ok=True, parents=True)
    repo = Path(__file__).resolve().parents[2]
    root = ROOT / "_research/results/ckpts/scaling-ladder-v3"
    jobs = []
    plan = [(size, layer) for size in dict.fromkeys(args.sizes)
            for layer in (DEPTHS[size] if args.sweep else
                          [args.layer if args.layer is not None else DEPTHS[size][2]])]
    for size, layer in plan:
        if args.intervene and layer not in DEPTHS[size]:
            parser.error(f"Choose one of {DEPTHS[size]} for {size}")
        k = 64 if args.rank == "64" else LADDER[size][2] // 16
        out = base / f"{size}-k{k}-layer-{layer}" if args.sweep else base
        out.mkdir(exist_ok=True, parents=True)
        step = LADDER[size][0]
        for model, path in runs(root, size, not args.no_paired).items():
            if args.models and model not in args.models:
                continue
            name = f"{size}-{model}"
            target = out / f"{name}.pt"
            if not args.intervene and target.exists():
                print("Already captured", target)
                continue
            cfg = MegatronEvalConfig(
                model_name=name, checkpoint_dir=str(root), model_args_extra={"load": str(path)},
                tokenizer_model=str(ROOT / "_research/data/apertus-mul-200k-tokenizer"),
                megatron_path=str(repo), container_mounts=f"{repo}:{repo},{ROOT}:{ROOT}",
                eval_runs=[LMEvalRunConfig(name="capture", tasks=["uncheatable_eval"],
                                           lm_eval_args={"limit": 32})],
                extra_args=flags(size, model), output_dir=str(out / "eval"),
                log_dir=str(out / "logs"), hf_home=str(ROOT / "_research/cache/hf-uncheatable"),
                env_vars={"LB_CAPTURE_FILE": str(target),
                          "LB_CAPTURE_CHECKPOINT": str(path / f"iter_{step:07d}")},
                account="infra01", partition="highprio", qos="highprio", nodes=1,
                devices=4, gpus_per_node=4, tp=1, ep=1, batch_size=1, seq_length=8192,
                container_edf=os.getenv("CONTAINER", str(Path.home() / ".edf/apertus-2-cuda-alps7-dev3.toml")),
                srun_extra_args="--network=disable_rdzv_get",
                install_commands="""HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 python - <<'PREFETCH'
from lm_eval.tasks import TaskManager
TaskManager().load(["uncheatable_eval"])
PREFETCH
""",
                lm_eval_install="git+https://github.com/swiss-ai/lm-evaluation-harness.git"
                                "@bb7af1e722fc63a45d442444e44561ec977a1e33",
            )
            if args.intervene:
                audit = out / "audit" / name
                if audit.exists() or (out / "eval" / name).exists():
                    raise SystemExit(f"Use a fresh output directory for {name}")
                cfg.env_vars = {"LB_WRITE_LAYER": str(layer), "LB_SUBSPACE_RANK": str(k),
                                "LB_DIRECTION_SEED": str(args.seed),
                                "LB_FRACTION": str(args.fraction), "LB_AUDIT_DIR": str(audit)}
                cfg.eval_runs = [
                    LMEvalRunConfig(name=mode, tasks=["uncheatable_eval"],
                                    lm_eval_args={"limit": args.limit},
                                    env_vars={"LB_INTERVENTION": mode})
                    for mode in ("clean", "next", "random", "null", "far")
                ]
            script = _render(cfg, step, False)
            (out / f"{name}.sh").write_text(script)
            jobs.append((cfg, step))
    if not jobs:
        print("No new jobs selected")
        return
    print(len(jobs), "jobs rendered in", base, flush=True)
    if args.submit:
        ids = []
        for cfg, step in jobs:
            if args.intervene:
                Path(cfg.env_vars["LB_AUDIT_DIR"]).mkdir(parents=True)
            env = os.environ.copy()
            try:
                if args.sweep and len(ids) >= args.max_active:
                    dep = "afterany:" + ids[-args.max_active]
                    if env.get("SBATCH_DEPENDENCY"):
                        dep = env["SBATCH_DEPENDENCY"] + "," + dep
                    os.environ["SBATCH_DEPENDENCY"] = dep
                job = submit(cfg, ckpt_step=step)
            finally:
                if "SBATCH_DEPENDENCY" in env:
                    os.environ["SBATCH_DEPENDENCY"] = env["SBATCH_DEPENDENCY"]
                else:
                    os.environ.pop("SBATCH_DEPENDENCY", None)
            ids.append(str(job))
            if args.sweep:
                with (base / "jobs.tsv").open("a") as f:
                    print(job, cfg.model_name, cfg.env_vars["LB_WRITE_LAYER"],
                          cfg.env_vars["LB_SUBSPACE_RANK"], sep="\t", file=f)


if __name__ == "__main__":
    main()
