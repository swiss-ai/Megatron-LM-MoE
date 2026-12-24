"""Run inside Spellbook via uv run python /absolute/path/to/submit_latent_capture.py."""
import argparse
import os
import sys
from pathlib import Path

from latent_runs import LADDER, ROOT, runs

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
    parser.add_argument("--intervene", action="store_true", help="3B matched perturbation suite")
    parser.add_argument("--models", nargs="+", choices=["lb", "double-lb", "mla-lmoe", "gqa-lmoe"])
    parser.add_argument("--layer", type=int, choices=[3, 5, 7, 9], default=7)
    parser.add_argument("--fraction", type=float, default=.10)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--limit", type=int, default=32, help="Intervention documents per task")
    parser.add_argument("--submit", action="store_true", help="Otherwise render scripts only")
    args = parser.parse_args()
    if args.intervene and (args.sizes != ["3b"] or not 0 < args.fraction <= 1 or args.limit < 1):
        parser.error("Interventions support 3b, fraction in (0,1], positive limit")
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    repo = Path(__file__).resolve().parents[2]
    root = ROOT / "_research/results/ckpts/scaling-ladder-v3"
    jobs = []
    for size in dict.fromkeys(args.sizes):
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
                if args.submit:
                    audit.mkdir(parents=True)
                cfg.env_vars = {"LB_WRITE_LAYER": str(args.layer),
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
    print(len(jobs), "jobs rendered in", out, flush=True)
    if args.submit:
        for cfg, step in jobs:
            submit(cfg, ckpt_step=step)


if __name__ == "__main__":
    main()
