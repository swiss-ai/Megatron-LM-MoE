"""Run inside Spellbook via uv run python /absolute/path/to/submit_latent_capture.py."""
import argparse
import json
import os
import sys
from pathlib import Path

from latent_runs import LADDER, ROOT, runs

DEPTHS = {"0.6b": (2, 3, 4, 5), "3b": (3, 5, 7, 9), "8.7b": (4, 7, 10, 13)}

WIDTHS = {
    "lb-576": "0" + " 576" * 11,
    "0.6b": "0 1088 1088 1088 1088 1088 1088",
    "3b": "0 2032 2032 2016 2032 2032 2016 2032 2032 2016 2032 2032",
    "double-lb": "0 2336 2352 2320 2352 2336 2336 2336 2352 2320 2352 2336",
    "8.7b": "0 2960 2976 2960 2960 2976 2960 2976 2960 2960 2976 2960 2960 2976 2960 2976 2960",
}


def gqa_widths(size, model):
    if model == "lb-gqa-824":
        return "0" + " 824" * 11
    # Saved K/V projections fund one additional shared unit per latent channel.
    return "0 " + " ".join(str(int(w) + LADDER[size][2] // 2)
                           for w in WIDTHS[size].split()[1:])


def gqa_path(root, size, model):
    suffix = "-same-shared-dim" if model == "lb-gqa-824" else ""
    pattern = f"{size}-shared-latent-gqa{suffix}-muonmd-*-megachonk"
    matches = [d for d in root.glob(pattern) if d.is_dir()]
    final = LADDER[size][0]
    if len(matches) != 1 or not (matches[0] / f"iter_{final:07d}" / ".metadata").is_file():
        raise ValueError(f"Expected one {root}/{pattern} with final step {final}, found {matches}")
    return {model: matches[0]}


def flags(size, model):
    extra = "--no-rope-fusion"
    if model != "gqa-lmoe":
        extra += " --rope-type rope"
    if model.startswith("lb-gqa"):
        return (extra + " --shared-latent-block --shared-latent-block-norm-position latent"
                " --shared-latent-block-subtract-input none"
                f" --shared-latent-block-num-query-groups {LADDER[size][2] // 512}"
                f" --shared-latent-block-shared-expert-widths {gqa_widths(size, model)}")
    if model in ("lb", "double-lb", "lb-576", "lb-outer"):
        widths = WIDTHS.get(model, WIDTHS[size])
        position = "sandwich" if model == "lb-outer" else "latent"
        extra += (f" --shared-latent-block --shared-latent-block-norm-position {position}"
                  " --shared-latent-block-subtract-input none"
                  f" --shared-latent-block-shared-expert-widths {widths}")
        if model == "double-lb":
            extra += " --shared-latent-block-pair-layers"
    return extra


def ablation_paths(root, mode, outer):
    variants = {"lb-576": "shared-latent-same-shared-dim", "double-lb": "shared-latent-paired"}
    if mode == "norms":
        variants = {"lb": "shared-latent", "lb-outer": None}
    paths = {}
    for model, name in variants.items():
        if name:
            matches = list(root.glob(f"3b-{name}-muonmd-*-megachonk"))
        elif outer:
            matches = [outer.resolve()]
        else:
            matches = [p for p in root.glob("3b-shared-latent-*")
                       if any(s in p.name.lower() for s in ("outer", "sandwich", "model-width"))]
        if len(matches) != 1 or not (matches[0] / "iter_0017345/.metadata").is_file():
            raise ValueError(f"{model}: need one run at step 17345, found {matches}. "
                             "For lb-outer pass --outer-run /path/to/run (W&B 4hcdtt23).")
        paths[model] = matches[0].resolve()
        print(model, paths[model], flush=True)
    if len(set(paths.values())) != len(paths):
        raise ValueError("Expected distinct checkpoints")
    return paths


def main():
    sys.path.insert(0, str(Path.cwd()))
    from evals.megatron_eval import LMEvalRunConfig, MegatronEvalConfig, submit, _render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", choices=LADDER, default=["3b"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lb-gqa", choices=["matched", "824", "all"],
                        help="LB-GQA full UE or grouped intervention sweep (all includes 3B width 824)")
    parser.add_argument("--no-paired", action="store_true")
    parser.add_argument("--ablations", choices=["experts", "norms"],
                        help="Full 3B UE with write captures for width/double or boundary norms")
    parser.add_argument("--outer-run", type=Path, help="Model-width boundary norm run directory")
    parser.add_argument("--intervene", action="store_true", help="Matched perturbation suite")
    parser.add_argument("--bootstrap", action="store_true",
                        help="Full clean Uncheatable Eval with per-document logs for paired BPB")
    parser.add_argument("--models", nargs="+", choices=["lb", "double-lb", "mla-lmoe", "gqa-lmoe"])
    depth = parser.add_mutually_exclusive_group()
    depth.add_argument("--layer", type=int)
    depth.add_argument("--sweep", action="store_true", help="Four depths per selected scale")
    parser.add_argument("--rank", choices=["64", "normalized", "both"], default="64",
                        help="64 or one eighth of latent width")
    parser.add_argument("--max-active", type=int, default=3, help="Concurrent sweep allocations")
    parser.add_argument("--resume", action="store_true", help="Skip completed grouped evaluations")
    parser.add_argument("--fraction", type=float, default=.10)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--limit", type=int, default=32, help="Intervention documents per task")
    parser.add_argument("--submit", action="store_true", help="Otherwise render scripts only")
    args = parser.parse_args()
    if args.lb_gqa:
        if args.ablations or args.models or (args.lb_gqa == "824" and args.sizes != ["3b"]):
            parser.error("Use --lb-gqa alone. The 824 control requires --sizes 3b.")
        if args.intervene:
            if not args.sweep:
                parser.error("LB-GQA interventions require --sweep")
        else:
            if args.lb_gqa == "all":
                parser.error("Use all with --intervene --sweep")
            args.bootstrap = True
    if args.ablations:
        if args.sizes != ["3b"] or args.models or args.bootstrap or args.no_paired:
            parser.error("--ablations selects its own 3B model pair")
        args.bootstrap = True
    if args.outer_run and args.ablations != "norms":
        parser.error("--outer-run requires --ablations norms")
    if args.bootstrap:
        if args.intervene or args.layer is not None or args.sweep or "double-lb" in (args.models or []):
            parser.error("--bootstrap evaluates clean primary checkpoints only")
        args.no_paired = True
    if args.sweep and not args.intervene:
        parser.error("--sweep requires --intervene")
    if (args.resume or args.rank == "both") and not args.sweep:
        parser.error("--resume and --rank both require --sweep")
    if not 0 < args.fraction <= 1 or args.limit < 1 or args.max_active < 1:
        parser.error("Invalid fraction, document limit or concurrency")
    base = args.out.resolve()
    base.mkdir(exist_ok=True, parents=True)
    repo = Path(__file__).resolve().parents[2]
    root = ROOT / "_research/results/ckpts/scaling-ladder-v3"
    jobs = []
    grouped = {}
    if args.sweep:
        settings = dict(sizes=args.sizes, models=args.models, paired=not args.no_paired,
                        rank=args.rank, fraction=args.fraction, seed=args.seed, limit=args.limit)
        if args.lb_gqa:
            settings["lb_gqa"] = args.lb_gqa
        manifest = base / "grouped.json"
        if args.resume:
            if not manifest.is_file() or json.loads(manifest.read_text()) != settings:
                parser.error("Resume requires a grouped sweep with the same settings")
        elif manifest.exists() or any(base.glob("*-k*-layer-*")):
            parser.error("Use a fresh directory or --resume after jobs stop")
    plan = [(size, layer) for size in dict.fromkeys(args.sizes)
            for layer in (DEPTHS[size] if args.sweep else
                          [args.layer if args.layer is not None else DEPTHS[size][2]])]
    for size, layer in plan:
        if args.intervene and layer not in DEPTHS[size]:
            parser.error(f"Choose one of {DEPTHS[size]} for {size}")
        normalized = LADDER[size][2] // 16
        k = 64 if args.rank == "64" else normalized
        out = base
        step = LADDER[size][0]
        paths = (gqa_path(root, size, "lb-gqa" if args.lb_gqa != "824" else "lb-gqa-824")
                 if args.lb_gqa else ablation_paths(root, args.ablations, args.outer_run) if args.ablations
                 else runs(root, size, not args.no_paired))
        if args.lb_gqa == "all" and size == "3b":
            paths.update(gqa_path(root, size, "lb-gqa-824"))
        for model, path in paths.items():
            if args.models and model not in args.models:
                continue
            name = f"{size}-{model}"
            target = out / f"{name}.pt"
            if not args.bootstrap and not args.intervene and target.exists():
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
            if args.bootstrap:
                if (out / "eval" / name).exists():
                    raise SystemExit(f"Use a fresh output directory for {name}")
                if not args.ablations and not args.lb_gqa:
                    cfg.env_vars = {}
                elif target.exists():
                    raise SystemExit(f"Use a fresh directory for {target}")
                else:
                    cfg.env_vars["LB_BOUNDARY_PROBE"] = "sandwich" if model == "lb-outer" else "latent"
                    widths = gqa_widths(size, model) if args.lb_gqa else WIDTHS.get(model, WIDTHS[size])
                    cfg.env_vars["LB_VERIFY_WIDTHS"] = widths.replace(" ", ",")
                cfg.eval_runs = [LMEvalRunConfig(name="full", tasks=["uncheatable_eval"])]
                cfg.log_samples = True
                cfg.run_time = "04:00:00"
            if args.sweep:
                if name not in grouped:
                    cfg.eval_runs = []
                    cfg.env_vars = {}
                    cfg.run_time = "24:00:00" if args.rank == "both" and normalized != 64 else "12:00:00"
                    grouped[name] = (cfg, step)
                cfg = grouped[name][0]
                ranks = sorted({64, normalized}) if args.rank == "both" else [k]
                for rank in ranks:
                    tag = f"{size}-k{rank}-layer-{layer}"
                    audit = base / tag / "audit" / name
                    for mode in ("clean", "next", "random", "null", "far"):
                        label = f"{tag}-{mode}"
                        result_root = base / "eval" / name / f"step_{step}"
                        pointer = audit / f"{mode}.run"
                        if args.resume and pointer.is_file():
                            label = pointer.read_text().strip()
                        scores = result_root / label
                        capture = (args.lb_gqa and layer == DEPTHS[size][0]
                                   and rank == ranks[0] and mode == "clean" and not target.exists())
                        if args.resume and not capture and all((audit / f"{mode}-{i}.json").is_file() for i in range(4)):
                            from report_latent_intervention import score
                            try:
                                score(scores)
                            except ValueError:
                                pass
                            else:
                                continue
                        if args.resume and scores.exists():
                            attempt = 2
                            while (result_root / f"{tag}-{mode}-try{attempt}").exists():
                                attempt += 1
                            label = f"{tag}-{mode}-try{attempt}"
                        cfg.eval_runs.append(LMEvalRunConfig(
                            name=label, tasks=["uncheatable_eval"], lm_eval_args={"limit": args.limit},
                            env_vars={"LB_WRITE_LAYER": str(layer), "LB_SUBSPACE_RANK": str(rank),
                                      "LB_DIRECTION_SEED": str(args.seed), "LB_INTERVENTION": mode,
                                      "LB_FRACTION": str(args.fraction), "LB_AUDIT_DIR": str(audit)}))
                        if capture:
                            cfg.eval_runs[-1].env_vars.update(
                                LB_CAPTURE_FILE=str(target),
                                LB_CAPTURE_CHECKPOINT=str(path / f"iter_{step:07d}"),
                                LB_BOUNDARY_PROBE="latent",
                                LB_VERIFY_WIDTHS=gqa_widths(size, model).replace(" ", ","),
                            )
                continue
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
    for cfg, step in grouped.values():
        if cfg.eval_runs:
            script = _render(cfg, step, False)
            (base / f"{cfg.model_name}.sh").write_text(script)
            jobs.append((cfg, step))
    if not jobs:
        print("No new jobs selected")
        return
    print(len(jobs), "jobs rendered in", base, flush=True)
    if args.submit:
        if args.sweep and not args.resume:
            with manifest.open("x") as f:
                json.dump(settings, f)
        ids = []
        for cfg, step in jobs:
            if args.sweep:
                for run in cfg.eval_runs:
                    audit = Path(run.env_vars["LB_AUDIT_DIR"])
                    audit.mkdir(parents=True, exist_ok=True)
                    (audit / (run.env_vars["LB_INTERVENTION"] + ".run")).write_text(run.name)
            elif args.intervene:
                Path(cfg.env_vars["LB_AUDIT_DIR"]).mkdir(parents=True)
            env = os.environ.copy()
            try:
                if (args.sweep or args.bootstrap) and len(ids) >= args.max_active:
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
            if args.bootstrap:
                print(cfg.model_name, job, flush=True)
            if args.sweep:
                with (base / "jobs.tsv").open("a") as f:
                    print(job, cfg.model_name, len(cfg.eval_runs), sep="\t", file=f)


if __name__ == "__main__":
    main()
