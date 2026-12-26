"""Read limited lm-eval results and verify matches across interventions."""
import json
import math
import sys
from pathlib import Path

from latent_runs import LADDER


def score(folder):
    found = []
    for file in folder.rglob("*.json"):
        data = json.loads(file.read_text())
        if not isinstance(data, dict):
            continue
        for group in ("groups", "results"):
            values = data.get(group, {})
            matches = [row for name, row in values.items()
                       if name.lower().replace(" ", "_") == "uncheatable_eval"]
            if matches:
                found.append(float(next(v for k, v in matches[0].items()
                                        if k.split(",")[0] == "bits_per_byte")))
                break
    if len(found) != 1 or not math.isfinite(found[0]):
        raise ValueError(f"Expected one completed BPB result in {folder}, found {found}")
    return found[0]


def report(root):
    dirs = sorted(p for p in (root / "audit").glob("*") if p.is_dir())
    if not dirs:
        raise ValueError("No intervention audit directories")
    print("model              condition     BPB       delta BPB    ||delta||/||write||")
    results = {}
    references = {}
    for folder in dirs:
        size = folder.name.split("-")[0]
        step, _, width = LADDER[size]
        measures = {}
        for mode in ("clean", "next", "random", "null", "far"):
            rows = [json.loads((folder / f"{mode}-{r}.json").read_text()) for r in range(4)]
            key = [(r["digest"], r["tokens"], r["calls"], r["layer"], r["fraction"], r["seed"],
                    r.get("subspace_rank", 64), r.get("width", 1024))
                   for r in rows]
            if (references.setdefault(size, key) != key or any(row[-1] != width for row in key)
                    or any(r["calls"] <= 0 or r["mode"] != mode for r in rows)):
                raise ValueError(f"Unmatched inputs or settings for {folder.name} {mode}")
            ratio = math.sqrt(sum(r["delta_sq"] for r in rows)/sum(r["write_sq"] for r in rows))
            if not math.isfinite(ratio) or (ratio == 0) != (mode == "clean"):
                raise ValueError(f"Invalid perturbation for {folder.name} {mode}")
            if (root.parent / "grouped.json").is_file():
                label = (folder / f"{mode}.run").read_text().strip()
                result = root.parent / "eval" / folder.name / f"step_{step}" / label
            else:
                result = root / "eval" / folder.name / f"step_{step}" / mode
            bpb = score(result)
            measures[mode] = (bpb, ratio)
        ratios = [v for k, (_, v) in measures.items() if k != "clean"]
        if max(ratios) > 1.02*min(ratios):
            raise ValueError(f"Achieved perturbation norms differ by over 2% for {folder.name}")
        results[folder.name] = {k: v - measures["clean"][0] for k, (v, _) in measures.items()}
        for mode, (value, ratio) in measures.items():
            print(f"{folder.name:18} {mode:10} {value:.6f}  {value-measures['clean'][0]:+.6f}   {ratio:.3%}")


    return results


def summarize_gqa(root, settings):
    from submit_latent_capture import DEPTHS
    from statistics import mean

    rows = {}
    for size in settings["sizes"]:
        models = ["lb-gqa-824"] if settings["lb_gqa"] == "824" else ["lb-gqa"]
        if settings["lb_gqa"] == "all" and size == "3b":
            models.append("lb-gqa-824")
        k = LADDER[size][2] // 16
        ranks = {"64": [64], "normalized": [k], "both": sorted({64, k})}[settings["rank"]]
        for rank in ranks:
            for layer in DEPTHS[size]:
                folder = root / f"{size}-k{rank}-layer-{layer}"
                print(f"===== {folder.name} =====")
                data = report(folder)
                for model in models:
                    name = f"{size}-{model}"
                    rows.setdefault(name, []).append(data[name])
    print("Mean delta BPB x 1000    Next   Random    Null   Final   Next-Random   Wins")
    for name, samples in rows.items():
        gaps = [s["next"] - s["random"] for s in samples]
        values = [mean(s[k] for s in samples) for k in ("next", "random", "null", "far")]
        print(f"{name:21}", *(f"{1000*v:7.3f}" for v in values + [mean(gaps)]),
              f"       {sum(g > 0 for g in gaps)}/{len(samples)}")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    sweep = sorted(root.glob("*-k*-layer-*"))
    manifest = root / "grouped.json"
    settings = json.loads(manifest.read_text()) if manifest.exists() else {}
    if settings.get("lb_gqa"):
        summarize_gqa(root, settings)
    elif sweep:
        for folder in sweep:
            print(f"===== {folder.name} =====")
            report(folder)
    else:
        report(root)
