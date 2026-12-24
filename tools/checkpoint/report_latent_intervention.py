"""Read limited lm-eval results and verify matches across interventions."""
import json
import math
import sys
from pathlib import Path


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
    dirs = sorted((root / "audit").glob("3b-*"))
    if not dirs:
        raise ValueError("No intervention audit directories")
    print("model              condition     BPB       delta BPB    ||delta||/||write||")
    reference = None
    for folder in dirs:
        measures = {}
        for mode in ("clean", "next", "random", "null", "far"):
            rows = [json.loads((folder / f"{mode}-{r}.json").read_text()) for r in range(4)]
            key = [(r["digest"], r["tokens"], r["calls"], r["layer"], r["fraction"], r["seed"])
                   for r in rows]
            if reference is None:
                reference = key
            if reference != key or any(r["calls"] <= 0 or r["mode"] != mode for r in rows):
                raise ValueError(f"Unmatched inputs or settings for {folder.name} {mode}")
            ratio = math.sqrt(sum(r["delta_sq"] for r in rows)/sum(r["write_sq"] for r in rows))
            if not math.isfinite(ratio) or (ratio == 0) != (mode == "clean"):
                raise ValueError(f"Invalid perturbation for {folder.name} {mode}")
            bpb = score(root / "eval" / folder.name / "step_17345" / mode)
            measures[mode] = (bpb, ratio)
        ratios = [v for k, (_, v) in measures.items() if k != "clean"]
        if max(ratios) > 1.02*min(ratios):
            raise ValueError(f"Achieved perturbation norms differ by over 2% for {folder.name}")
        for mode, (value, ratio) in measures.items():
            print(f"{folder.name:18} {mode:10} {value:.6f}  {value-measures['clean'][0]:+.6f}   {ratio:.3%}")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
