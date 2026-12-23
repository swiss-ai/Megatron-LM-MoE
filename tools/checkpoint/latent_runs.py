"""Shared run selection for the CPU analysis and the Spellbook submitter."""
from pathlib import Path

ROOT = Path("/ritom/scratch/cscs/ahuang/megatron-apertus-moe")
LADDER = {"0.6b": (8717, 7, 512), "3b": (17345, 12, 1024), "8.7b": (28240, 17, 1536)}
VARIANTS = {"gqa": "gqa-lmoe", "mla": "mla-lmoe", "shared-latent": "lb",
            "shared-latent-paired": "double-lb"}


def runs(root, size, paired=True):
    final = LADDER[size][0]
    result = {}
    for variant, model in VARIANTS.items():
        if model == "double-lb" and (size != "3b" or not paired):
            continue
        matches = [p for p in root.glob(f"{size}-{variant}-muonmd-*-megachonk") if p.is_dir()]
        if len(matches) != 1:
            raise ValueError(f"{root}: expected one {size}-{variant} run, found {matches}")
        if not (matches[0] / f"iter_{final:07d}" / ".metadata").is_file():
            raise ValueError(f"{matches[0]} missing final step {final}")
        result[model] = matches[0]
    return result


def checkpoints(paths, final, fractions):
    common = set.intersection(*[
        {int(p.parent.name[5:]) for p in path.glob("iter_*/.metadata")
         if p.parent.name[5:].isdigit() and 0 < int(p.parent.name[5:]) < final}
        for path in paths
    ])
    selected = {final}
    for fraction in fractions:
        if not 0 < fraction < 1:
            raise ValueError("Intermediate fractions must be between zero and one")
        if common:
            selected.add(min(common, key=lambda t: (abs(t - fraction*final), t)))
    if len(selected) < 1 + len(fractions):
        print("Sparse checkpoint coverage. Matched steps:", sorted(selected), flush=True)
    return sorted(selected)
