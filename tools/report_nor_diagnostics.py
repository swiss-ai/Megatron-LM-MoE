"""Report paired windows and held-out layer probes using standard Python."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from report_nor_paths import interval


def report(root):
    digest = None
    paths = {}
    for kind in ("gates", "retention", "matched"):
        files = sorted(root.glob("*-" + kind + ".csv"))
        if not files:
            continue
        print("\n" + kind.upper())
        for file in files:
            with file.open() as f:
                rows = list(csv.DictReader(f))
            label = "{} step {}".format(rows[0]["model"], rows[0]["step"])
            print(label)
            if kind == "gates":
                print("route           depth   alpha mean    cumulative RMS")
                for r in rows:
                    print("{:<15} {:>5}   {:10.5f}   {:.6g}".format(
                        r["route"], r["depth"], float(r["alpha_mean"]), float(r["cumulative_rms"])))
                continue
            digest = digest or rows[0]["digest"]
            if any(r["digest"] != digest for r in rows):
                raise ValueError("Mismatched token windows")
            if kind == "retention":
                print("site          input R2  attn1 R2  input CKA  retrieval ({} choices)".format(
                    rows[0]["candidates"]))
                for r in rows:
                    print("{:<12} {:9.4f} {:9.4f} {:10.4f} {:9.2%}".format(
                        r["site"], float(r["input_r2"]), float(r["attention1_r2"]),
                        float(r["input_cka"]), float(r["retrieval"])))
                continue
            groups = defaultdict(lambda: defaultdict(list))
            for r in rows:
                groups[r["fraction"]][int(r["window"])].append(r)
            for fraction, windows in sorted(groups.items()):
                for batch in windows.values():
                    if sorted(int(r["layer"]) for r in batch) != list(range(2, 8)):
                        raise ValueError("Missing or duplicate layer")
                def values(key):
                    return [mean(float(r[key]) for r in windows[i]) for i in sorted(windows)]
                print("  {:.0%}   matched {:+.6f}   random {:+.6f}   excess {}".format(
                    float(fraction), mean(values("matched")), mean(values("random")),
                    interval(values("excess"))))
                print("         expert overlap {:.1%} vs {:.1%}   write cosine {:.3f} vs {:.3f}".format(
                    *[mean(values(k)) for k in ("matched_overlap", "random_overlap",
                                                "matched_write_cos", "random_write_cos")]))
                paths[rows[0]["step"], rows[0]["model"], fraction] = values("excess")
    for (step, mode, fraction), values_by_window in sorted(paths.items()):
        refs = {"lb": ["mla", "gqa"], "lb-gqa": ["gqa"], "gqa": [], "mla": [], "gated": []}
        for ref in refs.get(mode, ["gated"]):
            other = paths.get((step, ref, fraction))
            if other is not None:
                if len(other) != len(values_by_window):
                    raise ValueError("Mismatched window count")
                print("{} {} minus {} at {} excess delta NLL {}".format(
                    step, mode, ref, fraction, interval([x-y for x, y in zip(values_by_window, other)])))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
