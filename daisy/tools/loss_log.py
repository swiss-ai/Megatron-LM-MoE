"""Per-iteration lm loss / grad norm / throughput from Megatron stdout logs (rank-prefixed or not).

    python daisy/tools/loss_log.py LOG [LOG2]     # prints the table; with two logs, the per-iteration difference
"""

import re
import sys

PAT = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?lm loss: ([0-9.E+-]+)")
GN = re.compile(r"grad norm: ([0-9.E+-]+)")
TP = re.compile(r"throughput per GPU \(TFLOP/s/GPU\): ([0-9.]+)")
EL = re.compile(r"elapsed time per iteration \(ms\): ([0-9.]+)")


def parse(path):
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            m = PAT.search(line)
            if not m:
                continue
            it = int(m.group(1))
            rec = {"loss": float(m.group(2))}
            for k, p in (("gn", GN), ("tflops", TP), ("ms", EL)):
                mm = p.search(line)
                if mm:
                    rec[k] = float(mm.group(1))
            out[it] = rec
    return out


if __name__ == "__main__":
    a = parse(sys.argv[1])
    b = parse(sys.argv[2]) if len(sys.argv) > 2 else None
    for it in sorted(a):
        r = a[it]
        s = f"{it:7d} loss {r['loss']:.5f} gn {r.get('gn', float('nan')):.3f} ms {r.get('ms', float('nan')):.0f} " \
            f"tflops {r.get('tflops', float('nan')):.0f}"
        if b is not None and it in b:
            s += f" | other {b[it]['loss']:.5f} diff {r['loss'] - b[it]['loss']:+.2e}"
        print(s)
