"""Recover training windows from the same Slurm runs as the W&B summaries."""
import re
import math
import statistics
import sys
from pathlib import Path

from latent_runs import LADDER, ROOT

JOBS = {"0.6b": 4288749, "3b": 4286142, "8.7b": 4288751, "824": 4298998}


def main():
    logs = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "_research/logs/scaling-ladder-v3"
    for size, job in JOBS.items():
        paths = list(logs.glob(f"*{job}.out"))
        if len(paths) != 1:
            print(job, "Expected one log in", logs, "found", paths)
            continue
        end = LADDER["3b" if size == "824" else size][0]
        steps = {}
        with paths[0].open(errors="replace") as f:
            for line in f:
                if "lm loss:" not in line:
                    continue
                step = re.search(r"iteration\s+(\d+)\s*/\s*(\d+)", line)
                rate = re.search(r"tokens per sec per GPU:\s*([\d.]+)", line)
                loss = re.search(r"lm loss:\s*([\d.Ee+-]+)", line)
                if step and int(step[2]) == end and rate and loss:
                    steps[int(step[1])] = float(loss[1]), float(rate[1])
        if not all(i in steps for i in range(end-499, end+1)):
            print(size, job, "incomplete window, latest", max(steps, default=None))
            continue
        loss, rate = zip(*(steps[i] for i in range(end-499, end+1)))
        mean = statistics.mean(loss[-200:])
        print(size, job, "final loss", loss[-1], "mean200", mean, "PPL", math.exp(mean),
              "median500", statistics.median(rate), "harmonic500", statistics.harmonic_mean(rate))


if __name__ == "__main__":
    main()
