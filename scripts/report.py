"""Episode CSVs (from eval_sim.py, or real-robot runs in the same schema) -> markdown table of
k/n with a Wilson 95% interval and where episodes stopped, per run/policy/ckpt/condition.

  python scripts/report.py outputs/eval/*.csv
"""

import csv
import sys
from collections import Counter, defaultdict
from math import sqrt

STAGES = ("none", "grasp_1", "stack_1", "grasp_2", "success")


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


groups = defaultdict(list)
for path in sys.argv[1:]:
    with open(path) as f:
        for row in csv.DictReader(f):
            groups[(row["run"], row["policy"], row["ckpt"], row["condition"])].append(row)

print("| run | policy | ckpt | condition | success | 95% CI | " + " | ".join(STAGES[:-1]) + " |")
print("|---" * (6 + len(STAGES) - 1) + "|")
for (run, policy, ckpt, condition), rows in sorted(groups.items()):
    n, k = len(rows), sum(int(r["success"]) for r in rows)
    lo, hi = wilson(k, n)
    stages = Counter(r["stage"] for r in rows)
    print(
        f"| {run} | {policy} | {ckpt} | {condition} | {k}/{n} ({100 * k / n:.1f}%) | {100 * lo:.1f}–{100 * hi:.1f} | "
        + " | ".join(str(stages[s]) for s in STAGES[:-1])
        + " |"
    )
