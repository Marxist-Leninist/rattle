"""Verify matched training receipts and compute one combined throughput index."""
import json
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
ARMS = ("numpy", "rattle", "c")


def check(records, expected):
    if set(expected) != {"15321", "15322", "15323"}:
        raise ValueError("expected three fixed seeds")
    timings = {seed: {} for seed in expected}
    for row in records:
        seed, arm = str(row["seed"]), row["arm"]
        if seed not in expected or arm not in ARMS or arm in timings[seed]:
            raise ValueError("unexpected or repeated run")
        if row["steps"] != 768 or any(row[k] != expected[seed][k] for k in ("state_sha", "loss")):
            raise ValueError(f"state, loss or step mismatch for {seed} {arm}")
        total = row["seconds"]
        if not (math.isfinite(total) and total > 0
                and 0 < row["scatter_seconds"] < total and 0 < row["optimizer_seconds"] < total):
            raise ValueError("invalid timing")
        timings[seed][arm] = total
    if any(len(arms) != len(ARMS) for arms in timings.values()):
        raise ValueError("incomplete comparison")
    medians = {arm: statistics.median(t["numpy"] / t[arm] for t in timings.values())
               for arm in ARMS}
    return sorted([dict(arm=arm, index=round(100 * medians[arm], 2),
                        seconds=round(sum(t[arm] for t in timings.values()), 4))
                   for arm in ARMS], key=lambda x: -x["index"])


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "training.ndjson"
    print(json.dumps(check(map(json.loads, path.read_text().splitlines()),
                           json.loads((HERE / "expected.json").read_text())), indent=2))
