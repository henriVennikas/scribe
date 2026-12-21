"""Recompute archived geometry fingerprints without writing scenes or images."""

import argparse
import csv
import hashlib
import json

from .__main__ import ROOT, rows
from .geometry import make, reference


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that geometric checks are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=range(1, 11))
    args = parser.parse_args()
    with (ROOT / "tests/geometry_sha256.csv").open() as f:
        hashes = dict(csv.reader(f))
    plans = ROOT / "plans"
    selected = (
        [plans / f"plan_{args.batch:02}.csv"]
        if args.batch
        else sorted(plans.glob("plan_??.csv"))
    )
    seeds = set()
    for path in selected:
        group = list(rows([path]))
        if len(group) != 1000:
            raise ValueError(f"Incomplete plan {path.name}")
        for row in group:
            seed = row["seed"]
            g = make(row)
            result = reference(g)
            payload = json.dumps(g, separators=(",", ":"), allow_nan=False).encode()
            if result["reference_mm"] != int(row["mean_um"]) / 1000:
                raise ValueError(f"Reference differs for seed {seed}")
            if seed in seeds or hashlib.sha256(payload).hexdigest() != hashes[seed]:
                raise ValueError(f"Duplicate or changed geometry for seed {seed}")
            seeds.add(seed)
        print(f"{path.name} passed ({len(group)} specimens)", flush=True)
    if not args.batch and seeds != set(hashes):
        raise ValueError("Incomplete seed set")


if __name__ == "__main__":
    main()
