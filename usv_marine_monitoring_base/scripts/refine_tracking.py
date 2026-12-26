"""Halve integration steps on every flagged case without changing the controller."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.records import atomic_json, file_sha256
from env.scenarios import canonical_bytes
from scripts.check_tracking import NUMERICAL_SCREEN, run, scenes, sensitivity
from scripts.diagnose_thesis import weights

# Additional physical work only for flagged trajectories. Report every level,
# including failures. These are repeated runs of a single development scene.
STEPS = (.0125, .00625, .003125, .0015625, .00078125, .000390625)


def compare(left, right):
    a, x, released = left
    b, y, following = right
    result = sensitivity(a, b, x, y)
    times, positions = [], []
    if {j:r["members"] for j,r in released.items()} != {j:r["members"] for j,r in following.items()}:
        result["differences"].append("released_members")
    for j in released.keys() & following.keys():
        u, v = released[j], following[j]
        if u["members"] == v["members"]:
            times.append(abs(u["time"]-v["time"]))
            delta = np.asarray(u["state"])[:, :2] - v["state"][:, :2]
            positions.extend(np.linalg.norm(delta, axis=1))
    if max(positions, default=0.) > NUMERICAL_SCREEN["max_position_m"]:
        result["differences"].append("release_position")
    result.update(release_max_m=max(positions, default=None), release_max_s=max(times, default=None),
                  review_required=bool(result["differences"]))
    return result


def refine(job):
    scene, prior, options, out = job
    # Reproduce the finer original trace before using it as a reference.
    start = run(scene, .025, out/"reference", **options)
    previous = prior/"raw"/f"{scene['seed']}-25ms.npz"
    with np.load(previous, allow_pickle=False) as stored:
        if (set(start[1]) != set(stored.files) or any(not np.array_equal(v, stored[k], equal_nan=True)
                                                    for k, v in start[1].items())):
            raise ValueError("Original finer trace did not reproduce")
    pairs = []
    for dt in STEPS:
        new = run(scene, dt, out/f"dt-{dt}", **options)
        pairs.append(compare(start, new))
        if not pairs[-1]["review_required"]:
            break
        start = new
    return dict(scene=scene["id"], original_fine_reproduced=True, levels=pairs,
                unresolved=pairs[-1]["review_required"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--actor-assets", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    source = json.loads((args.prior/"summary.json").read_bytes())
    plan = source["plan"]
    if (plan["integrator"] != "midpoint" or plan["scheduler"] != "DispatchBaseline"
            or plan["numerical_screen"] != NUMERICAL_SCREEN or plan["steps"] != [.05, .025]):
        p.error("Require a paired midpoint course run with the same review limits")
    if any(file_sha256(ROOT/f) != digest for f, digest in plan["files"].items()):
        p.error("Compared source code has changed")
    checkpoint = weights(args.actor_assets, 41) if args.actor_assets else None
    if plan["checkpoint_sha256"] != (file_sha256(checkpoint) if checkpoint else None):
        p.error("Use the same checkpoint as the paired run")
    options = dict(course=True, checkpoint=checkpoint, integrator="midpoint", weight=plan["weight"])
    cases = {s["id"]:s for _, s in scenes()}
    flagged = [r["scene"] for r in source["cases"] if r["review_required"]]
    if (sorted(r["scene"] for r in source["cases"]) != sorted(cases)
            or any(sha256(canonical_bytes(s)).hexdigest() != plan["scenes"][name]["sha256"]
                   for name,s in cases.items())):
        p.error("Original source cohort mismatch")
    args.out.mkdir(parents=True, exist_ok=False)
    atomic_json(args.out/"plan.json", dict(steps=STEPS, flagged=flagged, script_sha256=file_sha256(__file__),
                source_sha256=file_sha256(args.prior/"summary.json"), screen=NUMERICAL_SCREEN))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(refine, [(cases[k], args.prior, options, args.out) for k in flagged]))
    atomic_json(args.out/"summary.json", dict(flagged=len(rows), unresolved=sum(r["unresolved"] for r in rows),
                                              cases=rows))
    for row in rows:
        print(row["scene"], [(d["fine"]["dt_s"], d["hull_max_m"], d["differences"]) for d in row["levels"]])


if __name__ == "__main__":
    main()
