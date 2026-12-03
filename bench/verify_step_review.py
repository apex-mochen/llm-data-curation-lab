"""Verify repaired evaluation labels without writing a new release."""

import argparse
import json
from pathlib import Path

from curation_lab.release import ReleaseReader
from curation_lab.trajectory_review import verify_trajectory_repair


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="directory produced by the step review replay")
    parser.add_argument("--baseline", required=True, help="baseline manifest digest")
    parser.add_argument("--queue", required=True, help="review queue manifest digest")
    parser.add_argument("--repaired", required=True, help="repaired manifest digest")
    parser.add_argument("--decisions", type=Path, help="external decisions file for a legacy snapshot")
    args = parser.parse_args()
    score_root = args.release / "scores"
    decisions_path = args.decisions
    if decisions_path is None:
        with ReleaseReader(score_root, snapshot_sha256=args.repaired) as reader:
            if "decisions_sha256" not in reader.provenance:
                decisions_path = args.release / "bound-decisions.json"
    decisions = json.loads(decisions_path.read_text(encoding="utf8")) if decisions_path else None
    result = verify_trajectory_repair(
        score_root,
        decisions,
        queue=args.release / "review",
        queue_sha256=args.queue,
        baseline_sha256=args.baseline,
        repaired_sha256=args.repaired,
    )
    print(json.dumps(result, indent=2))
