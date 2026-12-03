"""Verify repaired evaluation labels without writing a new release."""

import argparse
import json
from pathlib import Path

from curation_lab.trajectory_review import verify_trajectory_repair


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="directory produced by the step review replay")
    parser.add_argument("--baseline", required=True, help="baseline manifest digest")
    parser.add_argument("--queue", required=True, help="review queue manifest digest")
    parser.add_argument("--repaired", required=True, help="repaired manifest digest")
    args = parser.parse_args()
    decisions = json.loads((args.release / "bound-decisions.json").read_text(encoding="utf8"))
    result = verify_trajectory_repair(
        args.release / "scores",
        decisions,
        queue=args.release / "review",
        queue_sha256=args.queue,
        baseline_sha256=args.baseline,
        repaired_sha256=args.repaired,
    )
    print(json.dumps(result, indent=2))
