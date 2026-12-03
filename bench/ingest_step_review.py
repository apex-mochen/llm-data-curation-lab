"""Bind a review-ID label file to a pinned STEM step assignment."""

import argparse
import json
from pathlib import Path

from curation_lab.trajectory_review import ingest_step_labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--assignments", required=True, help="pinned review queue digest")
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--rubric", required=True, type=Path)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--kind", choices=("human", "ai"), required=True)
    parser.add_argument("--heuristic-visible", action="store_true")
    args = parser.parse_args()
    result = ingest_step_labels(
        args.release,
        json.loads(args.labels.read_text(encoding="utf8")),
        assignment_sha256=args.assignments,
        reviewer={"name": args.reviewer, "kind": args.kind, "heuristic_visible": args.heuristic_visible},
        rubric=args.rubric.read_bytes(),
    )
    print(json.dumps(result, indent=2))
