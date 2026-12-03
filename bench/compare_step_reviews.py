"""Compare two verified step review snapshots on their shared decisions."""

import argparse
import json
from pathlib import Path

from curation_lab.trajectory_review import compare_step_reviews


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--left", required=True, help="first repaired manifest digest")
    parser.add_argument("--right", required=True, help="second repaired manifest digest")
    parser.add_argument("--by-step", action="store_true", help="compare different assignments on one baseline")
    args = parser.parse_args()
    print(json.dumps(compare_step_reviews(args.release, args.left, args.right, by_step=args.by_step), indent=2))
