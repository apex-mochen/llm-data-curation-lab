"""Run the reviewed STEM trajectory snapshot comparison."""

import argparse
import json
from pathlib import Path

from curation_lab.trajectory_review import replay_trajectory_bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = replay_trajectory_bundle(args.bundle, args.output)
    print(json.dumps({key: value for key, value in report.items() if key != "changes"}, indent=2))
