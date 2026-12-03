"""Run the reviewed STEM trajectory snapshot comparison."""

import argparse
import json
from pathlib import Path

from curation_lab.trajectory_review import replay_trajectory_bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-dataset", type=Path, help="original GSM8K test JSONL")
    parser.add_argument("--source-rollouts", type=Path, help="original STEM rollout JSONL")
    args = parser.parse_args()
    if bool(args.source_dataset) != bool(args.source_rollouts):
        parser.error("--source-dataset and --source-rollouts must be provided together")
    source_files = (args.source_dataset, args.source_rollouts) if args.source_dataset else None
    report = replay_trajectory_bundle(args.bundle, args.output, source_files=source_files)
    print(json.dumps({key: value for key, value in report.items() if key != "changes"}, indent=2))
