"""Prepare a complete GSM8K calculator review packet with blind step IDs."""

import argparse
import json
from pathlib import Path

from curation_lab.trajectory_blind_review import export_blind_step_review


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--source-dataset", required=True, type=Path)
    parser.add_argument("--source-rollouts", required=True, type=Path)
    parser.add_argument("--rubric", required=True, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            export_blind_step_review(
                args.release,
                args.packet,
                baseline_sha256=args.baseline,
                dataset=args.source_dataset,
                rollouts=args.source_rollouts,
                rubric=args.rubric.read_bytes(),
            ),
            indent=2,
        )
    )
