"""Export a portable evaluation repair by manifest digest."""

import argparse
import json
from pathlib import Path

from curation_lab.trajectory_export import export_trajectory_repair


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--repaired", required=True)
    args = parser.parse_args()
    print(json.dumps(export_trajectory_repair(args.source, args.destination, repaired_sha256=args.repaired), indent=2))
