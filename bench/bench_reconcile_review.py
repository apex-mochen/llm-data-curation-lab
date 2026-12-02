"""Replay simulated verdicts over the published 319-seat queues from bench_review_delivery."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from curation_lab.release import ReleaseReader
from curation_lab.review import VERDICTS, reconcile_review_decisions


def replay(release, snapshot):
    with ReleaseReader(release, snapshot_sha256=snapshot) as reader:
        assignments = list(reader)
    assert len(assignments) == 319
    expected = {i: VERDICTS[(i // 2) % len(VERDICTS)] for i in range(0, len(assignments), 2)}
    decisions = [
        {
            "snapshot_sha256": snapshot,
            "ordinal": i,
            "assignment_sha256": hashlib.sha256(assignments[i]).hexdigest(),
            "verdict": verdict,
        }
        for i, verdict in expected.items()
    ]
    delivered = list(reversed(decisions)) + decisions[:40]
    start = perf_counter()
    result = reconcile_review_decisions(release, delivered, snapshot_sha256=snapshot)
    wall_ms = (perf_counter() - start) * 1000
    assert [row["ordinal"] for row in result["decisions"]] == list(range(len(assignments)))
    assert [row["verdict"] for row in result["decisions"]] == [expected.get(i) for i in range(len(assignments))]
    assert result["counts"] == dict.fromkeys(VERDICTS, 40) | {"pending": 159}
    rejected = {}
    for name, bad in (
        ("wrong_snapshot", dict(decisions[0], snapshot_sha256="0" * 64)),
        ("wrong_assignment", dict(decisions[0], assignment_sha256=decisions[1]["assignment_sha256"])),
        ("conflict", dict(decisions[0], verdict="different")),
    ):
        try:
            reconcile_review_decisions(release, [*delivered, bad], snapshot_sha256=snapshot)
        except ValueError as exc:
            rejected[name] = str(exc)
        else:
            raise AssertionError(f"accepted {name}")
    return {
        "release": f"{release.parent.name}/{release.name}",
        "snapshot_sha256": snapshot,
        "delivered": len(delivered),
        "counts": result["counts"],
        "reconcile_ms": wall_ms,
        "rejected": rejected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("delivery_root", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    manifests = sorted(args.delivery_root.glob("*/*/manifest.json"))
    if len(manifests) != 6:
        parser.error("expected six deliveries from bench_review_delivery.py")
    report = [replay(path.parent, hashlib.sha256(path.read_bytes()).hexdigest()) for path in manifests]
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
