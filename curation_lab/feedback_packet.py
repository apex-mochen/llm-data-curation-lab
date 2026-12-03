"""Export a blind calculator-feedback packet and apply returned verdicts."""

import argparse
import json
from pathlib import Path

from .feedback_review import EVIDENCE_FORMAT, RUBRIC
from .release import ReleaseReader
from .review import restore_review_order
from .trajectory_review import LABELS, PURPOSE, _sha, apply_trajectory_reviews

PACKET_FORMAT = "calculator-feedback-review-packet-v1"
REVIEW_FIELDS = ("question", "previous_actions", "action", "result")


def export_packet(release, *, snapshot_sha256):
    """Prepare a portable review packet from one immutable feedback queue."""
    with ReleaseReader(release, snapshot_sha256=snapshot_sha256) as reader:
        provenance = reader.provenance
        if provenance.get("format") != EVIDENCE_FORMAT or provenance.get("rubric_notes_sha256") != _sha(
            RUBRIC.encode()
        ):
            raise ValueError("expected a calculator-feedback queue with the current rubric")
        assignments = restore_review_order(release, reader, snapshot_sha256=snapshot_sha256, purpose=PURPOSE)
    items = []
    for line in assignments:
        item = json.loads(line)
        items.append(
            {
                "ordinal": item["ordinal"],
                "review_id": item["review_id"],
                "assignment_sha256": _sha(line),
                **{key: item["record"][key] for key in REVIEW_FIELDS},
                "verdict": None,
            }
        )
    return {
        "format": PACKET_FORMAT,
        "snapshot_sha256": snapshot_sha256,
        "reviewer": provenance["reviewer"],
        "rubric": RUBRIC,
        "allowed_verdicts": list(LABELS),
        "items": items,
    }


def _packet_verdicts(packet, *, snapshot_sha256, metadata, expected_items):
    if not isinstance(packet, dict) or {key: val for key, val in packet.items() if key != "items"} != metadata:
        raise ValueError("packet metadata differs from the pinned assignment")
    items = packet.get("items")
    if not isinstance(items, list) or len(items) != len(expected_items):
        raise ValueError("packet must retain every assignment")
    decisions = []
    for item, original in zip(items, expected_items, strict=True):
        ordinal = original["ordinal"]
        if (
            not isinstance(item, dict)
            or "verdict" not in item
            or type(item.get("ordinal")) is not int
            or {key: val for key, val in item.items() if key != "verdict"}
            != {key: val for key, val in original.items() if key != "verdict"}
        ):
            raise ValueError(f"review material changed at assignment {ordinal}")
        verdict = item["verdict"]
        if verdict is None:
            continue
        if verdict not in LABELS:
            raise ValueError(f"invalid verdict at assignment {ordinal}")
        decisions.append(
            {
                "snapshot_sha256": snapshot_sha256,
                "ordinal": ordinal,
                "assignment_sha256": original["assignment_sha256"],
                "verdict": verdict,
            }
        )
    return decisions


def apply_packet(output, packet, *additional_packets, snapshot_sha256, extends_sha256=None):
    """Publish one repair from validated responses to the same assignment."""
    output = Path(output)
    release = output / "review"
    metadata = export_packet(release, snapshot_sha256=snapshot_sha256)
    expected_items = metadata.pop("items")
    decisions = []
    for response in (packet, *additional_packets):
        decisions.extend(
            _packet_verdicts(
                response,
                snapshot_sha256=snapshot_sha256,
                metadata=metadata,
                expected_items=expected_items,
            )
        )
    if not decisions:
        raise ValueError("packet contains no completed verdicts")
    with ReleaseReader(release, snapshot_sha256=snapshot_sha256) as reader:
        baseline = reader.provenance["baseline_sha256"]
    after, counts = apply_trajectory_reviews(
        output / "scores", decisions, queue=release, queue_sha256=snapshot_sha256,
        baseline_sha256=baseline, extends_sha256=extends_sha256,
    )
    return {
        "baseline_sha256": baseline,
        "queue_sha256": snapshot_sha256,
        "repaired_sha256": after,
        "review_counts": counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_root", type=Path, help="directory produced by feedback_review")
    parser.add_argument("--snapshot", required=True, help="review queue manifest SHA-256")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="save an unfilled blind review packet")
    export.add_argument("packet", type=Path)
    apply = commands.add_parser("apply", help="publish one score version from returned verdicts")
    apply.add_argument("packets", nargs="+", type=Path, metavar="packet")
    apply.add_argument("--extend", metavar="SCORE_SHA256", help="merge into this current score release")
    args = parser.parse_args()
    if args.command == "export":
        packet = export_packet(args.release_root / "review", snapshot_sha256=args.snapshot)
        with args.packet.open("x", encoding="utf8", newline="\n") as handle:
            handle.write(json.dumps(packet, ensure_ascii=False, indent=2) + "\n")
    else:
        packets = [json.loads(path.read_bytes()) for path in args.packets]
        report = apply_packet(args.release_root, *packets, snapshot_sha256=args.snapshot, extends_sha256=args.extend)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
