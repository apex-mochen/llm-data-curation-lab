"""Export blind A/B assignments and retain verified returned verdicts by version."""

import argparse
import json
from pathlib import Path

from .comparison_lineage import _comparison_links, _digest, _publish, trace_comparison
from .release import ReleaseReader

PACKET = "curation-paired-review-packet-v1"
LEDGER = "curation-paired-review-verdicts-v1"
SOURCES = ("human", "simulation")
POSITIONS = ("A", "B")
VERDICTS = ("correct", "wrong_final", "missing_final", "unfinished", "uncertain")
RUBRIC = (
    "Solve the question independently. Judge each response and use uncertain if the evidence is insufficient. "
    "Leave an unreviewed response null. Keep the assigned question and responses unchanged."
)


def export_packet(directory, *, comparison_sha256, reviewer, source):
    """Project a portable packet containing only the blind release and empty verdicts."""
    if not isinstance(reviewer, str) or not reviewer.strip() or source not in SOURCES:
        raise ValueError("a reviewer and a review source are required")
    root = Path(directory)
    links = _comparison_links(root, comparison_sha256)
    blind_sha256 = links["blind_sha256"]
    items = []
    with ReleaseReader(root / "blind", snapshot_sha256=blind_sha256) as reader:
        if reader.provenance.get("purpose") != "blind-evaluation-review":
            raise ValueError("comparison must reference a blind evaluation release")
        for line in reader:
            item = json.loads(line)
            items.append(
                {
                    "id": item["id"],
                    "question": item["question"],
                    "responses": item["responses"],
                    "assignment_sha256": _digest(line),
                    "verdicts": {key: None for key in POSITIONS},
                }
            )
    return {
        "format": PACKET,
        "comparison_sha256": comparison_sha256,
        "blind_sha256": blind_sha256,
        "reviewer": reviewer,
        "source": source,
        "rubric": RUBRIC,
        "allowed_verdicts": list(VERDICTS),
        "items": items,
    }


def _receipt_directory(directory, packet):
    reviewer_key = _digest(packet["reviewer"].encode())
    return Path(directory) / "returned" / packet["comparison_sha256"] / packet["source"] / reviewer_key


def _provenance(packet):
    fields = ("comparison_sha256", "blind_sha256", "reviewer", "source")
    return {"format": LEDGER, **{name: packet[name] for name in fields}}


def _merge(existing, row, assignments):
    review_id, side, label = row["id"], row["response"], row["verdict"]
    if (
        review_id not in assignments
        or assignments[review_id] != row.get("assignment_sha256")
        or side not in POSITIONS
        or label not in VERDICTS
    ):
        raise ValueError(f"invalid returned verdict for {review_id}")
    key = (review_id, side)
    if key in existing and existing[key] != row:
        raise ValueError(f"conflicting verdict for {review_id} response {side}")
    existing[key] = row


def _read_receipt(directory, snapshot, packet, assignments):
    rows = {}
    with ReleaseReader(directory, snapshot_sha256=snapshot) as reader:
        if reader.provenance != _provenance(packet):
            raise ValueError("receipt belongs to another comparison or reviewer")
        for line in reader:
            _merge(rows, json.loads(line), assignments)
    return rows


def _returned_rows(packet, expected):
    if not isinstance(packet, dict) or {k: v for k, v in packet.items() if k != "items"} != {
        k: v for k, v in expected.items() if k != "items"
    }:
        raise ValueError("returned packet metadata does not match its frozen assignment")
    items = packet.get("items")
    if not isinstance(items, list) or len(items) != len(expected["items"]):
        raise ValueError("returned packet must contain every original assignment")
    for item, original in zip(items, expected["items"], strict=True):
        if not isinstance(item, dict) or {k: v for k, v in item.items() if k != "verdicts"} != {
            k: v for k, v in original.items() if k != "verdicts"
        }:
            raise ValueError(f"blind assignment was changed for {original['id']}")
        labels = item.get("verdicts")
        if not isinstance(labels, dict) or set(labels) != set(POSITIONS):
            raise ValueError(f"expected A/B verdicts for {item['id']}")
        for response in POSITIONS:
            if labels[response] is not None:
                yield {
                    "id": item["id"],
                    "response": response,
                    "verdict": labels[response],
                    "assignment_sha256": original["assignment_sha256"],
                }


def apply_packets(directory, packets, *, comparison_sha256, reviewer, source, extends_sha256=None):
    """Commit partial returns against the current receipt without changing predictions."""
    expected = export_packet(directory, comparison_sha256=comparison_sha256, reviewer=reviewer, source=source)
    assignments = {item["id"]: item["assignment_sha256"] for item in expected["items"]}
    release = _receipt_directory(directory, expected)
    rows = _read_receipt(release, extends_sha256, expected, assignments) if extends_sha256 else {}
    received = 0
    for packet in packets:
        for row in _returned_rows(packet, expected):
            _merge(rows, row, assignments)
            received += 1
    if not received:
        raise ValueError("returned packets contain no review verdicts")
    verdicts = [rows[key] for key in sorted(rows)]
    provenance = _provenance(expected)
    proposed = _publish(release, verdicts, provenance=provenance)
    snapshot = _publish(
        release, verdicts, provenance=provenance, activate=True, allowed_current_sha256s=(extends_sha256, proposed)
    )
    return {
        **provenance,
        "receipt_sha256": snapshot,
        "reviewed_responses": len(rows),
        "reviewed_pairs": sum((key, "A") in rows and (key, "B") in rows for key in assignments),
    }


def trace_feedback(directory, review_id, *, comparison_sha256, receipt_sha256, reviewer, source, training_ids=()):
    """Read a historical receipt and its immutable prediction and training lineage."""
    packet = export_packet(directory, comparison_sha256=comparison_sha256, reviewer=reviewer, source=source)
    assignments = {item["id"]: item["assignment_sha256"] for item in packet["items"]}
    verdicts = _read_receipt(_receipt_directory(directory, packet), receipt_sha256, packet, assignments)
    result = trace_comparison(directory, review_id, snapshot_sha256=comparison_sha256, training_ids=training_ids)
    result["feedback"] = {
        "reviewer": reviewer,
        "source": source,
        "receipt_sha256": receipt_sha256,
        "verdicts": {side: verdicts.get((review_id, side), {}).get("verdict") for side in POSITIONS},
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--source", choices=SOURCES, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("export").add_argument("packet", type=Path)
    apply = commands.add_parser("apply")
    apply.add_argument("packets", type=Path, nargs="+")
    apply.add_argument("--extend")
    trace = commands.add_parser("trace")
    trace.add_argument("review_id")
    trace.add_argument("--receipt", required=True)
    trace.add_argument("--training-id", action="append", default=[])
    args = parser.parse_args()
    kwargs = {"comparison_sha256": args.comparison, "reviewer": args.reviewer, "source": args.source}
    if args.command == "export":
        with args.packet.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(export_packet(args.directory, **kwargs), stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        return
    if args.command == "apply":
        packets = [json.loads(path.read_bytes()) for path in args.packets]
        result = apply_packets(args.directory, packets, **kwargs, extends_sha256=args.extend)
    else:
        result = trace_feedback(
            args.directory, args.review_id, **kwargs, receipt_sha256=args.receipt, training_ids=args.training_id
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
