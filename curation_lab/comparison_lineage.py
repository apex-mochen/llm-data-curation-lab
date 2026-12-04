"""Publish and trace a blind evaluation comparison and its exact training packs."""

import argparse
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

from .release import ReleaseReader, ReleaseWriter, trace_release_sample, trace_release_samples

FORMAT = "curation-evaluation-comparison-v1"


def _line(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _publish(root, rows, *, provenance, activate=False, allowed_current_sha256s=None):
    with ReleaseWriter(
        root, 16, provenance, activate=activate, allowed_current_sha256s=allowed_current_sha256s
    ) as writer:
        for row in rows:
            writer.write(_line(row))
    return writer.manifest_sha256


def _validate(bundle):
    if not isinstance(bundle, Mapping) or bundle.get("format") != FORMAT:
        raise ValueError("expected a paired evaluation comparison bundle")
    packs = bundle["training_packs"]
    if not isinstance(packs, Mapping) or len(packs) != 2:
        raise ValueError("a comparison requires two training packs")
    for arm, pack in packs.items():
        rows = pack["rows"]
        if not rows or len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"training pack {arm} must have unique stable IDs")
        for position, row in enumerate(rows):
            if row["source"]["split"] != "train" or row["position"] != position:
                raise ValueError(f"training pack {arm} must retain ordered training sources")
    cases = bundle["pairs"]
    if not cases or len({case["review_id"] for case in cases}) != len(cases):
        raise ValueError("expected distinct paired review IDs")
    for case in cases:
        if (
            case["source"]["split"] != "test"
            or set(case["arms"].values()) != set(packs)
            or set(case["arms"]) != {"A", "B"}
        ):
            raise ValueError("each review pair must link one test case and both training arms")
        if set(case["responses"]) != {"A", "B"} or set(case["predictions"]) != set(packs):
            raise ValueError("each review pair requires both responses and prediction records")
        if not isinstance(case["question"], str) or any(
            not isinstance(item.get("text"), str) or type(item.get("finished")) is not bool
            for item in case["responses"].values()
        ):
            raise ValueError("review text and completion flags must be explicit")
        for arm, prediction in case["predictions"].items():
            run = packs[arm]["runs"][str(case["seed"])]
            if prediction["input_sha256"] != run["evaluation_sha256"]:
                raise ValueError(f"prediction uses the wrong run for {case['review_id']}, {arm}")


def stage_comparison(bundle_path, directory, *, bundle_sha256):
    """Publish a queryable comparison from one checksummed bundle of evidence."""
    raw = Path(bundle_path).read_bytes()
    if _digest(raw) != bundle_sha256:
        raise ValueError("comparison bundle failed SHA-256 verification")
    bundle = json.loads(raw)
    _validate(bundle)
    root = Path(directory)
    common = {"format": FORMAT, "bundle_sha256": bundle_sha256}
    packs = {}
    for arm, pack in sorted(bundle["training_packs"].items()):
        provenance = {**pack["provenance"], "purpose": "training-pack", "arm": arm, **common}
        rows = ({**row, "example_sha256": _digest(_line(row["training_example"]).encode())} for row in pack["rows"])
        packs[arm] = _publish(root / "training", rows, provenance=provenance)

    blind, evidence = [], []
    for case in bundle["pairs"]:
        # Explicitly project what the reviewer can see. Pack versions and arm
        # identities live in the distinct evaluation evidence release.
        visible = {"id": case["review_id"], "question": case["question"], "responses": {}}
        for position, response in case["responses"].items():
            visible["responses"][position] = {"text": response["text"], "finished": response["finished"]}
        blind.append(visible)
        links = {
            arm: {
                **prediction,
                **bundle["training_packs"][arm]["runs"][str(case["seed"])],
                "training_snapshot_sha256": packs[arm],
            }
            for arm, prediction in case["predictions"].items()
        }
        evidence.append(
            {
                "id": case["review_id"],
                "source": case["source"],
                "seed": case["seed"],
                "arms": case["arms"],
                "blind_row_sha256": _digest(_line(visible).encode()),
                "reference_answer": case["reference_answer"],
                "links": links,
            }
        )

    blind_sha256 = _publish(root / "blind", blind, provenance={"purpose": "blind-evaluation-review", **common})
    evidence_sha256 = _publish(root / "evidence", evidence, provenance={"purpose": "evaluation-provenance", **common})
    links = {"blind_sha256": blind_sha256, "evidence_sha256": evidence_sha256, "training_packs": packs}
    snapshot = _publish(root / "comparison", [links], provenance=common, activate=True)
    return {"comparison_sha256": snapshot, "pairs": len(blind), **links}


def _comparison_links(root, snapshot_sha256):
    with ReleaseReader(root / "comparison", snapshot_sha256=snapshot_sha256) as reader:
        if reader.provenance.get("format") != FORMAT:
            raise ValueError("expected a paired comparison snapshot")
        [link] = [json.loads(line) for line in reader]
    return link


def trace_comparison(directory, review_id, *, snapshot_sha256, training_ids=()):
    """Resolve the blind pair, private evaluation evidence, and both training packs."""
    root = Path(directory)
    link = _comparison_links(root, snapshot_sha256)
    evidence = trace_release_sample(root / "evidence", review_id, snapshots=[link["evidence_sha256"]])["history"][0][
        "match"
    ]
    blind = trace_release_sample(root / "blind", review_id, snapshots=[link["blind_sha256"]])["history"][0]["match"]
    if not evidence or not blind:
        raise ValueError(f"unknown review ID {review_id}")
    case = evidence["record"]
    if blind["row_sha256"] != case["blind_row_sha256"]:
        raise ValueError(f"review evidence does not match the blind pair {review_id}")
    snapshots = link["training_packs"]
    if {arm: pair["training_snapshot_sha256"] for arm, pair in case["links"].items()} != snapshots:
        raise ValueError("evaluation evidence points to different training packs")
    pack_records = {}
    pack_provenance = {}
    for arm, snapshot in snapshots.items():
        with ReleaseReader(root / "training", snapshot_sha256=snapshot) as reader:
            pack_provenance[arm] = reader.provenance
            rows = map(json.loads, reader)
            pack_records[arm] = {row["id"]: row["example_sha256"] for row in rows}
    members = {arm: list(rows) for arm, rows in pack_records.items()}
    left, right = map(set, members.values())
    left_records, right_records = pack_records.values()
    result = {
        "comparison_sha256": snapshot_sha256,
        "review": blind["record"],
        "evidence": case,
        "pack_members": members,
        "pack_provenance": pack_provenance,
        "shared_training_ids": sorted(left & right),
        "changed_shared_training_ids": sorted(key for key in left & right if left_records[key] != right_records[key]),
        "exclusive_training_ids": {arm: sorted(set(ids) - (left & right)) for arm, ids in members.items()},
    }
    if training_ids:
        result["training_sources"] = trace_release_samples(
            root / "training", training_ids, snapshots=snapshots.values()
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("stage")
    stage.add_argument("bundle", type=Path)
    stage.add_argument("directory", type=Path)
    stage.add_argument("--bundle-sha256", required=True)
    trace = commands.add_parser("trace")
    trace.add_argument("directory", type=Path)
    trace.add_argument("review_id")
    trace.add_argument("--snapshot", required=True)
    trace.add_argument("--training-id", action="append", default=[])
    args = parser.parse_args()
    if args.command == "stage":
        result = stage_comparison(args.bundle, args.directory, bundle_sha256=args.bundle_sha256)
    else:
        result = trace_comparison(
            args.directory, args.review_id, snapshot_sha256=args.snapshot, training_ids=args.training_id
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
