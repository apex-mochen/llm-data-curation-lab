"""Stage a versioned math training repair from independently checked evidence."""

import argparse
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path

from .calculator_feedback import verify_calculator_feedback
from .comparison_feedback import trace_feedback
from .comparison_lineage import _digest, _line, _publish
from .release import ReleaseReader, trace_release_sample
from .release_diff import compare_release_samples

FORMAT = "curation-training-repair-v1"


def _evidence(directory, snapshot):
    with ReleaseReader(directory, snapshot_sha256=snapshot) as reader:
        if reader.provenance.get("purpose") != "teacher-reference-repair":
            raise ValueError("expected a teacher-reference-repair snapshot")
        records = [json.loads(line) for line in reader]
        by_id = {record["id"]: record for record in records}
        if len(by_id) != len(records):
            raise ValueError("repair evidence contains duplicate training IDs")
        return reader.provenance, by_id


def _example_with_notes(row, repair, provenance):
    source = row["source"]
    reference = repair["source"]
    if (
        source["split"] != "train"
        or reference["split"] != "train"
        or source["row"] != reference["row"]
        or source["split_sha256"] != reference["sha256"]
        or source["split_sha256"] != provenance["train_sha256"]
        or source["rollout_sha256"] != provenance["source_rollouts_sha256"]
    ):
        raise ValueError(f"repair source differs from the bound training sample {row['id']}")
    example = deepcopy(row["training_example"])
    user, assistant = example["conversations"]
    if user["from"] != "user" or user["value"] != repair["question"] or assistant["from"] != "assistant":
        raise ValueError(f"repair prompt differs from the original training example {row['id']}")
    prefix, separator, answer = assistant["value"].rpartition("####")
    final = Fraction(repair["final"])
    if not separator:
        raise ValueError(f"repair requires a numeric final target {row['id']}")
    original_final = Fraction(answer.strip())
    if original_final != final:
        if original_final != Fraction(repair["previous_final"]):
            raise ValueError(f"repair evidence disagrees with the previous target {row['id']}")
        if prefix not in ("", "<think>\n\n</think>\n"):
            raise ValueError(f"cannot change a target with an existing derivation {row['id']}")
        assistant["value"] = f"{prefix}#### {repair['final']}"
    steps = repair["steps"]
    if len(steps) < 2 or Fraction(steps[-1]["observed"]) != final:
        raise ValueError(f"repair needs intermediate evidence and an agreeing final step {row['id']}")
    notes = []
    for step in steps:
        expression, result = step["argument"], step["observed"]
        result_sentence = f"Calculator result: {result}."
        verification = verify_calculator_feedback(expression, f"{result_sentence} Continue.")
        if step["action"] != "CALC" or verification["status"] != "match":
            raise ValueError(f"repair contains an unverifiable observation {row['id']}")
        notes.append((f"CALC {expression}\n{result_sentence}", Fraction(result)))
    if any(value == final for _, value in notes[:-1]):
        raise ValueError(f"intermediate observations expose the final answer {row['id']}")
    user["value"] += "\n\nCalculator notes:\n" + "\n".join(text for text, _ in notes[:-1])
    return example


def _repaired_row(row, repair, provenance):
    example = _example_with_notes(row, repair, provenance)
    return {
        **row,
        "repair_evidence_sha256": _digest(_line(repair).encode()),
        "example_sha256": _digest(_line(example).encode()),
        "training_record_sha256": _digest(
            (json.dumps(example, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
        ),
        "training_example": example,
    }


def _reviewed_pack(root, case_id, feedback, arm):
    review = trace_feedback(root, case_id, **feedback)
    if any(verdict is None for verdict in review["feedback"]["verdicts"].values()):
        raise ValueError("repair context requires a completed paired review")
    arm_link = review["evidence"]["links"].get(arm)
    if arm_link is None:
        raise ValueError(f"unknown training arm {arm}")
    return review, arm_link["training_snapshot_sha256"]


def stage_repair(directory, teacher_directory, *, case_id, feedback, arm, teacher_sha256, sample_ids):
    """Publish teacher-supported edits while retaining the original IDs and order."""
    root = Path(directory)
    _, parent = _reviewed_pack(root, case_id, feedback, arm)
    source_provenance, evidence = _evidence(teacher_directory, teacher_sha256)
    requested_ids = tuple(sample_ids)
    selected = set(requested_ids)
    if not selected or len(selected) != len(requested_ids) or not selected <= evidence.keys():
        raise ValueError("repair IDs must be distinct members of the pinned teacher snapshot")

    with ReleaseReader(root / "training", snapshot_sha256=parent) as reader:
        rows = [json.loads(line) for line in reader]
    if not selected <= {row["id"] for row in rows}:
        raise ValueError("a repair ID is absent from the bound training pack")
    provenance = {
        "format": FORMAT,
        "purpose": "training-repair-candidate",
        "parent_sha256": parent,
        "arm": arm,
        "review_context": {"id": case_id, **feedback},
        "teacher_sha256": teacher_sha256,
    }
    corrected_targets = []
    for index, row in enumerate(rows):
        if row["id"] in selected:
            revised = _repaired_row(row, evidence[row["id"]], source_provenance)
            if revised["training_example"]["conversations"][1] != row["training_example"]["conversations"][1]:
                corrected_targets.append(row["id"])
            rows[index] = revised
    snapshot = _publish(root / "training", rows, provenance=provenance)
    return {
        "candidate_sha256": snapshot,
        "rows": len(rows),
        "repaired_ids": sorted(selected),
        "corrected_target_ids": corrected_targets,
        **provenance,
    }


def trace_repair(directory, teacher_directory, *, candidate_sha256, sample_id):
    """Resolve the before and after rows, their teacher evidence, and the paired review."""
    root = Path(directory)
    source = trace_release_sample(root / "training", sample_id, snapshots=(candidate_sha256,))["history"][0]
    provenance = source["provenance"]
    if provenance.get("format") != FORMAT or source["match"] is None:
        raise ValueError("expected a sample in a staged repair candidate")
    context = dict(provenance["review_context"])
    review_id = context.pop("id")
    review, reviewed_parent = _reviewed_pack(root, review_id, context, provenance["arm"])
    if reviewed_parent != provenance["parent_sha256"]:
        raise ValueError("repair parent does not match the reviewed training arm")
    comparison = compare_release_samples(
        root / "training", [sample_id], before_sha256=provenance["parent_sha256"], after_sha256=candidate_sha256
    )
    [change] = comparison["changes"]
    if change["before"] is None or change["moved"]:
        raise ValueError(f"repair does not preserve the original training position {sample_id}")
    repair = None
    if change["status"] == "modified":
        teacher_provenance, cases = _evidence(teacher_directory, provenance["teacher_sha256"])
        repair = cases.get(sample_id)
        original = change["before"]["record"]
        candidate = change["after"]["record"]
        if repair is None or _line(candidate) != _line(_repaired_row(original, repair, teacher_provenance)):
            raise ValueError(f"the stored repair disagrees with its reference {sample_id}")
    return {
        "training": comparison,
        "teacher_evidence": repair,
        "review_context": review,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    stage = sub.add_parser("stage")
    stage.add_argument("teacher_directory", type=Path)
    for key in ("comparison", "receipt", "reviewer", "source", "review-id", "arm", "teacher-snapshot"):
        stage.add_argument(f"--{key}", required=True)
    stage.add_argument("ids", nargs="+")
    trace = sub.add_parser("trace")
    trace.add_argument("teacher_directory", type=Path)
    trace.add_argument("--candidate", required=True)
    trace.add_argument("sample_id")
    args = parser.parse_args()
    if args.action == "stage":
        feedback = dict(
            comparison_sha256=args.comparison, receipt_sha256=args.receipt, reviewer=args.reviewer, source=args.source
        )
        result = stage_repair(
            args.directory,
            args.teacher_directory,
            case_id=args.review_id,
            feedback=feedback,
            arm=args.arm,
            teacher_sha256=args.teacher_snapshot,
            sample_ids=args.ids,
        )
    else:
        result = trace_repair(
            args.directory, args.teacher_directory, candidate_sha256=args.candidate, sample_id=args.sample_id
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
