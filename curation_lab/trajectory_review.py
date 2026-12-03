"""Replay frozen evaluation step reviews into a new scored snapshot."""

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

from .release import ReleaseReader, ReleaseWriter, _publication_lock
from .release_diff import compare_release_samples
from .review import _line, _reconcile_review_decisions
from .trajectory_sources import verify_gsm8k_trajectory_sources

PURPOSE = "trajectory-evaluation-review-v1"
BLIND_ASSIGNMENT = "blinded-calculator-review-v1"
LABELS = ("helpful", "unhelpful", "uncertain")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _verified_file(bundle, manifest, name):
    raw = (bundle / name).read_bytes()
    if _sha(raw) != manifest["files"][name]:
        raise ValueError(f"trajectory review bundle hash mismatch: {name}")
    return raw


def _publish(directory, rows, provenance, *, activate=True):
    with ReleaseWriter(directory, 8, provenance, activate=activate) as writer:
        for row in rows:
            writer.write(_line(row))
    return writer.manifest_sha256


def _reviewed_rows(scores, decisions, *, queue, queue_sha256, baseline_sha256):
    with ReleaseReader(queue, snapshot_sha256=queue_sha256) as reader:
        provenance = reader.provenance
        assigned_rows = reader.num_rows
        assignment_sha256 = provenance.get("assignment_sha256")
        if assignment_sha256 is not None:
            with ReleaseReader(queue, snapshot_sha256=assignment_sha256) as source:
                if (
                    source.provenance.get("purpose") != PURPOSE
                    or source.provenance.get("baseline_sha256") != baseline_sha256
                    or source.num_rows != assigned_rows
                    or any(a != b for a, b in zip(reader, source, strict=True))
                ):
                    raise ValueError("review queue differs from its frozen assignments")
    if provenance.get("baseline_sha256") != baseline_sha256:
        raise ValueError("review queue was prepared for another scored snapshot")

    with ReleaseReader(scores, snapshot_sha256=baseline_sha256) as reader:
        if reader.provenance.get("purpose") != "evaluation-only" or reader.num_rows != assigned_rows:
            raise ValueError("review counts or purpose differ from the scored snapshot")
        rows = [json.loads(line) for line in reader]
    reconciled = _reconcile_review_decisions(
        queue, decisions, snapshot_sha256=queue_sha256, purpose=PURPOSE, valid_verdicts=LABELS
    )
    with ReleaseReader(queue, snapshot_sha256=queue_sha256) as reader:
        for line, result in zip(reader, reconciled["decisions"], strict=True):
            assignment = json.loads(line)
            row = rows[result["ordinal"]]
            if row != assignment["record"]:
                raise ValueError("assignment differs from its original scored step")
            if result["verdict"] is not None:
                row["effective_label"] = result["verdict"]
                row["review"] = {
                    "review_id": assignment["review_id"],
                    "reviewer": provenance["reviewer"],
                    "queue_sha256": queue_sha256,
                    "assignment_sha256": result["assignment_sha256"],
                    "rubric_notes_sha256": provenance["rubric_notes_sha256"],
                }

    return rows, reconciled


def check_original_step_labels(rows):
    if any(row["effective_label"] != row["baseline_label"] or "review" in row for row in rows):
        raise ValueError("frozen steps must carry their original baseline labels")


def _decision_data(reconciled):
    decisions = [
        {"snapshot_sha256": reconciled["snapshot_sha256"], **decision}
        for decision in reconciled["decisions"]
        if decision["verdict"] is not None
    ]
    return _line(decisions).encode("utf8")


def _store_decision_ledger(scores, data):
    digest = _sha(data)
    directory = Path(scores) / "decisions"
    directory.mkdir(exist_ok=True)
    destination = directory / f"{digest}.json"
    with _publication_lock(directory):
        if destination.exists() and destination.read_bytes() == data:
            return digest
        pending = tempfile.NamedTemporaryFile(dir=directory, prefix=".pending-", delete=False)
        try:
            with pending:
                pending.write(data)
            os.replace(pending.name, destination)
        finally:
            Path(pending.name).unlink(missing_ok=True)
    return digest


def apply_trajectory_reviews(scores, decisions, *, queue, queue_sha256, baseline_sha256, activate=True):
    """Require decisions to cite the exact assignment, then publish repaired scores."""
    rows, reconciled = _reviewed_rows(
        scores, decisions, queue=queue, queue_sha256=queue_sha256, baseline_sha256=baseline_sha256
    )
    decisions_sha256 = _store_decision_ledger(scores, _decision_data(reconciled))
    after = _publish(
        scores,
        rows,
        {
            "purpose": "evaluation-only",
            "baseline_sha256": baseline_sha256,
            "queue_sha256": queue_sha256,
            "decisions_sha256": decisions_sha256,
        },
        activate=activate,
    )
    return after, reconciled["counts"]


def ingest_step_labels(release, labels, *, assignment_sha256, reviewer, rubric):
    """Bind labels keyed by blinded review ID to a separately retained repair."""
    if not assignment_sha256:
        raise ValueError("an exact assignment snapshot is required")
    if not isinstance(labels, dict) or not labels or any(label not in LABELS for label in labels.values()):
        raise ValueError("expected review IDs mapped to helpful, unhelpful or uncertain")
    if reviewer["kind"] not in ("human", "ai") or not reviewer["name"].strip():
        raise ValueError("a named human or AI reviewer is required")
    if type(reviewer["heuristic_visible"]) is not bool or not rubric.strip():
        raise ValueError("the reviewer visibility and rubric are required")

    release = Path(release)
    scores, review = release / "scores", release / "review"
    with ReleaseReader(review, snapshot_sha256=assignment_sha256) as reader:
        source = reader.provenance
        if source.get("purpose") != PURPOSE:
            raise ValueError("expected a trajectory review assignment snapshot")
        if source.get("assignment_format") == BLIND_ASSIGNMENT:
            rubric = rubric.replace(b"\r\n", b"\n")
            if source["rubric_notes_sha256"] != _sha(rubric):
                raise ValueError("rubric differs from the one pinned by the blind assignment")
        assignments = [json.loads(line) for line in reader]
    by_id = {row["review_id"]: row for row in assignments if row["review_id"] is not None}
    assigned_count = sum(row["review_id"] is not None for row in assignments)
    if len(by_id) != assigned_count or labels.keys() - by_id.keys():
        raise ValueError("duplicate assignment IDs or unknown submitted review ID")

    baseline = source["baseline_sha256"]
    assignment_sha256 = source.get("assignment_sha256", assignment_sha256)
    queue = _publish(
        review,
        assignments,
        {
            "purpose": PURPOSE,
            "baseline_sha256": baseline,
            "reviewer": reviewer,
            "rubric_notes_sha256": _sha(rubric),
            "assignment_sha256": assignment_sha256,
        },
        activate=False,
    )
    bound = [
        {
            "snapshot_sha256": queue,
            "ordinal": by_id[review_id]["ordinal"],
            "assignment_sha256": _sha(_line(by_id[review_id]).encode("utf8")),
            "verdict": verdict,
        }
        for review_id, verdict in labels.items()
    ]
    repaired, _ = apply_trajectory_reviews(
        scores,
        bound,
        queue=review,
        queue_sha256=queue,
        baseline_sha256=baseline,
        activate=False,
    )
    result = verify_trajectory_repair(
        scores, queue=review, queue_sha256=queue, baseline_sha256=baseline, repaired_sha256=repaired
    )
    return {**result, "baseline_sha256": baseline, "queue_sha256": queue, "assignment_sha256": assignment_sha256}


def _review_diagnostics(rows, decisions, case_ids):
    requested = set(case_ids)
    by_reason = {}
    cases = {}
    for row, decision in zip(rows, decisions, strict=True):
        reason = row.get("baseline_verdict", "unspecified")
        verdict = decision["verdict"]
        if verdict is None:
            outcome = "pending"
        elif verdict == row["baseline_label"]:
            outcome = "confirmed"
        elif verdict == "uncertain" or row["baseline_label"] == "uncertain":
            outcome = "uncertainty_changed"
        else:
            outcome = "label_corrected"
        by_reason.setdefault(reason, Counter())[outcome] += 1
        case_id = row.get("case_id", row["id"])
        if case_id in requested:
            cases.setdefault(case_id, []).append(
                {
                    "step_id": row["id"],
                    "ordinal": decision["ordinal"],
                    "baseline_verdict": reason,
                    "baseline_label": row["baseline_label"],
                    "effective_label": row["effective_label"],
                    "outcome": outcome,
                    "source": row["source"],
                    "action": row.get("action"),
                    "observation": row.get("observation"),
                    "review": row.get("review"),
                }
            )
    if missing := requested.difference(cases):
        raise ValueError(f"case IDs absent from the repaired snapshot: {', '.join(sorted(missing))}")
    return {"by_baseline_verdict": by_reason, "cases": cases}


def verify_trajectory_repair(
    scores,
    decisions=None,
    *,
    queue,
    queue_sha256,
    baseline_sha256,
    repaired_sha256,
    case_ids=None,
    source_files=None,
):
    """Verify the repaired snapshot with its pinned decisions or a legacy external ledger."""
    if not all((queue_sha256, baseline_sha256, repaired_sha256)):
        raise ValueError("baseline, queue and repaired snapshot digests are required")
    with ReleaseReader(scores, snapshot_sha256=repaired_sha256) as reader:
        expected_provenance = {
            "purpose": "evaluation-only",
            "baseline_sha256": baseline_sha256,
            "queue_sha256": queue_sha256,
        }
        ledger_digest = reader.provenance.get("decisions_sha256")
        if "decisions_sha256" in reader.provenance:
            if not isinstance(ledger_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", ledger_digest):
                raise ValueError("invalid decision ledger digest")
            expected_provenance["decisions_sha256"] = ledger_digest
        if reader.provenance != expected_provenance:
            raise ValueError("repaired snapshot does not match the selected baseline and queue")

        if ledger_digest is not None:
            stored = (Path(scores) / "decisions" / f"{ledger_digest}.json").read_bytes()
            if _sha(stored) != ledger_digest:
                raise ValueError("stored decision ledger failed SHA-256 verification")
            if decisions is None:
                decisions = json.loads(stored)
        elif decisions is None:
            raise ValueError("legacy repairs require an explicit decision ledger")

        rows, reconciled = _reviewed_rows(
            scores, decisions, queue=queue, queue_sha256=queue_sha256, baseline_sha256=baseline_sha256
        )
        if ledger_digest is not None and _sha(_decision_data(reconciled)) != ledger_digest:
            raise ValueError("decisions differ from the ledger pinned by the repaired snapshot")
        if reader.num_rows != len(rows):
            raise ValueError("repaired snapshot does not match the selected baseline and queue")
        for ordinal, (actual, row) in enumerate(zip(reader, rows, strict=True)):
            if actual != _line(row).encode("utf8"):
                raise ValueError(f"repaired row {ordinal} differs from the replayed decision")
    result = {
        "verified_rows": len(rows),
        "snapshot_sha256": repaired_sha256,
        "review_counts": reconciled["counts"],
    }
    if source_files is not None:
        result["source_verification"] = verify_gsm8k_trajectory_sources(rows, *source_files)
    if case_ids is not None:
        result["diagnostics"] = _review_diagnostics(rows, reconciled["decisions"], case_ids)
    return result


def compare_step_reviews(release, left, right, *, by_step=False):
    """Compare verified decisions against the same baseline, excluding pending items from agreement."""
    release = Path(release)
    scores, queue = release / "scores", release / "review"
    sides = []
    for snapshot in (left, right):
        if not snapshot:
            raise ValueError("two pinned repaired snapshots are required")
        with ReleaseReader(scores, snapshot_sha256=snapshot) as reader:
            provenance = reader.provenance
        queue_sha256 = provenance.get("queue_sha256")
        baseline = provenance.get("baseline_sha256")
        verify_trajectory_repair(
            scores, queue=queue, queue_sha256=queue_sha256, baseline_sha256=baseline, repaired_sha256=snapshot
        )
        with ReleaseReader(queue, snapshot_sha256=queue_sha256) as reader:
            reviewer = reader.provenance["reviewer"]
            assignment = reader.provenance.get("assignment_sha256", queue_sha256)
        sides.append(
            {"repaired_sha256": snapshot, "baseline_sha256": baseline, "assignments": assignment, "reviewer": reviewer}
        )

    lhs, rhs = sides
    if lhs["baseline_sha256"] != rhs["baseline_sha256"]:
        raise ValueError("reviews must use the same scored baseline")
    if not by_step and lhs["assignments"] != rhs["assignments"]:
        raise ValueError("reviews must use the same frozen assignment or opt into step comparison")

    counts = dict.fromkeys(("both_reviewed", "left_only", "right_only", "pending_both"), 0)
    matrix = {label: dict.fromkeys(LABELS, 0) for label in LABELS}
    differences = []
    with ReleaseReader(scores, snapshot_sha256=left) as first, ReleaseReader(scores, snapshot_sha256=right) as second:
        for a, b in zip(first, second, strict=True):
            a, b = json.loads(a), json.loads(b)
            if "review" in a and "review" in b:
                counts["both_reviewed"] += 1
                l_label, r_label = a["effective_label"], b["effective_label"]
                matrix[l_label][r_label] += 1
                if l_label != r_label:
                    differences.append(
                        {
                            "step_id": a["id"],
                            "left": l_label,
                            "right": r_label,
                            "source": a["source"],
                            "review_ids": [a["review"]["review_id"], b["review"]["review_id"]],
                        }
                    )
            elif "review" in a:
                counts["left_only"] += 1
            elif "review" in b:
                counts["right_only"] += 1
            else:
                counts["pending_both"] += 1

    agreements = sum(matrix[label][label] for label in LABELS)
    overlap = counts["both_reviewed"]
    return {
        "left": lhs,
        "right": rhs,
        "coverage": counts,
        "matches": agreements,
        "agreement_on_overlap": agreements / overlap if overlap else None,
        "label_matrix": matrix,
        "disagreements": differences,
    }


def replay_trajectory_bundle(bundle, output, *, source_files=None):
    """Check the STEM export and optional original sources before publishing a repair."""
    bundle, output = Path(bundle), Path(output)
    manifest_bytes = (bundle / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("format") != "frozen-trajectory-review-v1" or manifest.get("purpose") != "evaluation-only":
        raise ValueError("expected a frozen evaluation-only trajectory bundle")
    scored = [json.loads(line) for line in _verified_file(bundle, manifest, "steps.jsonl").splitlines()]
    reviews = json.loads(_verified_file(bundle, manifest, "decisions.json"))
    source_sha256 = manifest["inputs"]["rollouts.jsonl"]
    keys = [row["id"] for row in scored]
    if len(set(keys)) != len(keys) or any(
        row["source"]["split"] != "test" or row["source"]["rollouts_sha256"] != source_sha256 for row in scored
    ):
        raise ValueError("invalid evaluation step identity or source snapshot")
    check_original_step_labels(scored)

    review_by_id = {item["id"]: item for item in reviews}
    if (
        len(review_by_id) != len(reviews)
        or len({item["review_id"] for item in reviews}) != len(reviews)
        or review_by_id.keys() - set(keys)
    ):
        raise ValueError("duplicate or unknown step or review ID")
    if any(item["verdict"] not in LABELS for item in reviews):
        raise ValueError("invalid trajectory verdict")

    source_verification = None
    if source_files is not None:
        source_verification = verify_gsm8k_trajectory_sources(scored, *source_files)
        if source_verification["verified_rollouts"] != manifest["rollouts"]:
            raise ValueError("bundle rollout count differs from the original rollout file")

    output.mkdir(parents=True, exist_ok=True)
    with _publication_lock(output):
        return _replay_verified_rows(
            output, manifest, manifest_bytes, scored, keys, review_by_id, source_verification=source_verification
        )


def _replay_verified_rows(output, manifest, manifest_bytes, scored, keys, review_by_id, *, source_verification):
    source_sha256 = manifest["inputs"]["rollouts.jsonl"]
    scores, queue = output / "scores", output / "review"
    baseline = _publish(
        scores,
        scored,
        {"purpose": "evaluation-only", "bundle_sha256": _sha(manifest_bytes), "rollouts_sha256": source_sha256},
        activate=False,
    )
    assignments = [
        {"ordinal": ordinal, "review_id": review_by_id.get(row["id"], {}).get("review_id"), "record": row}
        for ordinal, row in enumerate(scored)
    ]
    queue_sha256 = _publish(
        queue,
        assignments,
        {
            "purpose": PURPOSE,
            "baseline_sha256": baseline,
            "reviewer": manifest["reviewer"],
            "rubric_notes_sha256": manifest["inputs"]["codex-review.md"],
        },
    )
    decisions = [
        {
            "snapshot_sha256": queue_sha256,
            "ordinal": row["ordinal"],
            "assignment_sha256": _sha(_line(row).encode()),
            "verdict": review_by_id[row["record"]["id"]]["verdict"],
        }
        for row in assignments
        if row["review_id"] is not None
    ]
    after, counts = apply_trajectory_reviews(
        scores, decisions, queue=queue, queue_sha256=queue_sha256, baseline_sha256=baseline
    )
    report = compare_release_samples(scores, keys, before_sha256=baseline, after_sha256=after)
    report["rollouts"] = manifest["rollouts"]
    if source_verification is not None:
        report["source_verification"] = source_verification
    report["review_counts"] = counts
    report["baseline_agreement"] = report["repaired_agreement"] = 0
    report["label_changes"] = []
    for change in report["changes"]:
        old = change["before"]["record"]
        new = change["after"]["record"]
        if "review" not in new:
            continue
        label = review_by_id[change["id"]]["verdict"]
        report["baseline_agreement"] += old["effective_label"] == label
        report["repaired_agreement"] += new["effective_label"] == label
        if old["effective_label"] != new["effective_label"]:
            report["label_changes"].append(change["id"])

    (output / "bound-decisions.json").write_text(_line(decisions), encoding="utf8", newline="\n")
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    return report
