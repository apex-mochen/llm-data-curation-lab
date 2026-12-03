"""Export a blind calculator review bound to an immutable score baseline."""

import json
import os
import tempfile
from pathlib import Path

from .release import ReleaseReader, _publication_lock
from .trajectory_review import BLIND_ASSIGNMENT, PURPOSE, _publish, _sha, check_original_step_labels
from .trajectory_sources import verify_gsm8k_trajectory_sources


def export_blind_step_review(release, output, *, baseline_sha256, dataset, rollouts, rubric):
    """Pin every calculator step and export its question and prefix without labels."""
    rubric = rubric.replace(b"\r\n", b"\n")
    if not baseline_sha256 or not rubric.strip():
        raise ValueError("an exact baseline digest and a non-empty rubric are required")
    release, output = Path(release), Path(output)
    with ReleaseReader(release / "scores", snapshot_sha256=baseline_sha256) as reader:
        if reader.provenance.get("purpose") != "evaluation-only" or "queue_sha256" in reader.provenance:
            raise ValueError("expected an evaluation-only baseline score snapshot")
        rows = [json.loads(line) for line in reader]
    check_original_step_labels(rows)
    source = verify_gsm8k_trajectory_sources(rows, dataset, rollouts)
    trace = Path(rollouts).read_bytes().replace(b"\r\n", b"\n")
    if _sha(trace) != source["rollouts_sha256"]:
        raise ValueError("rollouts changed while preparing review")
    cases = [json.loads(line) for line in trace.splitlines()]

    items, assignments = {}, []
    for ordinal, row in enumerate(rows):
        step_id = row["id"]
        review_id = "B-" + _sha(f"{baseline_sha256}/{step_id}".encode())[:16]
        if review_id in items:
            raise ValueError("duplicate blinded review ID")
        previous = [
            {"action": step["argument"], "result": step.get("observed")}
            for step in cases[row["source"]["rollout_row"]]["steps"]
            if step.get("action") == "CALC" and step["turn"] < row["turn"]
        ]
        items[review_id] = {
            "id": review_id,
            "question": row["question"],
            "previous_actions": previous,
            "action": row["action"],
            "result": row["observation"],
        }
        assignments.append({"ordinal": ordinal, "review_id": review_id, "record": row})
    packet = (json.dumps([items[key] for key in sorted(items)], indent=2, ensure_ascii=False) + "\n").encode()
    provenance = {
        "purpose": PURPOSE,
        "assignment_format": BLIND_ASSIGNMENT,
        "baseline_sha256": baseline_sha256,
        "packet_sha256": _sha(packet),
        "rubric_notes_sha256": _sha(rubric),
    }
    digest = _publish(release / "review", assignments, provenance, activate=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with _publication_lock(output.parent):
        if output.exists() or output.is_symlink():
            if output.is_symlink() or output.read_bytes() != packet:
                raise FileExistsError(output)
        else:
            with tempfile.TemporaryDirectory(dir=output.parent, prefix=".blind-review-") as scratch:
                pending = Path(scratch) / "packet.json"
                pending.write_bytes(packet)
                os.replace(pending, output)
    return {**provenance, "assignment_sha256": digest, "assigned_steps": len(items), "source_verification": source}
