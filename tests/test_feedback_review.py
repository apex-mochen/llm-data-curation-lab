import copy
import hashlib
import json

import pytest

from curation_lab.calculator_feedback import verify_calculator_feedback
from curation_lab.feedback_packet import apply_packet, export_packet
from curation_lab.feedback_review import stage_calculator_feedback
from curation_lab.release import ReleaseReader
from curation_lab.trajectory_review import apply_trajectory_reviews, verify_trajectory_repair


def _trial():
    arms = {}
    for arm, feedback, final in (
        ("exact", "Calculator result: 4. Continue.", "4"),
        ("wrong", "Calculator result: 5. Continue.", "5"),
        ("withheld", "Calculator result withheld. Continue.", "6"),
    ):
        arms[arm] = {
            "source_row": 1,
            "id": "gsm8k-test:1",
            "question": "How many objects are two objects plus two?",
            "target": "4",
            "final": final,
            "correct": final == "4",
            "steps": [
                {
                    "turn": 0,
                    "raw": "CALC 2+2",
                    "finish_reason": "stop",
                    "action": "CALC",
                    "argument": "2+2",
                    "observed": "4",
                    "feedback": feedback,
                }
            ],
        }
    return {
        "source_row": 1,
        "first_tool_turn": 0,
        "first_tool_action": "2+2",
        "computed_value": "4",
        "wrong_value": "5",
        "branches": arms,
    }


def _write_trial(tmp_path, trial):
    data = (json.dumps(trial, ensure_ascii=False) + "\n").encode()
    path = tmp_path / "trials.jsonl"
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


def test_feedback_assignment_is_blind_and_restage_keeps_repaired_snapshot(tmp_path):
    trial, digest = _write_trial(tmp_path, _trial())
    output = tmp_path / "review-flow"
    stage = stage_calculator_feedback(trial, output, trials_sha256=digest, reviewer="fixture-reviewer")
    baseline, queue = stage["baseline_sha256"], stage["queue_sha256"]
    assert stage["pending"] == 1
    with ReleaseReader(output / "review", snapshot_sha256=queue) as reader:
        line = next(iter(reader))
        row = json.loads(line)["record"]
        assert row["source"]["feedback_experiment_sha256"] == digest
        assert row["effective_label"] == "uncertain"
        assert not row.keys() & {"branches", "correct", "final", "target", "wrong_value"}
    receipt = {
        "snapshot_sha256": queue,
        "ordinal": 0,
        "verdict": "helpful",
        "assignment_sha256": hashlib.sha256(line).hexdigest(),
    }
    with pytest.raises(ValueError, match="different assignment"):
        apply_trajectory_reviews(
            output / "scores",
            [{**receipt, "assignment_sha256": "0" * 64}],
            queue=output / "review",
            queue_sha256=queue,
            baseline_sha256=baseline,
        )
    after, _ = apply_trajectory_reviews(
        output / "scores",
        [receipt],
        queue=output / "review",
        queue_sha256=queue,
        baseline_sha256=baseline,
    )
    assert stage_calculator_feedback(trial, output, trials_sha256=digest, reviewer="fixture-reviewer") == stage
    with ReleaseReader(output / "scores") as current:
        assert json.loads(next(iter(current)))["effective_label"] == "helpful"
    audit = verify_trajectory_repair(
        output / "scores",
        queue=output / "review",
        queue_sha256=queue,
        baseline_sha256=baseline,
        repaired_sha256=after,
    )
    assert audit["verified_rows"] == 1
    assert audit["review_counts"]["helpful"] == 1


def test_feedback_stage_rejects_unpinned_inputs_and_changed_prefix(tmp_path):
    trial = _trial()
    src, pin = _write_trial(tmp_path, trial)
    modified = copy.deepcopy(trial)
    modified["branches"]["wrong"]["steps"][0]["raw"] = "CALC 1+3"
    src, altered_pin = _write_trial(tmp_path, modified)
    output = tmp_path / "fresh"
    with pytest.raises(ValueError, match="SHA-256"):
        stage_calculator_feedback(src, output, trials_sha256=pin, reviewer="fixture-reviewer")
    with pytest.raises(ValueError, match="disagree"):
        stage_calculator_feedback(src, output, trials_sha256=altered_pin, reviewer="fixture-reviewer")
    assert not output.exists()


def test_portable_packet_binds_material_and_verdicts_to_frozen_assignment(tmp_path):
    source, digest = _write_trial(tmp_path, _trial())
    output = tmp_path / "portable"
    stage = stage_calculator_feedback(source, output, trials_sha256=digest, reviewer="fixture-reviewer")
    queue = stage["queue_sha256"]
    packet = export_packet(output / "review", snapshot_sha256=queue)
    assert set(packet["items"][0]) == {
        "ordinal",
        "review_id",
        "assignment_sha256",
        "question",
        "previous_actions",
        "action",
        "result",
        "verdict",
    }
    with pytest.raises(ValueError, match="no completed verdicts"):
        apply_packet(output, packet, snapshot_sha256=queue)
    packet["items"][0]["verdict"] = "helpful"
    report = apply_packet(output, packet, snapshot_sha256=queue)
    assert apply_packet(output, packet, snapshot_sha256=queue) == report
    assert report["review_counts"] == {"helpful": 1, "unhelpful": 0, "uncertain": 0, "pending": 0}
    edited_action = copy.deepcopy(packet)
    edited_action["items"][0]["action"] = "1+3"
    with pytest.raises(ValueError, match="review material changed"):
        apply_packet(output, edited_action, snapshot_sha256=queue)
    edited_snapshot = copy.deepcopy(packet)
    edited_snapshot["snapshot_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="packet metadata differs"):
        apply_packet(output, edited_snapshot, snapshot_sha256=queue)
    with ReleaseReader(output / "scores") as current:
        assert current.manifest_sha256 == report["repaired_sha256"]
    assert (
        verify_trajectory_repair(
            output / "scores",
            queue=output / "review",
            queue_sha256=queue,
            baseline_sha256=stage["baseline_sha256"],
            repaired_sha256=report["repaired_sha256"],
        )["verified_rows"]
        == 1
    )


def test_batch_packets_merge_partial_verdicts_and_reject_conflicts_before_publish(tmp_path):
    first, second = _trial(), _trial()
    second["source_row"] = 2
    for branch in second["branches"].values():
        branch["source_row"] = 2
        branch["id"] = "gsm8k-test:2"
    payload = "".join(json.dumps(trial) + "\n" for trial in (first, second)).encode()
    source = tmp_path / "trials.jsonl"
    source.write_bytes(payload)
    output = tmp_path / "batched"
    stage = stage_calculator_feedback(
        source, output, trials_sha256=hashlib.sha256(payload).hexdigest(), reviewer="fixture-reviewer"
    )
    queue = stage["queue_sha256"]
    blank = export_packet(output / "review", snapshot_sha256=queue)
    a, b = copy.deepcopy(blank), copy.deepcopy(blank)
    a["items"][0]["verdict"] = "helpful"
    b["items"][1]["verdict"] = "unhelpful"

    first_release = apply_packet(output, a, snapshot_sha256=queue, extends_sha256=stage["baseline_sha256"])
    assert first_release["review_counts"] == {"helpful": 1, "unhelpful": 0, "uncertain": 0, "pending": 1}
    incremental = apply_packet(output, b, snapshot_sha256=queue, extends_sha256=first_release["repaired_sha256"])
    with pytest.raises(ValueError, match="current release changed"):
        apply_packet(output, b, snapshot_sha256=queue, extends_sha256=first_release["repaired_sha256"])
    with ReleaseReader(output / "scores") as current:
        assert current.manifest_sha256 == incremental["repaired_sha256"]

    report = apply_packet(output, a, b, snapshot_sha256=queue)
    assert report == incremental
    assert report["review_counts"] == {"helpful": 1, "unhelpful": 1, "uncertain": 0, "pending": 0}
    assert apply_packet(output, b, blank, a, b, snapshot_sha256=queue) == report

    ledger_dir = output / "scores" / "decisions"
    ledgers = list(ledger_dir.glob("*.json"))
    assert len(ledgers) == 2
    conflict = copy.deepcopy(a)
    conflict["items"][0]["verdict"] = "unhelpful"
    with pytest.raises(ValueError, match="conflicting verdicts"):
        apply_packet(output, a, b, conflict, snapshot_sha256=queue)
    with pytest.raises(ValueError, match="conflicting verdicts"):
        apply_packet(output, conflict, snapshot_sha256=queue, extends_sha256=report["repaired_sha256"])
    tampered = copy.deepcopy(b)
    tampered["items"][1]["previous_actions"] = ["different material"]
    with pytest.raises(ValueError, match="review material changed"):
        apply_packet(output, a, tampered, snapshot_sha256=queue)

    assert list(ledger_dir.glob("*.json")) == ledgers
    with ReleaseReader(output / "scores") as current:
        assert current.manifest_sha256 == report["repaired_sha256"]
    audit = verify_trajectory_repair(
        output / "scores",
        queue=output / "review",
        queue_sha256=queue,
        baseline_sha256=stage["baseline_sha256"],
        repaired_sha256=report["repaired_sha256"],
    )
    assert audit["verified_rows"] == 2


def test_staged_observation_evidence_reads_visible_feedback_and_keeps_queue_blind(tmp_path):
    path, pin = _write_trial(tmp_path, _trial())
    output = tmp_path / "review"
    receipt = stage_calculator_feedback(path, output, trials_sha256=pin, reviewer="fixture-reviewer")
    with ReleaseReader(output / "observation-evidence", snapshot_sha256=receipt["observation_evidence_sha256"]) as reader:
        rows = list(map(json.loads, reader))
        assert reader.provenance["baseline_sha256"] == receipt["baseline_sha256"]
    assert [(row["arm"], row["status"], row["visible_result"]) for row in rows] == [
        ("exact", "match", "4"), ("wrong", "mismatch", "5"), ("withheld", "withheld", None)
    ]
    packet = export_packet(output / "review", snapshot_sha256=receipt["queue_sha256"])
    assert packet["items"][0]["result"] == "4"
    assert packet["items"][0]["verdict"] is None
    assert not packet["items"][0].keys() & {"arm", "exact_result", "visible_result", "status"}


def test_stage_rejects_internally_consistent_but_wrong_computation(tmp_path):
    trial = _trial()
    trial["computed_value"], trial["wrong_value"] = "5", "6"
    for arm, branch in trial["branches"].items():
        step = branch["steps"][0]
        step["observed"] = "5"
        visible = {"exact": "5", "wrong": "6"}.get(arm)
        if visible:
            step["feedback"] = f"Calculator result: {visible}. Continue."
    path, pin = _write_trial(tmp_path, trial)
    output = tmp_path / "rejected"
    with pytest.raises(ValueError, match="contradicts the recorded computation"):
        stage_calculator_feedback(path, output, trials_sha256=pin, reviewer="fixture-reviewer")
    assert not output.exists()


@pytest.mark.parametrize(("expression", "feedback", "status"), [
    ("1/3", "Calculator result: 1/3. Continue.", "match"),
    ("0.1+0.2", "Calculator result: 0.3001. Continue.", "mismatch"),
    ("2**3", "Calculator result: 8. Continue.", "needs_review"),
    ("1/0", "Calculator result: 0. Continue.", "needs_review"),
    ("2+2", None, "needs_review"),
])
def test_verify_calculator_feedback_handles_exact_mismatch_and_unknown(expression, feedback, status):
    assert verify_calculator_feedback(expression, feedback)["status"] == status
