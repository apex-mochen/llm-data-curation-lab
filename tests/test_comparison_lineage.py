import hashlib
import json
from copy import deepcopy

import pytest

from curation_lab.comparison_lineage import FORMAT, _publish, stage_comparison, trace_comparison
from curation_lab.comparison_feedback import apply_packets, export_packet, trace_feedback
from curation_lab.release import ReleaseReader, ReleaseWriter
from curation_lab.training_repair import stage_repair, trace_repair, trace_repairs, verify_repair


def example():
    def row(sample_id, text, position):
        return {"id": sample_id, "position": position, "training_example": text, "source": {"split": "train"}}

    return {
        "format": FORMAT,
        "training_packs": {
            "first": {
                "rows": [row("a", "old", 0), row("b", "shared", 1)],
                "runs": {"13": {"evaluation_sha256": "eval-first"}},
                "provenance": {},
            },
            "second": {
                "rows": [row("b", "shared", 0), row("c", "new", 1)],
                "runs": {"13": {"evaluation_sha256": "eval-second"}},
                "provenance": {},
            },
        },
        "pairs": [
            {
                "review_id": "pair",
                "seed": 13,
                "source": {"split": "test", "row": 6},
                "question": "What is 1+1?",
                "reference_answer": "2",
                "arms": {"A": "second", "B": "first"},
                "responses": {
                    "A": {"text": "2", "finished": True, "arm": "must not be exported"},
                    "B": {"text": "3", "finished": True},
                },
                "predictions": {"first": {"input_sha256": "eval-first"}, "second": {"input_sha256": "eval-second"}},
            }
        ],
    }


def write_bundle(path, bundle):
    data = json.dumps(bundle, sort_keys=True).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_stage_teacher_notes_in_the_original_training_order(tmp_path):
    root, teacher = tmp_path / "comparison", tmp_path / "teacher"
    bundle = example()
    first_row = bundle["training_packs"]["first"]["rows"][0]
    first_row["source"].update(row=9, split_sha256="official-train", rollout_sha256="model-rollouts")
    first_row["training_example"] = {
        "conversations": [{"from": "user", "value": "Calculate 2*3+1."}, {"from": "assistant", "value": "#### 9"}]
    }
    path = tmp_path / "bundle.json"
    staged = stage_comparison(path, root, bundle_sha256=write_bundle(path, bundle))
    origin = {"comparison_sha256": staged["comparison_sha256"], "reviewer": "test", "source": "simulation"}
    packet = export_packet(root, **origin)
    packet["items"][0]["verdicts"] = {"A": "correct", "B": "wrong_final"}
    receipt = apply_packets(root, [packet], **origin)
    source = {
        "purpose": "teacher-reference-repair",
        "source_rollouts_sha256": "model-rollouts",
        "train_sha256": "official-train",
    }
    repair = {
        "id": "a",
        "source": {"row": 9, "split": "train", "sha256": "official-train"},
        "question": "Calculate 2*3+1.",
        "previous_final": "9",
        "final": "7",
        "steps": [
            {"action": "CALC", "argument": "2*3", "observed": "6"},
            {"action": "CALC", "argument": "6+1", "observed": "7"},
        ],
    }

    def publish(record):
        with ReleaseWriter(teacher, 1, source, activate=False) as writer:
            writer.write(json.dumps(record) + "\n")
        return writer.manifest_sha256

    kwargs = dict(
        case_id="pair", feedback={**origin, "receipt_sha256": receipt["receipt_sha256"]}, arm="first", sample_ids=["a"]
    )
    snapshot = publish(repair)
    result = stage_repair(root, teacher, teacher_sha256=snapshot, **kwargs)
    assert stage_repair(root, teacher, teacher_sha256=snapshot, **kwargs) == result
    traced = trace_repair(root, teacher, candidate_sha256=result["candidate_sha256"], sample_id="a")
    [change] = traced["training"]["changes"]
    assert not change["moved"] and change["status"] == "modified"
    before = change["before"]["record"]["training_example"]["conversations"]
    after = change["after"]["record"]["training_example"]["conversations"]
    assert before[1]["value"] == "#### 9" and after[1]["value"] == "#### 7"
    assert after[0]["value"].endswith("Calculator result: 6.")
    assert result["corrected_target_ids"] == ["a"]
    assert traced["teacher_evidence"] == repair
    assert traced["review_context"]["feedback"]["source"] == "simulation"
    assert not (root / "training" / "manifest.json").exists()

    training = root / "training"
    with ReleaseReader(training, snapshot_sha256=result["candidate_sha256"]) as reader:
        rows = [json.loads(line) for line in reader]
        provenance = reader.provenance
    unchanged = trace_repair(root, teacher, candidate_sha256=result["candidate_sha256"], sample_id="b")
    assert unchanged["teacher_evidence"] is None
    assert trace_repairs(
        root, teacher, candidate_sha256=result["candidate_sha256"], sample_ids=["b", "a"]
    ) == [unchanged, traced]
    with pytest.raises(ValueError, match="sample IDs must be unique"):
        trace_repairs(root, teacher, candidate_sha256=result["candidate_sha256"], sample_ids=["a", "a"])
    with pytest.raises(ValueError, match="expected a sample"):
        trace_repairs(root, teacher, candidate_sha256=result["candidate_sha256"], sample_ids=["a", "missing"])
    assert verify_repair(root, teacher, candidate_sha256=result["candidate_sha256"]) == {
        "candidate_sha256": result["candidate_sha256"],
        "parent_sha256": result["parent_sha256"],
        "teacher_sha256": snapshot,
        "rows": 2,
        "unchanged_rows": 1,
        "repaired_ids": ["a"],
        "corrected_target_ids": ["a"],
    }

    verified = verify_repair(root, teacher, candidate_sha256=result["candidate_sha256"], stage_receipt=result)
    assert len(verified["stage_receipt_sha256"]) == 64
    mismatches = {
        "repaired_ids": ["a", "b"],
        "corrected_target_ids": [],
        "parent_sha256": "different",
        "teacher_sha256": "different",
        "rows": True,
    }
    for field, value in mismatches.items():
        with pytest.raises(ValueError, match=field):
            verify_repair(root, teacher, candidate_sha256=result["candidate_sha256"],
                          stage_receipt={**result, field: value})
    with pytest.raises(ValueError, match="different repair candidate"):
        verify_repair(root, teacher, candidate_sha256=result["candidate_sha256"],
                      stage_receipt={**result, "candidate_sha256": "different"})

    wrong_source = deepcopy(rows)
    wrong_source[0]["source"]["row"] += 1
    wrong_digest = deepcopy(rows)
    wrong_digest[0]["training_record_sha256"] = "0" * 64
    damaged = _publish(training, wrong_digest, provenance=provenance)
    with pytest.raises(ValueError, match="disagrees with its reference"):
        trace_repairs(root, teacher, candidate_sha256=damaged, sample_ids=["b", "a"])
    inserted = [*rows, {**rows[1], "id": "new"}]
    partial_origin = {**origin, "reviewer": "partial"}
    packet = export_packet(root, **partial_origin)
    packet["items"][0]["verdicts"]["A"] = "correct"
    partial = apply_packets(root, [packet], **partial_origin)
    partial_context = {**partial_origin, "id": "pair", "receipt_sha256": partial["receipt_sha256"]}
    cases = [
        (rows, {**provenance, "arm": "second"}, "a", "does not match the reviewed training arm"),
        (list(reversed(rows)), provenance, "a", "does not preserve the original training position"),
        (inserted, provenance, "new", "does not preserve the original training position"),
        (wrong_source, provenance, "a", "disagrees with its reference"),
        (wrong_digest, provenance, "a", "disagrees with its reference"),
        (rows, {**provenance, "review_context": partial_context}, "a", "requires a completed paired review"),
    ]
    for records, lineage, sample_id, error in cases:
        candidate = _publish(training, records, provenance=lineage)
        with pytest.raises(ValueError, match=error):
            trace_repair(root, teacher, candidate_sha256=candidate, sample_id=sample_id)

    # Both candidates still return a legitimate trace for "b". Whole-pack
    # validation finds the inconsistent row outside the trace request.
    invalid = _publish(training, wrong_source, provenance=provenance)
    assert trace_repair(root, teacher, candidate_sha256=invalid, sample_id="b")["teacher_evidence"] is None
    with pytest.raises(ValueError, match="disagrees with its reference a"):
        verify_repair(root, teacher, candidate_sha256=invalid)
    invalid = _publish(training, inserted, provenance=provenance)
    assert trace_repair(root, teacher, candidate_sha256=invalid, sample_id="b")["teacher_evidence"] is None
    with pytest.raises(ValueError, match="row count"):
        verify_repair(root, teacher, candidate_sha256=invalid)
    invalid = _publish(training, list(reversed(rows)), provenance=provenance)
    with pytest.raises(ValueError, match="training position"):
        verify_repair(root, teacher, candidate_sha256=invalid)

    previous = sorted((root / "training" / "snapshots").iterdir())
    wrong_target = {**repair, "previous_final": "8"}
    with pytest.raises(ValueError, match="disagrees with the previous target"):
        stage_repair(root, teacher, teacher_sha256=publish(wrong_target), **kwargs)
    repair["steps"][0]["observed"] = "7"
    with pytest.raises(ValueError, match="unverifiable observation"):
        stage_repair(root, teacher, teacher_sha256=publish(repair), **kwargs)
    assert sorted((root / "training" / "snapshots").iterdir()) == previous


def test_staged_comparison_keeps_blind_context_and_retained_training_versions(tmp_path):
    path, root = tmp_path / "bundle.json", tmp_path / "releases"
    bundle = example()
    first = stage_comparison(path, root, bundle_sha256=write_bundle(path, bundle))
    repeat = stage_comparison(path, root, bundle_sha256=write_bundle(path, bundle))
    assert repeat == first
    bundle["training_packs"]["second"]["rows"][0]["training_example"] = "repaired"
    second = stage_comparison(path, root, bundle_sha256=write_bundle(path, bundle))
    older = trace_comparison(root, "pair", snapshot_sha256=first["comparison_sha256"], training_ids=["b", "c"])
    newer = trace_comparison(root, "pair", snapshot_sha256=second["comparison_sha256"], training_ids=["b"])
    assert set(older["review"]) == {"id", "question", "responses"}
    assert older["review"]["responses"]["A"] == {"text": "2", "finished": True}
    assert older["pack_members"]["second"] == ["b", "c"]
    assert older["exclusive_training_ids"] == {"first": ["a"], "second": ["c"]}
    assert older["changed_shared_training_ids"] == []
    assert newer["changed_shared_training_ids"] == ["b"]
    assert older["training_sources"][0]["history"][1]["match"]["record"]["training_example"] == "shared"
    assert newer["training_sources"][0]["history"][1]["match"]["record"]["training_example"] == "repaired"


def test_staging_rejects_stale_or_mixed_evidence_before_publication(tmp_path):
    path, root = tmp_path / "bundle.json", tmp_path / "releases"
    bundle = example()
    first_digest = write_bundle(path, bundle)
    bundle["pairs"][0]["predictions"]["first"]["input_sha256"] = "another-training-run"
    changed = write_bundle(path, bundle)
    with pytest.raises(ValueError, match="failed SHA-256"):
        stage_comparison(path, root, bundle_sha256=first_digest)
    with pytest.raises(ValueError, match="uses the wrong run"):
        stage_comparison(path, root, bundle_sha256=changed)
    assert not root.exists()


def test_returned_packets_merge_responses_and_preserve_the_prior_receipt(tmp_path):
    path = tmp_path / "bundle.json"
    root = tmp_path / "comparison"
    staged = stage_comparison(path, root, bundle_sha256=write_bundle(path, example()))
    origin = {"comparison_sha256": staged["comparison_sha256"], "reviewer": "unit-test", "source": "simulation"}
    blank = export_packet(root, **origin)
    assert set(blank["items"][0]) == {"id", "assignment_sha256", "question", "responses", "verdicts"}
    part_a, part_b = deepcopy(blank), deepcopy(blank)
    part_a["items"][0]["verdicts"]["A"] = "correct"
    part_b["items"][0]["verdicts"]["B"] = "wrong_final"
    initial = apply_packets(root, [part_a], **origin)
    assert initial["reviewed_pairs"] == 0 and initial["reviewed_responses"] == 1
    after = apply_packets(root, [part_b], **origin, extends_sha256=initial["receipt_sha256"])
    assert after["reviewed_pairs"] == 1 and after["reviewed_responses"] == 2
    assert apply_packets(root, [part_b], **origin, extends_sha256=initial["receipt_sha256"]) == after
    old = trace_feedback(root, "pair", **origin, receipt_sha256=initial["receipt_sha256"])
    current = trace_feedback(root, "pair", **origin, receipt_sha256=after["receipt_sha256"], training_ids=["b"])
    assert old["feedback"]["verdicts"] == {"A": "correct", "B": None}
    assert current["feedback"]["verdicts"] == {"A": "correct", "B": "wrong_final"}
    assert current["evidence"]["arms"] == {"A": "second", "B": "first"}
    assert current["training_sources"][0]["sample_id"] == "b"
    with pytest.raises(FileNotFoundError):
        trace_feedback(root, "pair", **{**origin, "source": "human"}, receipt_sha256=after["receipt_sha256"])
    with pytest.raises(ValueError, match="current release changed"):
        apply_packets(root, [part_a], **origin)


def test_returned_packets_reject_wrong_source_tampering_and_conflicts(tmp_path):
    path = tmp_path / "bundle.json"
    root = tmp_path / "comparison"
    staged = stage_comparison(path, root, bundle_sha256=write_bundle(path, example()))
    origin = {"comparison_sha256": staged["comparison_sha256"], "reviewer": "unit-test", "source": "simulation"}
    blank = export_packet(root, **origin)
    changed = deepcopy(blank)
    changed["items"][0]["responses"]["A"]["text"] = "replaced output"
    changed["items"][0]["verdicts"]["A"] = "correct"
    with pytest.raises(ValueError, match="assignment was changed"):
        apply_packets(root, [changed], **origin)
    with pytest.raises(ValueError, match="packet metadata"):
        apply_packets(root, [changed], **{**origin, "source": "human"})
    part_a, conflict = deepcopy(blank), deepcopy(blank)
    part_a["items"][0]["verdicts"]["A"] = "correct"
    conflict["items"][0]["verdicts"]["A"] = "wrong_final"
    with pytest.raises(ValueError, match="conflicting verdict"):
        apply_packets(root, [part_a, conflict], **origin)
    assert not (root / "returned").exists()
