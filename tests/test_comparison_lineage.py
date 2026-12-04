import hashlib
import json
from copy import deepcopy

import pytest

from curation_lab.comparison_lineage import FORMAT, stage_comparison, trace_comparison
from curation_lab.comparison_feedback import apply_packets, export_packet, trace_feedback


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
