import hashlib
import json

import pytest

from curation_lab import trajectory_review
from curation_lab.release import ReleaseReader, ReleaseWriter
from curation_lab.trajectory_export import export_trajectory_repair
from curation_lab.trajectory_review import (
    apply_trajectory_reviews,
    compare_step_reviews,
    ingest_step_labels,
    replay_trajectory_bundle,
    verify_trajectory_repair,
)


def write_bundle(path):
    path.mkdir()
    rows = [
        {
            "id": key,
            "effective_label": "helpful",
            "baseline_label": "helpful",
            "source": {"split": "test", "rollouts_sha256": "source"},
            "model_output": key,
        }
        for key in ("a", "b")
    ]
    payloads = {
        "steps.jsonl": "".join(json.dumps(row) + "\n" for row in rows),
        "decisions.json": json.dumps([{"review_id": "R01", "id": "a", "verdict": "unhelpful"}]),
    }
    for name, content in payloads.items():
        (path / name).write_bytes(content.encode())
    manifest = {
        "format": "frozen-trajectory-review-v1",
        "purpose": "evaluation-only",
        "reviewer": {"name": "Codex", "kind": "ai", "heuristic_visible": True},
        "rollouts": 2,
        "inputs": {"rollouts.jsonl": "source", "codex-review.md": "notes"},
        "files": {name: hashlib.sha256(content.encode()).hexdigest() for name, content in payloads.items()},
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")


def test_repair_preserves_unreviewed_rows_and_rejects_stale_decisions(tmp_path):
    bundle, output = tmp_path / "bundle", tmp_path / "output"
    write_bundle(bundle)
    report = replay_trajectory_bundle(bundle, output)
    other = replay_trajectory_bundle(bundle, tmp_path / "replay")
    assert report == other
    assert report["label_changes"] == ["a"]
    assert report["counts"] == {"modified": 1, "unchanged": 1}
    assert report["review_counts"]["pending"] == 1
    old, new = (report["changes"][0][side]["record"] for side in ("before", "after"))
    assert old["source"] == new["source"]
    assert old["model_output"] == new["model_output"]
    assert new["baseline_label"] == "helpful" and new["effective_label"] == "unhelpful"
    assert new["review"]["reviewer"]["kind"] == "ai"

    decisions = json.loads((output / "bound-decisions.json").read_text(encoding="utf8"))
    decisions[0]["assignment_sha256"] = "stale assignment"
    with pytest.raises(ValueError, match="different assignment"):
        apply_trajectory_reviews(
            output / "scores",
            decisions,
            queue=output / "review",
            queue_sha256=new["review"]["queue_sha256"],
            baseline_sha256=report["before"]["manifest_sha256"],
        )


def test_bundle_rejects_changed_payload_before_publish(tmp_path):
    bundle = tmp_path / "bundle"
    write_bundle(bundle)
    (bundle / "decisions.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="bundle hash mismatch"):
        replay_trajectory_bundle(bundle, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_verifier_detects_valid_snapshot_with_unreviewed_row_edit(tmp_path):
    bundle, output = tmp_path / "bundle", tmp_path / "output"
    write_bundle(bundle)
    report = replay_trajectory_bundle(bundle, output)
    scores = output / "scores"
    repaired = report["after"]["manifest_sha256"]
    options = {
        "queue": output / "review",
        "queue_sha256": report["after"]["provenance"]["queue_sha256"],
        "baseline_sha256": report["before"]["manifest_sha256"],
    }
    decisions = json.loads((output / "bound-decisions.json").read_text(encoding="utf8"))
    assert verify_trajectory_repair(scores, decisions, repaired_sha256=repaired, **options)["verified_rows"] == 2
    with ReleaseReader(scores, snapshot_sha256=repaired) as reader:
        rows = list(reader)
        provenance = reader.provenance
    with ReleaseWriter(scores, 8, provenance) as writer:
        writer.write(rows[0].decode())
        writer.write(rows[1].decode().replace('"model_output":"b"', '"model_output":"edited"'))
    with pytest.raises(ValueError, match="repaired row 1 differs"):
        verify_trajectory_repair(scores, decisions, repaired_sha256=writer.manifest_sha256, **options)
    assert verify_trajectory_repair(scores, decisions, repaired_sha256=repaired, **options)["verified_rows"] == 2


def test_failed_retry_keeps_repaired_scores_current(tmp_path, monkeypatch):
    bundle, output = tmp_path / "bundle", tmp_path / "output"
    write_bundle(bundle)
    baseline_and_repair = replay_trajectory_bundle(bundle, output)
    scores = output / "scores"
    repaired = baseline_and_repair["after"]["manifest_sha256"]
    baseline = baseline_and_repair["before"]["manifest_sha256"]
    original_apply = trajectory_review.apply_trajectory_reviews

    def stop_before_activation(*args, **kwargs):
        with ReleaseReader(scores) as reader:
            assert reader.manifest_sha256 == repaired
        with ReleaseReader(scores, snapshot_sha256=baseline) as reader:
            assert reader.manifest_sha256 == baseline
        raise RuntimeError("injected stop before activation")

    with monkeypatch.context() as attempt:
        attempt.setattr(trajectory_review, "apply_trajectory_reviews", stop_before_activation)
        with pytest.raises(RuntimeError, match="injected stop"):
            replay_trajectory_bundle(bundle, output)
    assert trajectory_review.apply_trajectory_reviews is original_apply
    with ReleaseReader(scores) as reader:
        assert reader.manifest_sha256 == repaired
    assert replay_trajectory_bundle(bundle, output) == baseline_and_repair


def test_incomplete_first_run_does_not_publish_score_pointer(tmp_path, monkeypatch):
    bundle, output = tmp_path / "bundle", tmp_path / "output"
    write_bundle(bundle)

    def stop_before_activation(*args, **kwargs):
        raise RuntimeError("injected stop before activation")

    monkeypatch.setattr(trajectory_review, "apply_trajectory_reviews", stop_before_activation)
    with pytest.raises(RuntimeError, match="injected stop"):
        replay_trajectory_bundle(bundle, output)
    assert not (output / "scores" / "manifest.json").exists()
    with ReleaseReader(output / "review") as queue:
        baseline = queue.provenance["baseline_sha256"]
    with ReleaseReader(output / "scores", snapshot_sha256=baseline) as reader:
        assert len(list(reader)) == 2


def test_historical_repairs_resolve_their_own_ledger(tmp_path):
    bundle, output = tmp_path / "bundle", tmp_path / "output"
    write_bundle(bundle)
    report = replay_trajectory_bundle(bundle, output)
    scores = output / "scores"
    baseline = report["before"]["manifest_sha256"]
    first = report["after"]["manifest_sha256"]
    queue_sha256 = report["after"]["provenance"]["queue_sha256"]
    options = {"queue": output / "review", "queue_sha256": queue_sha256, "baseline_sha256": baseline}

    decision_file = output / "bound-decisions.json"
    decisions = json.loads(decision_file.read_text(encoding="utf8"))
    changed = [{**decisions[0], "verdict": "uncertain"}]
    second, _ = apply_trajectory_reviews(scores, changed, **options)
    decision_file.unlink()
    assert second != first
    assert verify_trajectory_repair(scores, repaired_sha256=first, **options)["review_counts"]["unhelpful"] == 1
    assert verify_trajectory_repair(scores, repaired_sha256=second, **options)["review_counts"]["uncertain"] == 1
    with pytest.raises(ValueError, match="differ from the ledger"):
        verify_trajectory_repair(scores, changed, repaired_sha256=first, **options)
    ledger_sha = report["after"]["provenance"]["decisions_sha256"]
    (scores / "decisions" / f"{ledger_sha}.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="ledger failed SHA-256"):
        verify_trajectory_repair(scores, repaired_sha256=first, **options)


def test_legacy_repaired_snapshots_accept_explicit_ledger(tmp_path):
    bundle, output = tmp_path / "bundle", tmp_path / "output"
    write_bundle(bundle)
    report = replay_trajectory_bundle(bundle, output)
    scores = output / "scores"
    with ReleaseReader(scores, snapshot_sha256=report["after"]["manifest_sha256"]) as current:
        rows = list(current)
        provenance = dict(current.provenance)
    del provenance["decisions_sha256"]
    with ReleaseWriter(scores, 8, provenance) as writer:
        for row in rows:
            writer.write(row.decode("utf8"))
    options = {
        "queue": output / "review",
        "queue_sha256": provenance["queue_sha256"],
        "baseline_sha256": provenance["baseline_sha256"],
        "repaired_sha256": writer.manifest_sha256,
    }
    with pytest.raises(ValueError, match="legacy repairs require an explicit decision ledger"):
        verify_trajectory_repair(scores, **options)
    decisions = json.loads((output / "bound-decisions.json").read_text(encoding="utf8"))
    assert verify_trajectory_repair(scores, decisions, **options)["verified_rows"] == 2


def test_export_is_independent_and_selects_only_the_pinned_history(tmp_path):
    bundle, output = tmp_path / "bundle", tmp_path / "output"
    write_bundle(bundle)
    report = replay_trajectory_bundle(bundle, output)
    original = report["after"]["manifest_sha256"]
    decisions = json.loads((output / "bound-decisions.json").read_text(encoding="utf8"))
    options = {
        "queue": output / "review",
        "queue_sha256": report["after"]["provenance"]["queue_sha256"],
        "baseline_sha256": report["before"]["manifest_sha256"],
    }
    newer, _ = apply_trajectory_reviews(output / "scores", [], **options)
    assert newer != original
    portable = tmp_path / "portable"
    exported = export_trajectory_repair(output, portable, repaired_sha256=original)
    assert exported["verified_rows"] == 2
    with pytest.raises(FileExistsError):
        export_trajectory_repair(output, portable, repaired_sha256=newer)
    output.rename(tmp_path / "unavailable")

    with ReleaseReader(portable / "scores") as reader:
        assert reader.manifest_sha256 == original
    with pytest.raises(FileNotFoundError):
        ReleaseReader(portable / "scores", snapshot_sha256=newer)
    options["queue"] = portable / "review"
    verified = verify_trajectory_repair(portable / "scores", repaired_sha256=original, **options)
    assert verified["review_counts"]["unhelpful"] == 1
    assert verify_trajectory_repair(portable / "scores", decisions, repaired_sha256=original, **options) == verified


def test_export_rejects_corrupted_copied_ledger_before_activation(tmp_path):
    bundle, output = tmp_path / "bundle", tmp_path / "output"
    write_bundle(bundle)
    report = replay_trajectory_bundle(bundle, output)
    old = report["after"]
    ledger = output / "scores" / "decisions" / f"{old['provenance']['decisions_sha256']}.json"
    ledger.write_bytes(b"[]")
    portable = tmp_path / "portable"
    with pytest.raises(ValueError, match="ledger failed SHA-256"):
        export_trajectory_repair(output, portable, repaired_sha256=old["manifest_sha256"])
    assert not portable.exists()


def test_drilldown_distinguishes_corrected_and_pending_steps(tmp_path):
    bundle, output = tmp_path / "bundle", tmp_path / "output"
    write_bundle(bundle)
    report = replay_trajectory_bundle(bundle, output)
    options = {
        "queue": output / "review",
        "queue_sha256": report["after"]["provenance"]["queue_sha256"],
        "baseline_sha256": report["before"]["manifest_sha256"],
        "repaired_sha256": report["after"]["manifest_sha256"],
    }
    diagnostics = verify_trajectory_repair(output / "scores", case_ids=["a", "b"], **options)["diagnostics"]
    assert diagnostics["by_baseline_verdict"] == {"unspecified": {"label_corrected": 1, "pending": 1}}
    corrected, pending = (diagnostics["cases"][key][0] for key in ("a", "b"))
    assert corrected["outcome"] == "label_corrected"
    assert corrected["review"]["review_id"] == "R01"
    assert corrected["source"] == {"split": "test", "rollouts_sha256": "source"}
    assert pending["effective_label"] == "helpful"
    assert pending["outcome"] == "pending" and pending["review"] is None
    assert verify_trajectory_repair(output / "scores", case_ids=[], **options)["diagnostics"]["cases"] == {}
    with pytest.raises(ValueError, match="case IDs absent"):
        verify_trajectory_repair(output / "scores", case_ids=["unknown"], **options)


def test_ingest_binds_second_reader_to_the_same_assignments(tmp_path):
    bundle, output = tmp_path / "bundle", tmp_path / "output"
    write_bundle(bundle)
    first = replay_trajectory_bundle(bundle, output)
    options = {
        "assignment_sha256": first["after"]["provenance"]["queue_sha256"],
        "reviewer": {"name": "Test reviewer", "kind": "human", "heuristic_visible": False},
        "rubric": b"Measure whether the step makes progress.",
    }
    with pytest.raises(ValueError, match="unknown submitted review ID"):
        ingest_step_labels(output, {"wrong": "uncertain"}, **options)

    newer = ingest_step_labels(output, {"R01": "uncertain"}, **options)
    assert ingest_step_labels(output, {"R01": "uncertain"}, **options) == newer
    assert newer["review_counts"] == {"helpful": 0, "unhelpful": 0, "uncertain": 1, "pending": 1}
    assert newer["queue_sha256"] != options["assignment_sha256"]
    with ReleaseReader(output / "review", snapshot_sha256=newer["queue_sha256"]) as queue:
        assert queue.provenance["assignment_sha256"] == options["assignment_sha256"]
        assert queue.provenance["reviewer"] == options["reviewer"]
    with ReleaseReader(output / "scores", snapshot_sha256=newer["snapshot_sha256"]) as reader:
        reviewed = json.loads(next(iter(reader)))
        assert reviewed["effective_label"] == "uncertain"
        assert reviewed["review"]["reviewer"] == options["reviewer"]
    with ReleaseReader(output / "scores") as current:
        assert current.manifest_sha256 == first["after"]["manifest_sha256"]

    portable = tmp_path / "portable"
    exported = export_trajectory_repair(output, portable, repaired_sha256=newer["snapshot_sha256"])
    assert exported["review_counts"] == newer["review_counts"]
    with ReleaseReader(portable / "review", snapshot_sha256=options["assignment_sha256"]) as assignments:
        assert assignments.provenance["reviewer"]["kind"] == "ai"


def test_compare_counts_only_shared_decisions_in_agreement(tmp_path):
    bundle, output = tmp_path / "bundle", tmp_path / "output"
    write_bundle(bundle)
    report = replay_trajectory_bundle(bundle, output)
    first = report["after"]["manifest_sha256"]
    arguments = {
        "assignment_sha256": report["after"]["provenance"]["queue_sha256"],
        "reviewer": {"name": "Fixture reviewer", "kind": "human", "heuristic_visible": False},
        "rubric": b"Rate progress given preceding actions.",
    }
    second = ingest_step_labels(output, {"R01": "uncertain"}, **arguments)
    compared = compare_step_reviews(output, first, second["snapshot_sha256"])
    assert compared["coverage"] == {"both_reviewed": 1, "left_only": 0, "right_only": 0, "pending_both": 1}
    assert compared["agreement_on_overlap"] == 0
    assert compared["label_matrix"]["unhelpful"]["uncertain"] == 1
    assert compared["disagreements"][0]["step_id"] == "a"
    empty, _ = apply_trajectory_reviews(
        output / "scores",
        [],
        queue=output / "review",
        queue_sha256=arguments["assignment_sha256"],
        baseline_sha256=report["before"]["manifest_sha256"],
    )
    no_overlap = compare_step_reviews(output, first, empty)
    assert no_overlap["coverage"]["left_only"] == 1
    assert no_overlap["agreement_on_overlap"] is None
