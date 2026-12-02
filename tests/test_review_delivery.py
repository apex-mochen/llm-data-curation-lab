import hashlib
import json

import pytest

from curation_lab.cli import main
from curation_lab.release import ReleaseReader
from curation_lab.review import (
    publish_review_queue,
    reconcile_review_decisions,
    restore_review_order,
)

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def fixture(tmp_path):
    original = [
        {"id": "x", "text": "old x", "scores": {"A": 0.9, "B": 0.4}},
        {"id": "y", "text": "only y", "scores": {"A": 0.2, "B": 0.7}},
        {"id": "x", "text": "new x", "scores": {"A": 0.5, "B": 0.99}},
    ]
    for row in original:
        row["__dj__stats__"] = {"contamination_breakdown": {"suites": row.pop("scores")}}
    scored = tmp_path / "scored.parquet"
    pq.write_table(pa.Table.from_pylist(original), scored, row_group_size=2)
    manifest = tmp_path / "scores.json"
    entry = {"path": scored.name, "rows": 3, "sha256": hashlib.sha256(scored.read_bytes()).hexdigest()}
    manifest.write_text(json.dumps({"version": 1, "shards": [entry]}))
    reasons = [
        {"kind": "suite", "name": "A", "shard": 0, "row_group": 0, "row": 0},
        {"kind": "suite", "name": "B", "shard": 0, "row_group": 1, "row": 0},
        {"kind": "group", "name": "A", "shard": 0, "row_group": 1, "row": 0},
    ]
    rows = [
        dict(original[2], selection_reasons=reasons),
        dict(original[1], selection_reasons=[{"kind": "global", "name": None, "shard": 0, "row_group": 0, "row": 1}]),
    ]
    queue = tmp_path / "queue.parquet"
    pq.write_table(pa.Table.from_pylist(rows), queue)
    return queue, manifest, rows


def test_reconcile_review_pins_assignments_and_keeps_pending(tmp_path, capsys):
    queue, manifest, rows = fixture(tmp_path)
    release = tmp_path / "release"
    snapshot = publish_review_queue(queue, manifest, release)["snapshot_sha256"]
    with ReleaseReader(release, snapshot_sha256=snapshot) as reader:
        assignments = list(reader)
    decision = {
        "snapshot_sha256": snapshot,
        "ordinal": 1,
        "assignment_sha256": hashlib.sha256(assignments[1]).hexdigest(),
        "verdict": "unsure",
    }
    pq.write_table(pa.Table.from_pylist(list(reversed(rows))), queue)
    newer = publish_review_queue(queue, manifest, release)["snapshot_sha256"]
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text((json.dumps(decision) + "\n") * 2, encoding="utf-8")
    assert (
        main(
            [
                "reconcile-review",
                "--release",
                str(release),
                "--snapshot-sha256",
                snapshot,
                "--decisions",
                str(decisions),
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["counts"] == {
        "same_problem": 0,
        "same_template": 0,
        "different": 0,
        "unsure": 1,
        "pending": 1,
    }
    assert [item["verdict"] for item in report["decisions"]] == [None, "unsure"]
    for bad, message in (
        (dict(decision, snapshot_sha256=newer), "different review snapshot"),
        (dict(decision, assignment_sha256="0" * 64), "different assignment"),
        (dict(decision, verdict="different"), "conflicting verdicts"),
    ):
        with pytest.raises(ValueError, match=message):
            reconcile_review_decisions(release, [decision, bad], snapshot_sha256=snapshot)


def test_two_occurrences_retry_and_snapshot(tmp_path, capsys):
    queue, manifest, rows = fixture(tmp_path)
    release = tmp_path / "release"
    assert (
        main(
            [
                "publish-review",
                "--queue",
                str(queue),
                "--scored-manifest",
                str(manifest),
                "--output",
                str(release),
                "--expected-scored-manifest-sha256",
                hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "--shard-rows",
                "1",
            ]
        )
        == 0
    )
    snapshot = json.loads(capsys.readouterr().out)["snapshot_sha256"]
    with ReleaseReader(release, snapshot_sha256=snapshot) as reader:
        first, second = reader
    assert [json.loads(x)["record"] for x in (first, second)] == rows
    pq.write_table(pa.Table.from_pylist(list(reversed(rows))), queue)
    newer = publish_review_queue(queue, manifest, release)
    assert newer["snapshot_sha256"] != snapshot
    assert restore_review_order(release, [second, first, second], snapshot_sha256=snapshot) == [first, second]
    for bad, error in [
        ([first], "missing review ordinal"),
        ([first, second, second.replace(b"only y", b"changed")], "conflicting deliveries"),
        ([first.replace(b"0.99", b"0.98"), second], "differs from the pinned snapshot"),
        ([first, second.replace(b'"ordinal":1', b'"ordinal":9')], "invalid review ordinal"),
    ]:
        with pytest.raises(ValueError, match=error):
            restore_review_order(release, bad, snapshot_sha256=snapshot)


def test_source_receipt_rejects_self_consistent_uncited_shard(tmp_path):
    queue, manifest, _ = fixture(tmp_path)
    release = tmp_path / "release"
    pins = {
        "expected_queue_sha256": hashlib.sha256(queue.read_bytes()).hexdigest(),
        "expected_scored_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    snapshot = publish_review_queue(queue, manifest, release, **pins)["snapshot_sha256"]
    changed = json.loads(manifest.read_bytes())
    changed["shards"].append(changed["shards"][0])
    manifest.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="scored manifest differs"):
        publish_review_queue(queue, manifest, release, **pins)
    assert hashlib.sha256((release / "manifest.json").read_bytes()).hexdigest() == snapshot


@pytest.mark.parametrize(
    "defect",
    [
        "other_id",
        "wrong_score",
        "missing_group",
        "invalid_reason",
        "bad_hash",
        "duplicate_id",
        "unknown_suite",
        "duplicate_award",
        "unnamed_global_struct",
        "shared_global",
        "wrong_occurrence",
    ],
)
def test_bad_citations_do_not_replace_release(tmp_path, defect):
    queue, manifest, rows = fixture(tmp_path)
    original_sha = hashlib.sha256(queue.read_bytes()).hexdigest()
    release = tmp_path / "release"
    publish_review_queue(queue, manifest, release)
    pointer = (release / "manifest.json").read_bytes()
    if defect == "other_id":
        rows[0]["selection_reasons"][0]["row"] = 1
    elif defect == "wrong_score":
        rows[0]["__dj__stats__"]["contamination_breakdown"]["suites"]["A"] = 100
    elif defect == "missing_group":
        rows[0]["selection_reasons"][0]["row_group"] = 2
    elif defect == "invalid_reason":
        rows[1]["selection_reasons"][0]["name"] = "unknown"
    elif defect == "bad_hash":
        info = json.loads(manifest.read_bytes())
        info["shards"][0]["sha256"] = "0" * 64
        manifest.write_text(json.dumps(info))
    elif defect == "unknown_suite":
        rows[0]["selection_reasons"][0]["name"] = "NO_SUCH_SUITE"
    elif defect == "duplicate_award":
        rows[0]["selection_reasons"].append(rows[0]["selection_reasons"][1].copy())
    elif defect == "unnamed_global_struct":
        rows = [rows[1]]
        del rows[0]["selection_reasons"][0]["name"]
    elif defect == "shared_global":
        rows[1]["selection_reasons"].append(dict(rows[1]["selection_reasons"][0], kind="suite", name="B"))
    elif defect == "wrong_occurrence":
        rows[0]["selection_reasons"][0]["row_group"] = 1  # Still ID x and still a valid named suite.
    else:
        rows[1]["id"] = "x"
    pq.write_table(pa.Table.from_pylist(rows), queue)
    with pytest.raises(ValueError):
        publish_review_queue(
            queue, manifest, release, expected_queue_sha256=original_sha if defect == "wrong_occurrence" else None
        )
    assert (release / "manifest.json").read_bytes() == pointer
