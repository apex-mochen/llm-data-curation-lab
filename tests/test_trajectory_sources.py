import hashlib
import json

import pytest

from curation_lab.release import ReleaseReader
from curation_lab.trajectory_blind_review import export_blind_step_review
from curation_lab.trajectory_review import compare_step_reviews, ingest_step_labels, replay_trajectory_bundle
from curation_lab.trajectory_sources import verify_gsm8k_trajectory_sources


@pytest.fixture
def frozen_case(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_bytes(b'{"question":"What is 1+1?"}\n')
    rollouts = tmp_path / "rollouts.jsonl"
    raw = (
        json.dumps(
            {
                "id": "gsm8k-test:0",
                "source_row": 0,
                "question": "What is 1+1?",
                "steps": [
                    {
                        "turn": 0,
                        "action": "CALC",
                        "argument": "1+1",
                        "observed": "2",
                        "raw": "CALC 1+1",
                        "verdict": "new_action",
                    }
                ],
            }
        )
        + "\n"
    ).encode()
    rollouts.write_bytes(raw.replace(b"\n", b"\r\n"))
    row = {
        "id": "gsm8k-test:0:turn:0",
        "case_id": "gsm8k-test:0",
        "turn": 0,
        "question": "What is 1+1?",
        "action": "1+1",
        "observation": "2",
        "model_output": "CALC 1+1",
        "baseline_verdict": "new_action",
        "baseline_label": "helpful",
        "effective_label": "uncertain",
        "source": {
            "dataset": "GSM8K",
            "split": "test",
            "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
            "dataset_row": 0,
            "rollouts_sha256": hashlib.sha256(raw).hexdigest(),
            "rollout_row": 0,
            "rollout_row_sha256": hashlib.sha256(raw).hexdigest(),
        },
    }
    return row, dataset, rollouts


def test_sources_require_pinned_bytes_and_exact_original_step(frozen_case):
    row, dataset, rollouts = frozen_case
    result = verify_gsm8k_trajectory_sources([row], dataset, rollouts)
    assert result["verified_steps"] == result["verified_rollouts"] == 1

    with pytest.raises(ValueError, match="differs from original rollout"):
        verify_gsm8k_trajectory_sources([{**row, "observation": "3"}], dataset, rollouts)

    dataset.write_bytes(b'{"question":"What is 1+1?"}\n\n')
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_gsm8k_trajectory_sources([row], dataset, rollouts)



@pytest.fixture
def frozen_bundle(tmp_path, frozen_case):
    row, dataset, rollouts = frozen_case
    row["effective_label"] = row["baseline_label"]
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    payloads = {
        "steps.jsonl": json.dumps(row) + "\n",
        "decisions.json": json.dumps([{"id": row["id"], "review_id": "R01", "verdict": "unhelpful"}]) + "\n",
    }
    manifest = {
        "format": "frozen-trajectory-review-v1",
        "purpose": "evaluation-only",
        "reviewer": {"name": "Test reviewer", "kind": "ai", "heuristic_visible": True},
        "rollouts": 1,
        "inputs": {"rollouts.jsonl": row["source"]["rollouts_sha256"], "codex-review.md": "notes"},
        "files": {},
    }
    for name, content in payloads.items():
        (bundle / name).write_bytes(content.encode())
        manifest["files"][name] = hashlib.sha256(content.encode()).hexdigest()
    bundle_manifest = bundle / "manifest.json"
    bundle_manifest.write_text(json.dumps(manifest), encoding="utf8")
    return bundle, row, dataset, rollouts


def test_replay_checks_sources_before_publishing(tmp_path, frozen_bundle):
    bundle, row, dataset, rollouts = frozen_bundle
    release = tmp_path / "release"
    bundle_manifest = bundle / "manifest.json"
    manifest = json.loads(bundle_manifest.read_bytes())
    result = replay_trajectory_bundle(bundle, release, source_files=(dataset, rollouts))
    assert result["source_verification"]["verified_steps"] == 1
    active = release / "scores" / "manifest.json"
    original = active.read_bytes()

    # A changed bundle can still have internally consistent artifact hashes.
    invented = (json.dumps({**row, "model_output": "CALC 2+2"}) + "\n").encode()
    (bundle / "steps.jsonl").write_bytes(invented)
    manifest["files"]["steps.jsonl"] = hashlib.sha256(invented).hexdigest()
    bundle_manifest.write_text(json.dumps(manifest), encoding="utf8")
    for target in (release, tmp_path / "absent"):
        with pytest.raises(ValueError, match="differs from original rollout"):
            replay_trajectory_bundle(bundle, target, source_files=(dataset, rollouts))
    assert active.read_bytes() == original
    assert not (tmp_path / "absent").exists()



def test_blind_packet_round_trips_without_exposing_or_activating_scores(tmp_path, frozen_bundle):
    bundle, row, dataset, rollouts = frozen_bundle
    release = tmp_path / "release"
    first = replay_trajectory_bundle(bundle, release)
    old_score = first["after"]["manifest_sha256"]
    old_queue = first["after"]["provenance"]["queue_sha256"]
    packet = tmp_path / "packet.json"
    rubric = b"Judge whether the action adds information.\n"
    arguments = {
        "baseline_sha256": first["before"]["manifest_sha256"],
        "dataset": dataset,
        "rollouts": rollouts,
        "rubric": rubric,
    }
    receipt = export_blind_step_review(release, packet, **arguments)
    assert export_blind_step_review(release, packet, **arguments) == receipt
    [item] = json.loads(packet.read_bytes())
    assert set(item) == {"id", "question", "previous_actions", "action", "result"}
    assert item["id"] != row["id"]
    assert receipt["packet_sha256"] == hashlib.sha256(packet.read_bytes()).hexdigest()
    options = {
        "assignment_sha256": receipt["assignment_sha256"],
        "reviewer": {"kind": "ai", "name": "Test fixture", "heuristic_visible": True},
    }
    with pytest.raises(ValueError, match="rubric differs"):
        ingest_step_labels(release, {item["id"]: "helpful"}, **options, rubric=b"different rubric")
    new = ingest_step_labels(release, {item["id"]: "helpful"}, **options, rubric=rubric.replace(b"\n", b"\r\n"))
    repaired = new["snapshot_sha256"]
    with pytest.raises(ValueError, match="same frozen assignment"):
        compare_step_reviews(release, old_score, repaired)
    compared = compare_step_reviews(release, old_score, repaired, by_step=True)
    assert compared["coverage"]["both_reviewed"] == 1
    assert compared["disagreements"][0]["step_id"] == row["id"]
    assert compared["disagreements"][0]["review_ids"] == ["R01", item["id"]]
    with ReleaseReader(release / "scores") as reader:
        assert reader.manifest_sha256 == old_score
    with ReleaseReader(release / "review") as reader:
        assert reader.manifest_sha256 == old_queue
