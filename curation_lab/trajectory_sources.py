"""Verify released GSM8K scores against the original dataset and model outputs."""

import hashlib
import json
from pathlib import Path


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_gsm8k_trajectory_sources(rows, dataset_path, rollouts_path):
    """Check every calculator step and its cited source row from the input files."""
    if not rows:
        raise ValueError("no scored steps with a pinned GSM8K source")
    dataset = Path(dataset_path).read_bytes()
    # The STEM exporter fingerprints the frozen JSONL after LF normalization.
    rollouts = Path(rollouts_path).read_bytes().replace(b"\r\n", b"\n")
    dataset_digest, rollout_digest = _sha(dataset), _sha(rollouts)
    for row in rows:
        citations = row["source"]
        if citations.get("dataset") != "GSM8K" or citations.get("split") != "test":
            raise ValueError(f"expected GSM8K test lineage for {row['id']}")
        if citations.get("dataset_sha256") != dataset_digest or citations.get("rollouts_sha256") != rollout_digest:
            raise ValueError(f"original dataset or rollout SHA-256 mismatch for {row['id']}")

    cases = []
    expected = []
    dataset_rows = dataset.splitlines()
    for rollout_row, line in enumerate(rollouts.splitlines(keepends=True)):
        case = json.loads(line)
        source_row = case["source_row"]
        if type(source_row) is not int or not 0 <= source_row < len(dataset_rows):
            raise ValueError(f"invalid GSM8K row in rollout {rollout_row}")
        original = json.loads(dataset_rows[source_row])
        case_id = f"gsm8k-test:{source_row}"
        if case["id"] != case_id or case["question"] != original["question"]:
            raise ValueError(f"rollout {rollout_row} differs from GSM8K row {source_row}")
        cases.append(case_id)
        line_digest = _sha(line)
        expected.extend(
            (case_id, case["question"], source_row, rollout_row, line_digest, step)
            for step in case["steps"]
            if step.get("action") == "CALC"
        )

    if len(set(cases)) != len(cases) or len(expected) != len(rows):
        raise ValueError("duplicate rollout case or mismatched calculator step count")
    identifiers = set()
    for row, (case_id, question, source_row, rollout_row, line_digest, step) in zip(rows, expected, strict=True):
        identifier = f"{case_id}:turn:{step['turn']}"
        if identifier in identifiers:
            raise ValueError(f"duplicate calculator step {identifier}")
        identifiers.add(identifier)
        expected_fields = {
            "id": identifier,
            "case_id": case_id,
            "turn": step["turn"],
            "question": question,
            "action": step["argument"],
            "observation": step.get("observed"),
            "model_output": step["raw"],
            "baseline_verdict": step["verdict"],
            "baseline_label": "helpful" if step["verdict"] == "new_action" else "unhelpful",
        }
        citation = row["source"]
        if (
            any(row[key] != value for key, value in expected_fields.items())
            or citation["dataset_row"] != source_row
            or citation["rollout_row"] != rollout_row
            or citation["rollout_row_sha256"] != line_digest
        ):
            raise ValueError(f"repaired step differs from original rollout at {identifier}")

    return {
        "dataset_sha256": dataset_digest,
        "rollouts_sha256": rollout_digest,
        "verified_rollouts": len(cases),
        "verified_steps": len(rows),
    }
