import hashlib
import json

import pytest

from curation_lab.trajectory_sources import verify_gsm8k_trajectory_sources


def test_sources_require_pinned_bytes_and_exact_original_step(tmp_path):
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
    result = verify_gsm8k_trajectory_sources([row], dataset, rollouts)
    assert result["verified_steps"] == result["verified_rollouts"] == 1

    with pytest.raises(ValueError, match="differs from original rollout"):
        verify_gsm8k_trajectory_sources([{**row, "observation": "3"}], dataset, rollouts)

    dataset.write_bytes(b'{"question":"What is 1+1?"}\n\n')
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_gsm8k_trajectory_sources([row], dataset, rollouts)
