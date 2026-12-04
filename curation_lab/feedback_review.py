"""Stage a blind review queue from a pinned calculator-feedback experiment."""

import argparse
from collections import Counter
import json
import re
from fractions import Fraction
from pathlib import Path

from .calculator_feedback import verify_calculator_feedback
from .release import _publication_lock
from .trajectory_review import PURPOSE, _publish, _sha

ARMS = ("exact", "wrong", "withheld")
EVIDENCE_FORMAT = "calculator-feedback-review-v1"
RUBRIC = (
    "Judge this calculator action using only the question and preceding actions. "
    "Mark helpful if it adds a relevant result, unhelpful if it repeats or advances "
    "an incorrect derivation, and uncertain if the available context is insufficient."
)


def _review_record(trial, line_digest, evidence_digest):
    row = trial["source_row"]
    turn = trial["first_tool_turn"]
    if type(row) is not int or row < 0 or type(turn) is not int or turn < 0:
        raise ValueError("invalid source row or tool turn")
    observed, injected = trial["computed_value"], trial["wrong_value"]
    if Fraction(injected) != Fraction(observed) + 1 or set(trial["branches"]) != set(ARMS):
        raise ValueError(f"invalid feedback intervention for source row {row}")
    expected = {
        "exact": f"Calculator result: {observed}. Continue.",
        "wrong": f"Calculator result: {injected}. Continue.",
        "withheld": "Calculator result withheld. Continue.",
    }
    exact = trial["branches"]["exact"]
    identity = f"gsm8k-test:{row}"
    common_prefix = [(step["turn"], step["raw"], step["finish_reason"]) for step in exact["steps"][: turn + 1]]
    if [entry[0] for entry in common_prefix] != list(range(turn + 1)):
        raise ValueError(f"invalid prefix turn numbering for source row {row}")
    observation_records = []
    for arm in ARMS:
        case = trial["branches"][arm]
        prefix = case["steps"][: turn + 1]
        if (
            case["source_row"] != row
            or case["id"] != identity
            or case["question"] != exact["question"]
            or case["target"] != exact["target"]
            or case["correct"] != (case["final"] == case["target"])
            or len(prefix) != turn + 1
            or [(step["turn"], step["raw"], step["finish_reason"]) for step in prefix] != common_prefix
            or prefix[-1]["action"] != "CALC"
            or prefix[-1]["argument"] != trial["first_tool_action"]
            or prefix[-1]["observed"] != observed
            or prefix[-1]["feedback"] != expected[arm]
            or any("observed" in step for step in prefix[:-1])
        ):
            raise ValueError(f"feedback branches disagree at source row {row}")
        if any(
            "observed" in step and step["feedback"] != f"Calculator result: {step['observed']}. Continue."
            for step in case["steps"][turn + 1 :]
        ):
            raise ValueError(f"unexpected intervention after the selected turn for source row {row}")
        feedback = prefix[-1]["feedback"]
        observation = verify_calculator_feedback(trial["first_tool_action"], feedback)
        expected_status = {"exact": "match", "wrong": "mismatch", "withheld": "withheld"}[arm]
        if observation["status"] not in {expected_status, "needs_review"} or (
            observation["exact_result"] is not None and Fraction(observation["exact_result"]) != Fraction(observed)
        ):
            raise ValueError(f"calculator observation contradicts the recorded computation for source row {row}")
        observation_records.append({
            "id": f"{identity}:step:{turn}:{arm}",
            "review_step_id": f"{identity}:step:{turn}",
            "trial_sha256": line_digest,
            "arm": arm,
            "expression": trial["first_tool_action"],
            "rendered_feedback_sha256": _sha(feedback.encode()),
            **observation,
        })
    return {
        "id": f"{identity}:step:{turn}",
        "source": {
            "split": "test",
            "row": row,
            "trial_sha256": line_digest,
            "feedback_experiment_sha256": evidence_digest,
        },
        "question": exact["question"],
        "previous_actions": [entry[1] for entry in common_prefix[:-1]],
        "action": trial["first_tool_action"],
        "result": observed,
        "effective_label": "uncertain",
    }, observation_records


def stage_calculator_feedback(trials, output, *, trials_sha256, reviewer):
    """Publish unresolved assignments without exposing model outcomes to reviewers."""
    raw = Path(trials).read_bytes()
    if not re.fullmatch(r"[0-9a-f]{64}", trials_sha256) or _sha(raw) != trials_sha256:
        raise ValueError("calculator feedback evidence failed SHA-256 verification")
    records, observations = [], []
    for line in raw.splitlines():
        record, branch_evidence = _review_record(json.loads(line), _sha(line), trials_sha256)
        records.append(record)
        observations.extend(branch_evidence)
    if not records or len({row["id"] for row in records}) != len(records):
        raise ValueError("expected one distinct feedback trial per review step")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with _publication_lock(output):
        baseline = _publish(
            output / "scores",
            records,
            {
                "purpose": "evaluation-only",
                "format": EVIDENCE_FORMAT,
                "feedback_experiment_sha256": trials_sha256,
            },
            activate=False,
        )
        observation_release = _publish(
            output / "observation-evidence",
            observations,
            {
                "purpose": "evaluation-only",
                "format": "calculator-observation-evidence-v1",
                "feedback_experiment_sha256": trials_sha256,
                "baseline_sha256": baseline,
            },
            activate=False,
        )
        queue = _publish(
            output / "review",
            [
                {
                    "ordinal": index,
                    "review_id": f"feedback-{row['source']['trial_sha256'][:20]}",
                    "record": row,
                }
                for index, row in enumerate(records)
            ],
            {
                "purpose": PURPOSE,
                "format": EVIDENCE_FORMAT,
                "baseline_sha256": baseline,
                "reviewer": reviewer,
                "rubric_notes_sha256": _sha(RUBRIC.encode()),
            },
        )
    return {
        "feedback_experiment_sha256": trials_sha256,
        "baseline_sha256": baseline,
        "queue_sha256": queue,
        "pending": len(records),
        "observation_evidence_sha256": observation_release,
        "observation_counts": dict(Counter(item["status"] for item in observations)),
        "rubric": RUBRIC,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials-sha256", required=True)
    parser.add_argument("--reviewer", required=True)
    args = parser.parse_args()
    report = stage_calculator_feedback(
        args.trials, args.output, trials_sha256=args.trials_sha256, reviewer=args.reviewer
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
