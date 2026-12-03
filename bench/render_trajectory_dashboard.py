"""Render an offline dashboard from pinned trajectory repairs and original sources."""

import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from curation_lab.release import ReleaseReader
from curation_lab.trajectory_review import verify_trajectory_repair


def project_snapshot(release, pin, dataset, rollouts):
    with ReleaseReader(release / "scores", snapshot_sha256=pin) as reader:
        baseline = reader.provenance["baseline_sha256"]
        queue = reader.provenance["queue_sha256"]
        ledger = reader.provenance.get("decisions_sha256")
    if ledger is None:
        raise ValueError("dashboard requires a repair with a pinned decision ledger")
    verified = verify_trajectory_repair(
        release / "scores",
        queue=release / "review",
        queue_sha256=queue,
        baseline_sha256=baseline,
        repaired_sha256=pin,
        source_files=(dataset, rollouts),
    )

    projected = {}
    with (
        ReleaseReader(release / "scores", snapshot_sha256=baseline) as before,
        ReleaseReader(release / "scores", snapshot_sha256=pin) as after,
    ):
        for a, b in zip(before, after, strict=True):
            step = json.loads(b)
            review = step.get("review")
            old_label, new_label = step["baseline_label"], step["effective_label"]
            if review is None:
                outcome = "Pending"
            elif new_label == old_label:
                outcome = "Confirmed"
            elif "uncertain" in (old_label, new_label):
                outcome = "Uncertainty changed"
            else:
                outcome = "Corrected"
            projected[step["id"]] = {
                "outcome": outcome,
                "before": old_label,
                "after": new_label,
                "before_sha256": hashlib.sha256(a).hexdigest(),
                "after_sha256": hashlib.sha256(b).hexdigest(),
                "review": review,
            }
    with ReleaseReader(release / "review", snapshot_sha256=queue) as reader:
        reviewer = reader.provenance["reviewer"]
    return {
        "pin": pin,
        "baseline": baseline,
        "queue": queue,
        "ledger": ledger,
        "reviewer": reviewer,
        "verification": verified["source_verification"],
        "steps": projected,
    }


def dashboard_data(release, pins, dataset, rollouts, summary_path):
    snapshots = [project_snapshot(release, pin, dataset, rollouts) for pin in pins]
    if not snapshots or any(s["baseline"] != snapshots[0]["baseline"] for s in snapshots):
        raise ValueError("need repairs of the same baseline")
    source = snapshots[0]["verification"]
    dataset_bytes = dataset.read_bytes()
    rollout_bytes = rollouts.read_bytes().replace(b"\r\n", b"\n")
    if (hashlib.sha256(dataset_bytes).hexdigest(), hashlib.sha256(rollout_bytes).hexdigest()) != (
        source["dataset_sha256"],
        source["rollouts_sha256"],
    ):
        raise ValueError("source files changed after verification")
    dataset_rows = dataset_bytes.splitlines()
    raw_summary = summary_path.read_bytes().replace(b"\r\n", b"\n")
    summary = json.loads(raw_summary)
    cases = []
    for offset, line in enumerate(rollout_bytes.splitlines(keepends=True)):
        rollout = json.loads(line)
        original = json.loads(dataset_rows[rollout["source_row"]])
        target = Fraction(original["answer"].rsplit("#### ", 1)[-1].replace(",", "").strip())
        final = None if rollout["final"] is None else Fraction(rollout["final"])
        is_correct = final == target
        if rollout["target"] != str(target) or rollout["correct"] is not is_correct:
            raise ValueError(f"rollout answer differs from the source at {rollout['id']}")
        cases.append(
            {
                "id": rollout["id"],
                "question": original["question"],
                "reference_answer": original["answer"],
                "source_row": rollout["source_row"],
                "rollout_row": offset,
                "rollout_row_sha256": hashlib.sha256(line).hexdigest(),
                "target": str(target),
                "final": rollout["final"],
                "result": "No final" if final is None else "Correct" if is_correct else "Incorrect",
                "steps": [
                    {
                        key: step[key]
                        for key in ("turn", "raw", "action", "argument", "observed", "verdict")
                        if key in step
                    }
                    for step in rollout["steps"]
                ],
            }
        )
    verdict_counts = Counter(step["verdict"] for case in cases for step in case["steps"])
    if (
        summary["source_sha256"] != source["dataset_sha256"]
        or summary["ordinals"] != [case["source_row"] for case in cases]
        or summary["count"] != len(cases)
        or summary["correct"] != sum(case["result"] == "Correct" for case in cases)
        or summary["with_final"] != sum(case["final"] is not None for case in cases)
        or summary["steps"] != verdict_counts
    ):
        raise ValueError("run summary differs from its frozen rollouts")
    with ReleaseReader(release / "scores", snapshot_sha256=snapshots[0]["baseline"]) as reader:
        citation = json.loads(next(reader))["source"]
    return {
        "model": summary["model"],
        "seed": summary["seed"],
        "summary_sha256": hashlib.sha256(raw_summary).hexdigest(),
        "dataset": citation["dataset"],
        "revision": citation["dataset_revision"],
        "split": citation["split"],
        "source_verification": source,
        "snapshots": snapshots,
        "cases": cases,
    }


def render(data):
    template = Path(__file__).with_name("trajectory_dashboard.html").read_text(encoding="utf8")
    # Text from source rows belongs to the JSON script, including script-like fragments.
    body = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("{{DASHBOARD_DATA}}", body, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repair", action="append", required=True, help="pinned repair digest, repeat to compare")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.release.resolve()):
        parser.error("write the dashboard outside the verified release")
    data = dashboard_data(args.release, args.repair, args.dataset, args.rollouts, args.summary)
    args.output.write_text(render(data), encoding="utf8", newline="\n")
    print(
        json.dumps(
            {
                **data["source_verification"],
                "snapshots": [
                    {"sha256": s["pin"], "outcomes": Counter(v["outcome"] for v in s["steps"].values())}
                    for s in data["snapshots"]
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
