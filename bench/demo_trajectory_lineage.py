"""Replay a review and repair for one training sample from STEM Data Lab."""

import argparse
import hashlib
import json
from pathlib import Path

from curation_lab.cli import main as curation_main
from curation_lab.release import trace_release_sample


def run(audit, out):
    with audit.open(encoding="utf-8") as stream:
        for line in stream:
            case = json.loads(line)
            if case["source"]["split"] != "train":
                raise ValueError("only training samples may be published by this demo")
            if any(step["verdict"] == "repeated_verified_action" for step in case["steps"]):
                break
        else:
            raise ValueError("expected a training example with a repeated verified action")
    out.mkdir()
    release = out / "release"
    row = {
        "id": case["id"],
        "domain": case["domain"],
        "source": case["source"],
        "text": case["question"] + "\n" + case["answer"],
        "action_audit": case["steps"],
        "review": {"status": "pending"},
    }
    pins = []
    for version in ("pending", "reviewed"):
        if version == "reviewed":
            row["review"] = {
                "status": "reviewed",
                "method": "deterministic-demo",
                "note": "Retain the source text and flag the repeated arithmetic action.",
            }
        source = out / f"{version}.jsonl"
        source.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        curation_main(["run", "--input", str(source), "--output", str(release), "--shard-rows", "1"])
        pins.append(hashlib.sha256((release / "manifest.json").read_bytes()).hexdigest())

    history = trace_release_sample(release, row["id"], snapshots=pins)
    old, new = [snapshot["match"] for snapshot in history["history"]]
    if old is None or new is None or old["row_sha256"] == new["row_sha256"]:
        raise RuntimeError("expected the same ID with distinct published row versions")
    if old["record"]["source"] != new["record"]["source"] or old["record"]["text"] != new["record"]["text"]:
        raise RuntimeError("expected the source reference and text to survive review")
    (out / "trace.json").write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, help="train JSONL produced by STEM Data Lab trajectory_audit.py")
    parser.add_argument("output", type=Path, help="a new output directory")
    args = parser.parse_args()
    run(args.audit, args.output)
