"""Replay verified GSM8K training repairs and check trace validation on archived releases."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from curation_lab.comparison_feedback import apply_packets, export_packet
from curation_lab.comparison_lineage import _line, _publish
from curation_lab.release import ReleaseReader
from curation_lab.training_repair import stage_repair, trace_repairs


def read_snapshot(directory, snapshot):
    with ReleaseReader(directory, snapshot_sha256=snapshot) as reader:
        return reader.provenance, [json.loads(line) for line in reader]


def run_trace(root, teacher, snapshot, sample_id):
    return subprocess.run(
        [sys.executable, "-m", "curation_lab.training_repair", str(root), "trace", str(teacher),
         "--candidate", snapshot, sample_id],
        capture_output=True, encoding="utf-8", check=False,
    )


def run_verify(root, teacher, snapshot):
    return subprocess.run(
        [sys.executable, "-m", "curation_lab.training_repair", str(root), "verify", str(teacher),
         "--candidate", snapshot],
        capture_output=True, encoding="utf-8", check=False,
    )


def replay(root, teacher, reference, *, verify_all=False):
    training = root / "training"
    feedback = reference["feedback"]
    assert feedback["source"] == "simulation"
    results = {}
    pack_checks = {}
    for arm, archived in reference["arms"].items():
        snapshot = archived["candidate_sha256"]
        provenance, rows = read_snapshot(training, snapshot)
        rebuilt = stage_repair(root, teacher, case_id=reference["review_case"], feedback=feedback, arm=arm,
                              teacher_sha256=reference["teacher_sha256"], sample_ids=reversed(archived["repaired_ids"]))
        assert rebuilt["candidate_sha256"] == snapshot
        assert [row["id"] for row in rows] == archived["ordered_ids"]
        traces = trace_repairs(root, teacher, candidate_sha256=snapshot, sample_ids=(row["id"] for row in rows))
        [repaired_first, *_] = archived["repaired_ids"]
        index = archived["ordered_ids"].index(repaired_first)
        cli = run_trace(root, teacher, snapshot, repaired_first)
        assert cli.returncode == 0 and json.loads(cli.stdout) == traces[index]
        verified = [row["id"] for row, trace in zip(rows, traces, strict=True) if trace["teacher_evidence"]]
        assert sorted(verified) == archived["repaired_ids"]
        assert all(not trace["training"]["changes"][0]["moved"] for trace in traces)
        results[arm] = {"repair_sha256": snapshot, "parent_sha256": provenance["parent_sha256"], "rows": len(traces),
                        "repaired": len(verified), "trace_sha256": hashlib.sha256(_line(traces).encode()).hexdigest()}
        if verify_all:
            check = run_verify(root, teacher, snapshot)
            assert check.returncode == 0, check.stderr
            pack = json.loads(check.stdout)
            assert pack["rows"] == len(traces) and set(pack["repaired_ids"]) == set(verified)
            assert pack["corrected_target_ids"] == rebuilt["corrected_target_ids"]
            pack_checks[arm] = pack

    archived = reference["arms"]["clean"]
    provenance, rows = read_snapshot(training, archived["candidate_sha256"])
    index = archived["ordered_ids"].index(archived["repaired_ids"][0])
    sample_id = rows[index]["id"]
    moved = list(reversed(rows))
    assert moved[index]["id"] != sample_id
    wrong_source, wrong_digest = deepcopy(rows), deepcopy(rows)
    wrong_source[index]["source"]["row"] += 1
    wrong_digest[index]["training_record_sha256"] = rows[0]["training_record_sha256"]
    assert wrong_digest[index]["training_record_sha256"] != rows[index]["training_record_sha256"]
    _, other = read_snapshot(training, reference["arms"]["refill"]["parent_sha256"])
    existing_ids = set(archived["ordered_ids"])
    inserted = next(row for row in other if row["id"] not in existing_ids)
    origin = {
        "comparison_sha256": feedback["comparison_sha256"],
        "reviewer": "lineage-replay-partial",
        "source": "simulation",
    }
    packet = export_packet(root, **origin)
    next(item for item in packet["items"] if item["id"] == reference["review_case"])["verdicts"]["A"] = "correct"
    partial = apply_packets(root, [packet], **origin)
    partial_context = {**origin, "id": reference["review_case"], "receipt_sha256": partial["receipt_sha256"]}
    cases = {
        "wrong_arm": (rows, {**provenance, "arm": "refill"}, sample_id),
        "moved_row": (moved, provenance, sample_id),
        "added_row": ([*rows, inserted], provenance, inserted["id"]),
        "wrong_source_row": (wrong_source, provenance, sample_id),
        "stale_record_digest": (wrong_digest, provenance, sample_id),
        "partial_review_receipt": (rows, {**provenance, "review_context": partial_context}, sample_id),
    }
    outcomes = {}
    for name, (records, lineage, requested_id) in cases.items():
        snapshot = _publish(training, records, provenance=lineage)
        # These releases open successfully. The inconsistency is between records or snapshots.
        assert len(read_snapshot(training, snapshot)[1]) == len(records)
        result = run_trace(root, teacher, snapshot, requested_id)
        outcomes[name] = {"snapshot_sha256": snapshot, "exit_code": result.returncode,
                          "stdout_bytes": len(result.stdout.encode()),
                          "error": result.stderr.rstrip().splitlines()[-1] if result.returncode else None}
    report = {"source": feedback["source"], "comparison_sha256": feedback["comparison_sha256"],
            "review_receipt_sha256": feedback["receipt_sha256"], "teacher_sha256": reference["teacher_sha256"],
            "valid": results, "inconsistent": outcomes}
    if verify_all:
        anchor = next(row["id"] for row in rows if row["id"] not in archived["repaired_ids"])
        mismatches = {
            "another_changed_row": wrong_source,
            "another_inserted_row": [*rows, inserted],
            "another_removed_row": [row for row in rows if row["id"] != sample_id],
            "another_reordered_pair": [*rows[:index], rows[-1], *rows[index + 1:-1], rows[index]],
        }
        rejected = {}
        for name, records in mismatches.items():
            snapshot = _publish(training, records, provenance=provenance)
            # The single-row lookup has valid evidence for this completely unrelated row.
            trace = run_trace(root, teacher, snapshot, anchor)
            assert trace.returncode == 0, trace.stderr
            check = run_verify(root, teacher, snapshot)
            assert check.returncode != 0 and not check.stdout
            rejected[name] = {
                "snapshot_sha256": snapshot,
                "traced_id": anchor,
                "trace_exit_code": trace.returncode,
                "verify_exit_code": check.returncode,
                "verify_stdout_bytes": len(check.stdout.encode()),
                "error": check.stderr.rstrip().splitlines()[-1],
            }
        report["whole_pack"] = {"valid": pack_checks, "out_of_scope_for_single_row": rejected}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("comparison", "teacher", "reference", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--verify-all", action="store_true")
    args = parser.parse_args()
    working = args.output / "comparison"
    shutil.copytree(args.comparison, working)
    receipt = replay(working, args.teacher, json.loads(args.reference.read_bytes()), verify_all=args.verify_all)
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
