"""Compare batch repair lookup with the prior singleton lookup on archived releases."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from curation_lab import release
from curation_lab.comparison_lineage import _line
from curation_lab.training_repair import trace_repairs


def load_previous(path):
    spec = importlib.util.spec_from_file_location("curation_lab.training_repair_previous", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.trace_repair


def timed(replay):
    start = perf_counter()
    result = replay()
    return result, perf_counter() - start


def scan_volume(replay):
    read = release._read_shard
    shards = total = 0

    def count(root, shard, **kwargs):
        nonlocal shards, total
        shards += 1
        total += shard["bytes"]
        return read(root, shard, **kwargs)

    with patch.object(release, "_read_shard", count):
        replay()
    return {"shards": shards, "verified_bytes": total}


def benchmark(comparison, teacher, reference, previous_file, repeats):
    previous = load_previous(previous_file)
    pack_results = {}
    for arm, pack in reference["arms"].items():
        candidate_sha256 = pack["candidate_sha256"]
        ids = pack["ordered_ids"]

        def single():
            return [
                previous(comparison, teacher, candidate_sha256=candidate_sha256, sample_id=sample_id)
                for sample_id in ids
            ]

        def batch():
            return trace_repairs(comparison, teacher, candidate_sha256=candidate_sha256, sample_ids=ids)

        assert batch() == single()
        elapsed = {"single": [], "batch": []}
        for repeat in range(repeats):
            pair = [("single", single), ("batch", batch)]
            if repeat % 2:
                pair.reverse()
            measured = {}
            for name, replay in pair:
                measured[name], seconds = timed(replay)
                elapsed[name].append(seconds)
            assert measured["batch"] == measured["single"]
        trace_sha256 = hashlib.sha256(_line(measured["batch"]).encode()).hexdigest()
        pack_results[arm] = {
            "candidate_sha256": candidate_sha256,
            "rows": len(ids),
            "rows_with_teacher_evidence": sum(bool(row["teacher_evidence"]) for row in measured["batch"]),
            "trace_sha256": trace_sha256,
            "runs_seconds": elapsed,
            "median_seconds": {name: median(values) for name, values in elapsed.items()},
            "scan": {"single": scan_volume(single), "batch": scan_volume(batch)},
        }
    return {"pack_results": pack_results, "review_source": reference["feedback"]["source"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("comparison", "teacher", "reference", "previous", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Provide at least one paired run")
    report = benchmark(args.comparison, args.teacher, json.loads(args.reference.read_bytes()), args.previous, args.repeats)
    args.output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
