"""Check trusted queue and scored-manifest receipts against three Data-Juicer layouts."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import pyarrow.parquet as pq

from curation_lab.release import ReleaseReader
from curation_lab.review import publish_review_queue


def sha(data):
    return hashlib.sha256(data).hexdigest()


def replay(fixture, receipt, work):
    queue = fixture / "queue-1-candidate.parquet"
    manifest = fixture / "manifest.json"
    release = work / "original-release"
    queue_pin = receipt["source_queue_sha256"]
    source_pin = receipt["scored_manifest_sha256"]
    snapshot = publish_review_queue(
        queue,
        manifest,
        release,
        shard_rows=64,
        expected_queue_sha256=queue_pin,
        expected_scored_manifest_sha256=source_pin,
    )["snapshot_sha256"]
    assert snapshot == receipt["snapshot"]
    pointer = (release / "manifest.json").read_bytes()
    assert sha(pointer) == snapshot
    expected = pq.read_table(queue).to_pylist()
    with ReleaseReader(release, snapshot_sha256=snapshot) as reader:
        lines = list(reader)
    assert len(expected) == len(lines) == receipt["rows"] == 319
    assert sha(b"".join(lines)) == receipt["ordered_jsonl_sha256"]
    for ordinal, (line, row) in enumerate(zip(lines, expected)):
        envelope = json.loads(line)
        assert envelope["ordinal"] == ordinal and envelope["record"] == row

    # Create a valid extra shard in a separate directory. All original citations keep their coordinates.
    sources = work / "sources"
    sources.mkdir()
    changed = json.loads(manifest.read_bytes())
    for entry in changed["shards"]:
        shutil.copyfile(fixture / entry["path"], sources / entry["path"])
    extra = {**changed["shards"][0], "path": "uncited.parquet"}
    shutil.copyfile(sources / changed["shards"][0]["path"], sources / extra["path"])
    changed["shards"].append(extra)
    alternative = sources / "manifest.json"
    alternative.write_bytes((json.dumps(changed, indent=2) + "\n").encode())

    # With only the queue pin, the altered source is valid and produces the exact same ordered assignments.
    alternate_release = work / "alternate-release"
    alternate_snapshot = publish_review_queue(
        queue, alternative, alternate_release, shard_rows=64, expected_queue_sha256=queue_pin
    )["snapshot_sha256"]
    assert alternate_snapshot != snapshot
    with ReleaseReader(alternate_release, snapshot_sha256=alternate_snapshot) as reader:
        assert list(reader) == lines
    try:
        publish_review_queue(
            queue,
            alternative,
            release,
            shard_rows=64,
            expected_queue_sha256=queue_pin,
            expected_scored_manifest_sha256=source_pin,
        )
    except ValueError as exc:
        if "scored manifest differs" not in str(exc):
            raise
    else:
        raise AssertionError("publisher accepted a different scored manifest for the fixed receipt")
    assert (release / "manifest.json").read_bytes() == pointer
    with ReleaseReader(release, snapshot_sha256=snapshot) as reader:
        assert list(reader) == lines
    return {
        "layout": receipt["layout"],
        "queue_sha256": queue_pin,
        "trusted_scored_manifest_sha256": source_pin,
        "alternate_scored_manifest_sha256": sha(alternative.read_bytes()),
        "uncited_shard_rows": extra["rows"],
        "ordered_jsonl_sha256": sha(b"".join(lines)),
        "assignments": len(lines),
        "original_snapshot_after_rejection": snapshot,
        "alternate_snapshot_with_only_queue_pin": alternate_snapshot,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, help="Working directory produced by the upstream group-routing replay")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    receipt_path = Path(__file__).with_name("review_delivery_results.json")
    receipts = {r["layout"]: r for r in json.loads(receipt_path.read_bytes())["runs"] if r["mode"] == "candidate"}
    runs = []
    for layout in ("source", "partitioned", "interleaved"):
        with tempfile.TemporaryDirectory() as work:
            runs.append(replay(args.fixtures / layout, receipts[layout], Path(work)))
    args.report.write_text(
        json.dumps({"receipt": "bench/review_delivery_results.json", "runs": runs}, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
