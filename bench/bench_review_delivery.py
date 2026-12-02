"""Read six verified Data-Juicer queue releases using Ray Data with duplicate, out-of-order deliveries."""

import argparse
import hashlib
import json
import platform
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
import ray

from curation_lab.release import ReleaseReader
from curation_lab.review import publish_review_queue, restore_review_order


def deliver_rank(batch):
    lines = []
    retries = []
    for item in batch.to_pylist():
        retried = False
        if item["fail_once"]:
            marker = Path(item["fail_once"])
            task_id = ray.get_runtime_context().get_task_id()
            try:
                first = marker.open("x", encoding="utf8")
            except FileExistsError:
                if marker.read_text(encoding="utf8") != task_id:
                    raise RuntimeError("a different Ray task saw the injected failure")
                retried = True
            else:
                with first:
                    first.write(task_id)
                raise RuntimeError("injected transient review-read failure")
        with ReleaseReader(
            item["release"], rank=item["rank"], world_size=4, partition="rows", snapshot_sha256=item["snapshot"]
        ) as reader:
            ranked = list(reader)
            lines.extend(reversed(ranked))
            retries.extend([retried] * len(ranked))
    return pa.table(
        {"line": lines, "worker": [ray.get_runtime_context().get_worker_id()] * len(lines), "retried": retries}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, help="Work directory of the Data-Juicer group-routing replay")
    parser.add_argument("receipts", type=Path, help="Published group-routing/results.json")
    parser.add_argument("work", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    receipts = json.loads(args.receipts.read_bytes())["workloads"]
    results = {
        "python": platform.python_version(),
        "platform": platform.system(),
        "pyarrow": pa.__version__,
        "ray": ray.__version__,
        "num_cpus": 2,
        "rank_schedule": [3, 1, 0, 2, 1],
        "runs": [],
    }
    start = perf_counter()
    ray.init(address="local", num_cpus=2, include_dashboard=False, log_to_driver=False)
    results["ray_start_seconds"] = perf_counter() - start
    ray.data.DataContext.get_current().enable_progress_bars = False
    try:
        for layout in ("source", "partitioned", "interleaved"):
            fixture = args.fixtures / layout
            receipt = receipts[layout]
            snapshots = []
            for mode in ("baseline", "candidate"):
                queue = fixture / f"queue-1-{mode}.parquet"
                source_manifest = fixture / "manifest.json"
                if json.loads(source_manifest.read_bytes()) != receipt["manifest"]:
                    raise ValueError("scored source manifest differs from upstream receipt")
                expected = pq.read_table(queue).to_pylist()
                target = (args.work / layout / mode).resolve()
                start = perf_counter()
                snapshot = publish_review_queue(
                    queue,
                    source_manifest,
                    target,
                    shard_rows=64,
                    expected_queue_sha256=receipt["output_parquet_sha256"],
                )["snapshot_sha256"]
                published = perf_counter() - start
                snapshots.append(snapshot)
                with tempfile.TemporaryDirectory(dir=args.work) as markers:
                    tasks = [
                        {
                            "release": str(target),
                            "snapshot": snapshot,
                            "rank": rank,
                            "fail_once": str(Path(markers).resolve() / "task-id") if rank == 2 else "",
                        }
                        for rank in results["rank_schedule"]
                    ]
                    start = perf_counter()
                    dataset = ray.data.from_items(tasks, override_num_blocks=len(tasks))
                    emitted = dataset.map_batches(
                        deliver_rank,
                        batch_format="pyarrow",
                        batch_size=None,
                        num_cpus=1,
                        max_retries=1,
                        retry_exceptions=True,
                    ).take_all()
                    assert sum(item["retried"] for item in emitted) == 80
                delivered = perf_counter() - start
                wire = [item["line"] for item in emitted]
                start = perf_counter()
                restored = restore_review_order(target, wire, snapshot_sha256=snapshot)
                collected = perf_counter() - start
                envelopes = [json.loads(line) for line in restored]
                rows = [env["record"] for env in envelopes]
                assert [env["ordinal"] for env in envelopes] == list(range(319)) and rows == expected
                ids = [r["id"] for r in rows]
                reasons = [r["selection_reasons"] for r in rows]
                ordered_ids = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
                ordered_reasons = hashlib.sha256(
                    json.dumps(reasons, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                assert (
                    ordered_ids == receipt["ordered_ids_sha256"]
                    and ordered_reasons == receipt["ordered_reasons_sha256"]
                )
                arrival = [json.loads(line)["ordinal"] for line in wire]
                counts = Counter(arrival)
                assert len(counts) == 319 and len(wire) == 399 and set(counts.values()) == {1, 2}
                inverted = sum(a > b for a, b in zip(arrival, arrival[1:]))
                assert inverted > 0
                results["runs"].append(
                    dict(
                        layout=layout,
                        mode=mode,
                        snapshot=snapshot,
                        source_queue_sha256=receipt["output_parquet_sha256"],
                        scored_manifest_sha256=hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
                        verified_scored_rows=sum(s["rows"] for s in receipt["manifest"]["shards"]),
                        ordered_ids_sha256=ordered_ids,
                        ordered_reasons_sha256=ordered_reasons,
                        ordered_jsonl_sha256=hashlib.sha256(b"".join(restored)).hexdigest(),
                        rows=len(rows),
                        deliveries=len(wire),
                        exact_duplicate_deliveries=len(wire) - len(rows),
                        descending_adjacent_arrivals=inverted,
                        ray_workers=len({x["worker"] for x in emitted}),
                        successful_same_task_retry_rows=sum(item["retried"] for item in emitted),
                        reason_records=sum(map(len, reasons)),
                        publish_and_verify_source_seconds=published,
                        ray_read_seconds=delivered,
                        restore_seconds=collected,
                    )
                )
                print(layout, mode, snapshot[:12], round(delivered, 3), flush=True)
            assert snapshots[0] == snapshots[1]
    finally:
        start = perf_counter()
        ray.shutdown()
        results["ray_shutdown_seconds"] = perf_counter() - start
    args.report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
