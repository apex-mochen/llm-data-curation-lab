"""Compare sequential tracing and one shared source read on the frozen ADE releases."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch


def load_requests(releases, results):
    from bench.replay_ade_source import _pack_ids, _read_json

    requests = []
    for name in ("ade-selection-lineage.json", "ade-syntax-repair.json"):
        receipt = _read_json(results / name)
        seeds = receipt["seeds"]
        if isinstance(seeds, dict):
            seeds = [{"id": seed, "arms": case["arms"]} for seed, case in seeds.items()]
        for seed in seeds:
            arms = seed["arms"]
            before = _pack_ids(releases, arms["baseline"]["manifest_sha256"])
            after = _pack_ids(releases, arms["matched"]["manifest_sha256"])
            requests.append(
                {
                    "snapshot_sha256": receipt["snapshot_sha256"],
                    "seed": seed["id"],
                    "sample_ids": list(dict.fromkeys([*before, *after])),
                }
            )
    return requests


def worker(releases, shard, request_path, output, method):
    import psutil

    from curation_lab import ade_selection, openthoughts_source

    requests = json.loads(request_path.read_bytes())
    reads = []
    read_rows = openthoughts_source._read_source_rows

    def measure(path, expected, ordinals):
        reads.append({"hash_bytes": path.stat().st_size, "rows_requested": len(ordinals)})
        return read_rows(path, expected, ordinals)

    with patch.object(openthoughts_source, "_read_source_rows", side_effect=measure):
        if method == "batch":
            result = ade_selection.trace_many(releases, requests, source_shard=shard)
        else:
            result = {
                "reports": [
                    {
                        "snapshot_sha256": item["snapshot_sha256"],
                        "seed": item["seed"],
                        "trace": ade_selection.trace(releases, **item, source_shard=shard),
                    }
                    for item in requests
                ]
            }

    data_path = output.with_suffix(".response.json")
    with data_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256()
    with data_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    reports = [report["trace"] for report in result["reports"]]
    cases = [change for report in reports for change in report["changes"]]
    receipt = {
        "method": method,
        "reports": len(reports),
        "positions": sum(int(change["before"] is not None) + int(change["after"] is not None) for change in cases),
        "source_rows": len({(change["before"] or change["after"])["record"]["shard_row"] for change in cases}),
        "status_counts": dict(Counter(change["status"] for change in cases)),
        "output_bytes": data_path.stat().st_size,
        "output_sha256": digest.hexdigest(),
        "whole_shard_reads": len(reads),
        "shard_bytes_hashed": sum(read["hash_bytes"] for read in reads),
        "source_rows_requested": sum(read["rows_requested"] for read in reads),
        "peak_working_set_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None),
    }
    output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    data_path.unlink()


def main(args):
    root = args.out.resolve()
    root.mkdir()
    requests = load_requests(args.releases, args.results)
    request_path = root / "requests.json"
    request_path.write_text(json.dumps(requests, indent=2) + "\n", encoding="utf-8")
    runs = []
    for pair in range(args.pairs):
        sequence = ("sequential", "batch") if pair % 2 == 0 else ("batch", "sequential")
        for method in sequence:
            repo = args.candidate if method == "batch" else args.baseline
            env = dict(os.environ)
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(repo), env.get("PYTHONPATH")]))
            output = root / f"{pair + 1}-{method}.json"
            start = perf_counter()
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "worker",
                    str(args.releases),
                    str(args.shard),
                    str(request_path),
                    str(output),
                    method,
                ],
                cwd=repo,
                env=env,
                check=True,
            )
            seconds = perf_counter() - start
            receipt = json.loads(output.read_bytes())
            runs.append({"pair": pair + 1, "seconds": seconds, **receipt})
            print(json.dumps(runs[-1]), flush=True)

    assert len({run["output_sha256"] for run in runs}) == 1
    assert {run["positions"] for run in runs} == {3072}
    assert {run["source_rows"] for run in runs} == {1054}
    for run in runs:
        assert run["whole_shard_reads"] == (len(requests) if run["method"] == "sequential" else 1)
    summary = {
        method: median(run["seconds"] for run in runs if run["method"] == method) for method in ("sequential", "batch")
    }
    (root / "comparison.json").write_text(
        json.dumps({"median_seconds": summary, "runs": runs}, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(*(Path(item).resolve() for item in sys.argv[2:6]), sys.argv[6])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ("baseline", "candidate", "releases", "shard", "results", "out"):
            parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
        parser.add_argument("--pairs", type=int, default=3)
        args = parser.parse_args()
        if args.pairs < 1:
            parser.error("--pairs must be positive")
        main(args)
