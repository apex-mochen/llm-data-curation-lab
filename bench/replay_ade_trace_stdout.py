"""Measure the public trace-many CLI on frozen OpenThoughts selection packs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter, sleep

import psutil

from bench.replay_ade_source import _pack_ids


def make_requests(releases, receipt_path):
    receipt = json.loads(receipt_path.read_bytes())
    requests = []
    for case in receipt["seeds"]:
        arms = case["arms"]
        before = _pack_ids(releases, arms["baseline"]["manifest_sha256"])
        after = _pack_ids(releases, arms["matched"]["manifest_sha256"])
        requests.append(
            {
                "snapshot_sha256": receipt["snapshot_sha256"],
                "seed": case["id"],
                "sample_ids": list(dict.fromkeys([*before, *after])),
            }
        )
    return requests


def run(checkout, releases, requests, shard, output):
    env = dict(os.environ, PYTHONPATH=str(checkout), PYTHONUTF8="1")
    start = perf_counter()
    peak = 0
    with output.open("wb") as stream, output.with_suffix(".log").open("wb") as log:
        with subprocess.Popen(
            [
                sys.executable,
                "-m",
                "curation_lab.ade_selection",
                "trace-many",
                str(releases),
                str(requests),
                "--source-shard",
                str(shard),
            ],
            cwd=checkout,
            env=env,
            stdout=stream,
            stderr=log,
        ) as job:
            driver = psutil.Process(job.pid)
            while job.poll() is None:
                try:
                    processes = [driver, *driver.children(recursive=True)]
                except psutil.NoSuchProcess:
                    break
                for process in processes:
                    try:
                        memory = process.memory_info()
                        peak = max(peak, getattr(memory, "peak_wset", memory.rss))
                    except psutil.NoSuchProcess:
                        continue
                sleep(0.01)
            if job.wait() != 0:
                raise RuntimeError(f"trace-many failed. See {output.with_suffix('.log')}")
    seconds = perf_counter() - start
    digest = hashlib.sha256()
    with output.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    byte_count = output.stat().st_size
    output.unlink()
    return {"seconds": seconds, "peak_bytes": peak, "output_bytes": byte_count, "sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "releases", "receipt", "shard", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("--counts", nargs="+", type=int, default=(1, 3, 6))
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    requests = make_requests(args.releases, args.receipt)
    assert requests and all(count > 0 for count in args.counts) and args.pairs > 0
    cases = {}
    for count in args.counts:
        path = args.output / f"requests-{count}.json"
        path.write_text(json.dumps([requests[i % len(requests)] for i in range(count)]), encoding="utf-8")
        results = {"baseline": [], "candidate": []}
        for pair in range(args.pairs):
            order = ("baseline", "candidate") if pair % 2 == 0 else ("candidate", "baseline")
            for name in order:
                output = args.output / f"{count}-{pair}-{name}.json"
                result = run(getattr(args, name), args.releases, path, args.shard, output)
                results[name].append(result)
                print(count, pair, name, result, flush=True)
            assert results["candidate"][-1]["sha256"] == results["baseline"][-1]["sha256"]
        assert len({run["sha256"] for runs in results.values() for run in runs}) == 1
        cases[count] = {
            "runs": results,
            "median": {
                name: {
                    "seconds": median(run["seconds"] for run in runs),
                    "peak_bytes": median(run["peak_bytes"] for run in runs),
                }
                for name, runs in results.items()
            },
        }
        (args.output / "results.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
