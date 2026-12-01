"""Measure four concurrent JSONL rank consumers against the same released corpus."""

import argparse
import contextlib
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from curation_lab import release
from curation_lab.cli import main as cli


class SliceOutput:
    """Filter rows inside the baseline worker, so both arms emit the same bytes to disk."""

    def __init__(self, stream, start, stop):
        self.buffer = self
        self.stream = stream
        self.start, self.stop = start, stop
        self.n = 0

    def write(self, row):
        if self.start <= self.n < self.stop:
            self.stream.write(row)
        self.n += 1

    def flush(self):
        self.stream.flush()


def worker(args):
    read_shard = release._read_shard
    traffic = {"shards": 0, "bytes": 0}

    def measured(root, shard, **kwargs):
        read_shard(root, shard, **kwargs)
        traffic["shards"] += 1
        traffic["bytes"] += shard["bytes"]

    release._read_shard = measured
    options = ["read", "--release", args.release, "--manifest-sha256", args.pin]
    if args.method == "assigned":
        options += ["--rank", str(args.rank), "--world-size", str(args.world_size)]
        start, stop = 0, args.stop - args.start
    else:
        start, stop = args.start, args.stop
    with args.output.open("wb") as output, contextlib.redirect_stdout(SliceOutput(output, start, stop)):
        cli(options)
    args.output.with_suffix(".json").write_text(json.dumps(traffic))


def check_restart(root, pin, world_size, rank_rows, temp_parent):
    cut = min(rank_rows, rank_rows // 2 + 1)
    cmd = [
        sys.executable,
        "-m",
        "curation_lab.cli",
        "read",
        "--release",
        str(root),
        "--world-size",
        str(world_size),
        "--rank",
        "0",
        "--manifest-sha256",
        pin,
    ]
    with tempfile.TemporaryDirectory(dir=temp_parent) as temp:
        directory = Path(temp)
        state = directory / "reader.json"
        digests = {}
        for name, extra in (
            ("complete", []),
            ("prefix", ["--limit", str(cut), "--save-state", str(state)]),
            ("suffix", ["--resume", str(state)]),
        ):
            with (directory / name).open("wb") as out:
                subprocess.run([*cmd, *extra], check=True, stdout=out)
        for arm, names in (("complete", ["complete"]), ("resumed", ["prefix", "suffix"])):
            digest = hashlib.sha256()
            counts = []
            for name in names:
                with (directory / name).open("rb") as stream:
                    counts.append(release._measure(stream, digest)[1])
            assert counts == ([rank_rows] if arm == "complete" else [cut, rank_rows - cut])
            digests[arm] = digest.hexdigest()
        assert digests["complete"] == digests["resumed"]
        return {"rank": 0, "rank_rows": rank_rows, "checkpoint_next_row": cut, "sha256": digests["complete"]}


def replay(args):
    root = args.release.resolve()
    raw = (root / "manifest.json").read_bytes()
    manifest, pin = json.loads(raw), hashlib.sha256(raw).hexdigest()
    reference = release.verify_release(root)
    ranges = []
    start = 0
    q, r = divmod(reference["shards"], args.world_size)
    for rank in range(args.world_size):
        first = rank * q + min(rank, r)
        n = sum(s["rows"] for s in manifest["shards"][first : first + q + (rank < r)])
        ranges.append((start, start + n))
        start += n
    assert start == reference["rows"]
    trials = []
    for pair in range(args.pairs):
        order = ("scan", "assigned") if pair % 2 == 0 else ("assigned", "scan")
        trial = {"pair": pair + 1, "order": order}
        for method in order:
            with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
                paths = [Path(temp) / f"{rank}.jsonl" for rank in range(args.world_size)]
                started = perf_counter()
                with ExitStack() as workers:
                    jobs = []
                    for rank, ((start, stop), path) in enumerate(zip(ranges, paths)):
                        jobs.append(
                            workers.enter_context(
                                subprocess.Popen(
                                    [
                                        sys.executable,
                                        "-m",
                                        "bench.bench_release_reader",
                                        "_worker",
                                        str(root),
                                        method,
                                        str(rank),
                                        str(args.world_size),
                                        str(start),
                                        str(stop),
                                        pin,
                                        str(path),
                                    ]
                                )
                            )
                        )
                    exits = [p.wait() for p in jobs]
                elapsed = perf_counter() - started
                if any(exits):
                    raise RuntimeError(f"rank processes exited with {exits}")
                digest = hashlib.sha256()
                total_bytes = total_shards = 0
                for path, (start, stop) in zip(paths, ranges):
                    with path.open("rb") as stream:
                        if release._measure(stream, digest)[1] != stop - start:
                            raise AssertionError(f"unexpected rank boundary for {path}")
                    traffic = json.loads(path.with_suffix(".json").read_bytes())
                    total_bytes += traffic["bytes"]
                    total_shards += traffic["shards"]
                assert digest.hexdigest() == reference["sha256"]
                factor = args.world_size if method == "scan" else 1
                assert total_bytes == reference["bytes"] * factor and total_shards == reference["shards"] * factor
                trial[method] = {"seconds": elapsed, "verified_bytes": total_bytes, "shards_read": total_shards}
        trials.append(trial)
    summary = {}
    for method in ("scan", "assigned"):
        median = statistics.median(t[method]["seconds"] for t in trials)
        summary[method] = {"median_seconds": median, "rows_per_second": reference["rows"] / median}
    restart = check_restart(root, pin, args.world_size, ranges[0][1], args.output.parent)
    report = {
        "release": reference,
        "manifest_sha256": pin,
        "world_size": args.world_size,
        "rank_ranges": ranges,
        "restart": restart,
        "summary": summary,
        "trials": trials,
        "python": platform.python_version(),
        "platform": platform.system(),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["_worker"]:
        parser.add_argument("release")
        parser.add_argument("method", choices=["scan", "assigned"])
        for key in ("rank", "world_size", "start", "stop"):
            parser.add_argument(key, type=int)
        parser.add_argument("pin")
        parser.add_argument("output", type=Path)
        worker(parser.parse_args(sys.argv[2:]))
    else:
        parser.add_argument("--release", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--pairs", type=int, default=6)
        parser.add_argument("--world-size", type=int, default=4)
        args = parser.parse_args()
        if min(args.pairs, args.world_size) < 1:
            parser.error("pairs and world size must be positive")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        replay(args)
