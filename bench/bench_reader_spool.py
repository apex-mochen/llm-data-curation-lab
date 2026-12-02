"""Measure storage used by partial-shard consumers on the pinned public GSM8K release."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch


def worker(root, output, world, restart):
    from curation_lab import release
    from curation_lab.cli import main as cli

    if Path(release.__file__).resolve() != (Path.cwd() / "curation_lab/release.py").resolve():
        raise RuntimeError("worker imported a different checkout")
    data = (root / "manifest.json").read_bytes()
    manifest, pin = json.loads(data), hashlib.sha256(data).hexdigest()
    writes = spills = verified_bytes = 0
    read_shard = release._read_shard

    def count_reads(directory, descriptor, **kwargs):
        nonlocal verified_bytes
        read_shard(directory, descriptor, **kwargs)
        verified_bytes += descriptor["bytes"]

    class MeasuredSpool(tempfile.SpooledTemporaryFile):
        def write(self, b):
            nonlocal writes, spills
            already_on_disk = self._rolled
            n = super().write(b)
            writes += len(b)
            if self._rolled and not already_on_disk:
                spills += 1
            return n

    rank_ends = []
    with (
        patch.object(release, "_read_shard", count_reads),
        patch.object(release.tempfile, "SpooledTemporaryFile", MeasuredSpool),
        output.open("w+", encoding="utf8") as out,
    ):
        with redirect_stdout(out):
            for rank in range(world):
                args = [
                    "read",
                    "--release",
                    str(root),
                    "--partition",
                    "rows",
                    "--rank",
                    str(rank),
                    "--world-size",
                    str(world),
                    "--manifest-sha256",
                    pin,
                ]
                if restart:
                    count = manifest["rows"] // world + (rank < manifest["rows"] % world)
                    state = output.with_suffix(".json")
                    cli([*args, "--limit", str(count // 2), "--save-state", str(state)])
                    cli([*args, "--resume", str(state)])
                else:
                    cli(args)
                rank_ends.append(out.buffer.tell())
    print(
        json.dumps(
            dict(
                spool_bytes_written=writes,
                spools_rolled_to_disk=spills,
                source_bytes_verified=verified_bytes,
                rank_byte_ends=rank_ends,
            )
        )
    )


def replay(before, after, cache, world, pairs):
    from bench.bench_sharded_release import command, prepare
    from curation_lab.cli import main as cli
    from curation_lab.release import verify_release

    results = {}
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        prepare(cache, work)
        for shape, shard_rows in [("shared_large", 8192), ("original_small", 256)]:
            root = work / shape
            cli([*command(work, root), "--shard-rows", str(shard_rows)])
            manifest = json.loads((root / "manifest.json").read_bytes())
            expected = verify_release(root)
            # Independently derive each rank's exclusive byte end in published order.
            offsets = [0]
            for shard in manifest["shards"]:
                with (root / shard["path"]).open("rb") as source:
                    for line in source:
                        offsets.append(offsets[-1] + len(line))
            quotient, extra = divmod(manifest["rows"], world)
            ends = [offsets[k * quotient + min(k, extra)] for k in range(1, world + 1)]
            result = results[shape] = dict(release=expected, rank_byte_ends=ends, runs=[], restarts={})
            for pair in range(pairs + 1):
                restart = pair == pairs
                order = [("before", before), ("after", after)]
                if pair % 2:
                    order.reverse()
                group = {}
                for name, tree in order:
                    out = work / "epoch.jsonl"
                    args = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "_worker",
                        str(root),
                        str(out),
                        str(world),
                        str(int(restart)),
                    ]
                    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tree), os.environ.get("PYTHONPATH", "")]))
                    start = time.perf_counter()
                    stats = json.loads(subprocess.check_output(args, env=env, cwd=tree))
                    elapsed = time.perf_counter() - start
                    epoch = out.read_bytes()
                    assert stats.pop("rank_byte_ends") == ends
                    assert len(epoch) == expected["bytes"] and hashlib.sha256(epoch).hexdigest() == expected["sha256"]
                    group[name] = dict(seconds=elapsed, **stats)
                if restart:
                    result["restarts"] = group
                else:
                    result["runs"].append(group)
            result["median_seconds"] = {
                name: statistics.median(pair[name]["seconds"] for pair in result["runs"])
                for name in ("before", "after")
            }
    return results


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        root, out, world, restart = sys.argv[2:]
        worker(Path(root), Path(out), int(world), bool(int(restart)))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for key in ("before", "after", "cache", "output"):
            parser.add_argument("--" + key, type=Path, required=True)
        parser.add_argument("--world-size", type=int, default=32)
        parser.add_argument("--pairs", type=int, default=4)
        a = parser.parse_args()
        if min(a.world_size, a.pairs) < 1:
            parser.error("world size and pairs must be positive")
        result = dict(
            python=platform.python_version(),
            platform=platform.platform(),
            scope=(
                "One fresh process per arm reads rank partitions sequentially on local storage; "
                "wall time includes startup, JSONL output and exit."
            ),
            reader_source_sha256={
                name: hashlib.sha256((tree / "curation_lab/release.py").read_bytes()).hexdigest()
                for name, tree in (("before", a.before), ("after", a.after))
            },
            ranks=a.world_size,
            cases=replay(a.before.resolve(), a.after.resolve(), a.cache.resolve(), a.world_size, a.pairs),
        )
        a.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
