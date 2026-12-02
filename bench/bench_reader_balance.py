"""Compare whole-shard and row-balanced training inputs with midpoint restarts."""

import argparse
import hashlib
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from bench.bench_sharded_release import SHARD_ROWS, command, prepare
from curation_lab import release
from curation_lab.cli import main as cli


def replay(root, work, world, batch_size, policy, pin, reference):
    counts = []
    checked_shards = checked_bytes = 0
    read_shard = release._read_shard

    def count_verified(directory, descriptor, **kwargs):
        nonlocal checked_shards, checked_bytes
        read_shard(directory, descriptor, **kwargs)
        checked_shards += 1
        checked_bytes += descriptor["bytes"]

    epoch = hashlib.sha256()
    resumed_epoch = hashlib.sha256()
    for rank in range(world):
        args = [
            "read",
            "--release",
            str(root),
            "--manifest-sha256",
            pin,
            "--world-size",
            str(world),
            "--rank",
            str(rank),
            "--partition",
            policy,
        ]
        with tempfile.TemporaryFile(mode="w+", encoding="utf8") as full:
            with redirect_stdout(full), patch.object(release, "_read_shard", count_verified):
                cli(args)
            full.seek(0)
            _, rows, digest = release._measure(full.buffer, epoch)
        counts.append(rows)
        state = work / "cursor.json"
        with tempfile.TemporaryFile(mode="w+", encoding="utf8") as resumed:
            with redirect_stdout(resumed):
                cli([*args, "--limit", str(rows // 2), "--save-state", str(state)])
                assert json.loads(state.read_bytes())["next_row"] == rows // 2
                cli([*args, "--resume", str(state)])
            resumed.seek(0)
            _, got, restarted_digest = release._measure(resumed.buffer, resumed_epoch)
        assert (got, restarted_digest) == (rows, digest)
    assert epoch.hexdigest() == resumed_epoch.hexdigest() == reference["sha256"]
    assert sum(counts) == reference["rows"]
    return {
        "world_size": world,
        "partition": policy,
        "rows_by_rank": counts,
        "idle_ranks": counts.count(0),
        "common_full_batches_per_rank": min(counts) // batch_size,
        "full_read_shards_verified": checked_shards,
        "full_read_bytes_verified": checked_bytes,
        "epoch_sha256": epoch.hexdigest(),
        "resumed_epoch_sha256": resumed_epoch.hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--release", type=Path, help="read an existing sharded release")
    source.add_argument("--cache", type=Path, help="prepare the pinned public GSM8K release from this download cache")
    parser.add_argument("--world-sizes", type=int, nargs="+", default=[4, 32])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.world_sizes) < 1 or args.batch_size < 1:
        parser.error("world sizes and batch size must be positive")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        root = args.release
        if root is None:
            prepare(args.cache, work)
            root = work / "release"
            cli([*command(work, root), "--shard-rows", str(SHARD_ROWS)])
        pin = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
        reference = release.verify_release(root, snapshot_sha256=pin)
        results = [
            replay(root, work, world, args.batch_size, policy, pin, reference)
            for world in args.world_sizes
            for policy in ("shards", "rows")
        ]
    args.output.write_text(
        json.dumps(
            {
                "manifest_sha256": pin,
                "release": reference,
                "batch_size": args.batch_size,
                "runs": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
