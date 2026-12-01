"""Checkpoint four readers, republish twice, and reconstruct the original GSM8K epoch."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from bench.bench_sharded_release import CLI, RAW_SHA, REVISION, SHARD_ROWS, command, prepare, sha


def run(args):
    return subprocess.run([*CLI, *map(str, args)], capture_output=True, check=True).stdout


def must_refuse(args, state):
    before = state.read_bytes()
    proc = subprocess.run([*CLI, *map(str, args), "--save-state", str(state)], capture_output=True)
    assert proc.returncode == 2 and not proc.stdout and state.read_bytes() == before, proc.stderr
    return {"exit_code": proc.returncode, "bytes_emitted": len(proc.stdout), "cursor_unchanged": True}


def replay(work, cache):
    input_rows = prepare(cache, work)
    root = work / "release"
    publish = [*command(work, root), "--shard-rows", SHARD_ROWS]
    run(publish)
    pointer = root / "manifest.json"
    old = pointer.read_bytes()
    pin = sha(old)
    manifest = json.loads(old)
    oracle = b"".join((root / s["path"]).read_bytes() for s in manifest["shards"])
    assert sha(oracle) == manifest["sha256"]
    forks = []
    world = 4
    shard_counts = [len(manifest["shards"]) // world + (r < len(manifest["shards"]) % world) for r in range(world)]
    for rank, count in enumerate(shard_counts):
        start = sum(shard_counts[:rank])
        shards = manifest["shards"][start : start + count]
        expected = b"".join((root / s["path"]).read_bytes() for s in shards)
        cut = expected.count(b"\n") // 2 + 1
        state = work / f"rank-{rank}.json"
        read = ["read", "--release", root, "--rank", rank, "--world-size", world]
        prefix = run([*read, "--manifest-sha256", pin, "--limit", cut, "--save-state", state])
        assert prefix == b"".join(expected.splitlines(keepends=True)[:cut])
        forks.append((read, state, prefix, expected))

    versions = []
    for limit in (1024, 512):
        run([*publish, "--limit", limit])
        versions.append(
            {"input_limit": limit, "pin": sha(pointer.read_bytes()), **json.loads(run(["verify", "--release", root]))}
        )

    ranks, reconstructed = [], bytearray()
    refusals = {}
    for rank, (read, state, prefix, expected) in enumerate(forks):
        resume = [*read, "--resume", state]
        if rank == 0:
            refusals["current_manifest_guard"] = must_refuse([*resume, "--manifest-sha256", pin], state)
            refusals["checkpoint_against_new_release"] = must_refuse(resume, state)
        suffix = run([*resume, "--snapshot-sha256", pin])
        assert prefix + suffix == expected
        reconstructed.extend(prefix + suffix)
        ranks.append(
            {
                "rank": rank,
                "prefix_rows": prefix.count(b"\n"),
                "resumed_rows": suffix.count(b"\n"),
                "sha256": sha(expected),
            }
        )
    assert reconstructed == oracle
    verification = json.loads(run(["verify", "--release", root, "--snapshot-sha256", pin]))
    archive = root / "snapshots" / f"{pin}.json"
    assert archive.read_bytes() == old
    read, state, _, _ = forks[0]
    resume = [*read, "--resume", state, "--snapshot-sha256", pin]
    archive.write_bytes(old + b" ")  # Still valid JSON, now a different snapshot.
    refusals["wrong_manifest_digest"] = must_refuse(resume, state)
    archive.unlink()
    refusals["missing_retained_manifest"] = must_refuse(resume, state)
    archive.write_bytes(old)
    row = json.loads(state.read_bytes())["next_row"]
    shard = root / manifest["shards"][row // SHARD_ROWS]["path"]
    original = shard.read_bytes()
    shard.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    refusals["same_size_damage_in_resumed_shard"] = must_refuse(resume, state)
    assert json.loads(run(["verify", "--release", root]))["sha256"] == versions[-1]["sha256"]
    shard.write_bytes(original)
    assert run(resume) == forks[0][3][len(forks[0][2]) :]
    return {
        "source_revision": REVISION,
        "source_sha256": RAW_SHA,
        "input_rows": input_rows,
        "original_manifest_sha256": pin,
        "original_release": verification,
        "successor_releases": versions,
        "rank_recovery": ranks,
        "reconstructed_sha256": sha(reconstructed),
        "refusals": refusals,
        "current_verified_during_historical_shard_damage": True,
        "repaired_rank_replayed": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="download cache for the two pinned GSM8K splits")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as target:
        result = replay(Path(target), args.cache)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
