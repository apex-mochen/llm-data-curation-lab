"""Build and pin JSONL row ranges for immutable training shards."""

import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from pathlib import Path

from .release import _load_manifest


def build_range_index(directory, output, *, snapshot_sha256, chunk_rows=32):
    """Write a deterministic range index after verifying every source shard."""
    if type(chunk_rows) is not int or chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    root = Path(directory)
    if Path(output).resolve().is_relative_to(root.resolve()):
        raise ValueError("write the range index outside the release directory")
    manifest, pin = _load_manifest(root, snapshot_sha256)
    if snapshot_sha256 is None:
        raise ValueError("indexing requires an explicit snapshot digest")
    by_shard = {}
    for shard in manifest["shards"]:
        path = shard["path"]
        if path in by_shard:
            continue
        chunks = []
        size = rows = 0
        shard_hash = hashlib.sha256()
        with (root / path).open("rb") as stream:
            while rows < shard["rows"]:
                digest = hashlib.sha256()
                length = count = 0
                for _ in range(min(chunk_rows, shard["rows"] - rows)):
                    line = stream.readline(shard["bytes"] - size - length + 1)
                    if not line:
                        break
                    count += 1
                    length += len(line)
                    if size + length > shard["bytes"] or not line.endswith(b"\n"):
                        raise ValueError(f"shard verification failed: {path}")
                    digest.update(line)
                    shard_hash.update(line)
                if count == 0:
                    break
                chunks.append([length, count, digest.hexdigest()])
                size += length
                rows += count
            if stream.read(1) or (size, rows, shard_hash.hexdigest()) != (
                shard["bytes"],
                shard["rows"],
                shard["sha256"],
            ):
                raise ValueError(f"shard verification failed: {path}")
        by_shard[path] = chunks
    data = (
        json.dumps({"version": 1, "manifest_sha256": pin, "shards": by_shard}, separators=(",", ":")) + "\n"
    ).encode()
    with Path(output).open("xb") as stream:
        stream.write(data)
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "chunks": sum(map(len, by_shard.values()))}


class RangeIndex:
    """Validate a pinned index against the associated manifest and locate complete chunks."""

    def __init__(self, directory, index, *, snapshot_sha256, index_sha256):
        manifest, self.manifest_sha256 = _load_manifest(Path(directory), snapshot_sha256)
        if snapshot_sha256 is None:
            raise ValueError("range indexes require an explicit snapshot digest")
        data = Path(index).read_bytes()
        if hashlib.sha256(data).hexdigest() != index_sha256:
            raise ValueError("range index failed SHA-256 verification")
        spec = json.loads(data)
        if (
            not isinstance(spec, dict)
            or spec.get("version") != 1
            or spec.get("manifest_sha256") != self.manifest_sha256
        ):
            raise ValueError("range index does not match the release")
        shards = spec.get("shards")
        if not isinstance(shards, dict) or shards.keys() != {shard["path"] for shard in manifest["shards"]}:
            raise ValueError("range index does not cover the manifest shards")
        self._chunks = {}
        for shard in manifest["shards"]:
            path = shard["path"]
            if path in self._chunks:
                continue
            offset = row = 0
            chunks = []
            if not isinstance(shards[path], list):
                raise ValueError(f"invalid chunks for {path}")
            for entry in shards[path]:
                if not isinstance(entry, list) or len(entry) != 3:
                    raise ValueError(f"invalid chunk for {path}")
                length, count, digest = entry
                if (
                    type(length) is not int
                    or type(count) is not int
                    or not length >= count > 0
                    or not isinstance(digest, str)
                    or not re.fullmatch("[0-9a-f]{64}", digest)
                ):
                    raise ValueError(f"invalid chunk for {path}")
                chunks.append((offset, row, length, count, digest))
                offset += length
                row += count
            if (offset, row) != (shard["bytes"], shard["rows"]):
                raise ValueError(f"range index totals differ for {path}")
            self._chunks[path] = chunks

    def overlap(self, shard, start, stop):
        chunks = self._chunks[shard["path"]]
        first = bisect_right(chunks, start, key=lambda chunk: chunk[1]) - 1
        last = bisect_left(chunks, stop, key=lambda chunk: chunk[1])
        return chunks[first:last]
