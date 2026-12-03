"""Publish and verify ordered, content-addressed JSONL training shards."""

import hashlib
import json
import os
import re
import tempfile
from contextlib import contextmanager
from itertools import islice
from pathlib import Path


_SPOOL_LIMIT = 1024 * 1024


def _measure(stream, corpus=None, copy=None, *, expected_bytes=None):
    digest = hashlib.sha256()
    size = rows = 0
    while True:
        block_size = 1024 * 1024
        if expected_bytes is not None:
            block_size = min(block_size, expected_bytes - size + 1)
        block = stream.read(block_size)
        if not block:
            break
        size += len(block)
        if expected_bytes is not None and size > expected_bytes:
            raise ValueError("shard exceeds its declared byte length")
        digest.update(block)
        if corpus is not None:
            corpus.update(block)
        if copy is not None:
            copy.write(block)
        rows += block.count(b"\n")
    return size, rows, digest.hexdigest()


@contextmanager
def _publication_lock(directory):
    # Serialize only file installation. Workers can curate different releases concurrently.
    # Closing the descriptor releases the OS lock even after abrupt process termination.
    with (directory / ".publish.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _retain_previous_manifest(root, new_data):
    # Called under the publication lock before moving the current pointer.
    try:
        previous = (root / "manifest.json").read_bytes()
    except FileNotFoundError:
        return
    if previous == new_data:
        return
    _retain_manifest(root, previous)


def _retain_manifest(root, data):
    snapshots = root / "snapshots"
    snapshots.mkdir(exist_ok=True)
    target = snapshots / f"{hashlib.sha256(data).hexdigest()}.json"
    saved = tempfile.NamedTemporaryFile(dir=snapshots, prefix=".pending-", delete=False)
    try:
        with saved:
            saved.write(data)
        os.replace(saved.name, target)
    finally:
        Path(saved.name).unlink(missing_ok=True)


class ReleaseWriter:
    """Write one serialized record per call and install its verified manifest.

    With activate=False, the result is accessible by digest without changing
    the current manifest pointer.
    """

    def __init__(self, directory, shard_rows, provenance, *, activate=True):
        if shard_rows <= 0:
            raise ValueError("shard_rows must be positive")
        self.root = Path(directory)
        self.shard_rows = shard_rows
        self.provenance = provenance
        self.activate = activate
        self.stream = None
        self.shards = []
        self.corpus = hashlib.sha256()

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        return self

    def write(self, line):
        if self.stream is None:
            self.stream = tempfile.NamedTemporaryFile(dir=self.root, prefix=".pending-", delete=False)
            self.digest = hashlib.sha256()
            self.rows = self.size = 0
        data = line.encode("utf-8")
        self.stream.write(data)
        self.digest.update(data)
        self.corpus.update(data)
        self.rows += 1
        self.size += len(data)
        if self.rows == self.shard_rows:
            self._finish_shard()

    def _finish_shard(self):
        self.stream.close()
        temporary = Path(self.stream.name)
        digest = self.digest.hexdigest()
        target = self.root / f"{digest}.jsonl"
        # A retry must repair a damaged file, even when its name and size match.
        with _publication_lock(self.root):
            try:
                with target.open("rb") as saved:
                    valid = _measure(saved) == (self.size, self.rows, digest)
            except FileNotFoundError:
                valid = False
            if valid:
                temporary.unlink()
            else:
                os.replace(temporary, target)
        self.shards.append({"path": target.name, "rows": self.rows, "bytes": self.size, "sha256": digest})
        self.stream = None

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                if self.stream is not None:
                    self._finish_shard()
                manifest = {
                    "format": "curation-jsonl-v1",
                    "shard_rows": self.shard_rows,
                    "rows": sum(shard["rows"] for shard in self.shards),
                    "bytes": sum(shard["bytes"] for shard in self.shards),
                    "sha256": self.corpus.hexdigest(),
                    "provenance": self.provenance,
                    "shards": self.shards,
                }
                data = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode()
                if self.activate:
                    with tempfile.NamedTemporaryFile(dir=self.root, prefix=".manifest-", delete=False) as pending:
                        self.stream = pending
                        pending.write(data)
                    with _publication_lock(self.root):
                        _retain_previous_manifest(self.root, data)
                        os.replace(pending.name, self.root / "manifest.json")
                else:
                    with _publication_lock(self.root):
                        _retain_manifest(self.root, data)
                self.manifest_sha256 = hashlib.sha256(data).hexdigest()
        finally:
            if self.stream is not None:
                self.stream.close()
                Path(self.stream.name).unlink(missing_ok=True)


def _read_manifest_bytes(root, snapshot_sha256=None):
    if snapshot_sha256 is not None and (
        not isinstance(snapshot_sha256, str) or not re.fullmatch("[0-9a-f]{64}", snapshot_sha256)
    ):
        raise ValueError("invalid snapshot SHA-256")
    # A publisher retains the outgoing pointer before replacing it. Looking at
    # the pointer first also covers a concurrent replacement between our reads.
    current = root / "manifest.json"
    try:
        data = current.read_bytes()
    except FileNotFoundError:
        if snapshot_sha256 is None:
            raise
        data = None
    manifest_digest = hashlib.sha256(data).hexdigest() if data is not None else None
    if snapshot_sha256 is not None and manifest_digest != snapshot_sha256:
        data = (root / "snapshots" / f"{snapshot_sha256}.json").read_bytes()
        manifest_digest = hashlib.sha256(data).hexdigest()
        if manifest_digest != snapshot_sha256:
            raise ValueError("retained snapshot manifest failed SHA-256 verification")
    return data, manifest_digest


def _load_manifest(root, snapshot_sha256=None):
    data, manifest_digest = _read_manifest_bytes(root, snapshot_sha256)
    manifest = json.loads(data)
    if not isinstance(manifest, dict) or manifest.get("format") != "curation-jsonl-v1":
        raise ValueError("invalid release manifest format")
    shards = manifest.get("shards")
    if not isinstance(shards, list) or type(manifest.get("shard_rows")) is not int or manifest["shard_rows"] <= 0:
        raise ValueError("invalid shard layout")
    size = rows = 0
    for i, shard in enumerate(shards):
        if not isinstance(shard, dict):
            raise ValueError(f"invalid shard descriptor at position {i}")
        digest = shard.get("sha256")
        if (
            not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
            or shard.get("path") != f"{digest}.jsonl"
        ):
            raise ValueError(f"invalid digest or shard path at position {i}")
        nrows, nbytes = shard.get("rows"), shard.get("bytes")
        if (
            type(nrows) is not int
            or not 0 < nrows <= manifest["shard_rows"]
            or type(nbytes) is not int
            or nbytes < nrows
        ):
            raise ValueError(f"invalid shard boundary at position {i}")
        if i < len(shards) - 1 and nrows != manifest["shard_rows"]:
            raise ValueError(f"invalid shard boundary at position {i}")
        size += nbytes
        rows += nrows
    if (
        type(manifest.get("rows")) is not int
        or type(manifest.get("bytes")) is not int
        or (size, rows) != (manifest["bytes"], manifest["rows"])
        or not isinstance(manifest.get("sha256"), str)
        or not re.fullmatch("[0-9a-f]{64}", manifest["sha256"])
    ):
        raise ValueError("invalid release totals or ordered corpus digest")
    return manifest, manifest_digest


def _verify_shard_stream(stream, shard, *, corpus=None, copy=None):
    try:
        actual = _measure(stream, corpus, copy, expected_bytes=shard["bytes"])
    except ValueError as error:
        raise ValueError(f"shard verification failed: {shard['path']}") from error
    if actual != (shard["bytes"], shard["rows"], shard["sha256"]):
        raise ValueError(f"shard verification failed: {shard['path']}")


def _read_shard(root, shard, *, corpus=None, copy=None, source=None):
    opened = source.open(shard) if source is not None else (root / shard["path"]).open("rb")
    with opened as stream:
        _verify_shard_stream(stream, shard, corpus=corpus, copy=copy)


def verify_release(directory, *, snapshot_sha256=None):
    """Read every published byte and check the declared training order and shard boundaries."""
    root = Path(directory)
    manifest, _ = _load_manifest(root, snapshot_sha256)
    corpus = hashlib.sha256()
    for shard in manifest["shards"]:
        _read_shard(root, shard, corpus=corpus)
    if corpus.hexdigest() != manifest["sha256"]:
        raise ValueError("release totals or ordered corpus digest differ")
    return {
        "shards": len(manifest["shards"]),
        "rows": manifest["rows"],
        "bytes": manifest["bytes"],
        "sha256": corpus.hexdigest(),
    }


class _RowSliceWriter:
    """Copy just the requested LF-delimited rows while the verifier hashes the whole shard."""

    def __init__(self, output, start, stop):
        self.output = output
        self.start, self.stop = start, stop
        self.row = 0
        self.terminated = False

    @staticmethod
    def _after_lines(block, number, offset=0):
        for _ in range(number):
            offset = block.index(b"\n", offset) + 1
        return offset

    def write(self, block):
        self.terminated = block.endswith(b"\n")
        first_row = self.row
        if first_row >= self.stop:
            return
        self.row += block.count(b"\n")
        if self.row < self.start:
            return
        left = self._after_lines(block, max(0, self.start - first_row))
        right = len(block)
        if self.stop <= self.row:
            right = self._after_lines(block, self.stop - max(self.start, first_row), left)
        self.output.write(memoryview(block)[left:right])


def _copy_verified_range(source, shard, chunks, start, stop, spool):
    offset, first_row = chunks[0][:2]
    end = chunks[-1][0] + chunks[-1][2]
    window = _RowSliceWriter(spool, start - first_row, stop - first_row)
    with source.open_range(shard, offset, end) as stream:
        for _, _, length, rows, expected in chunks:
            sha256 = hashlib.sha256()
            received = lines = 0
            terminated = False
            while received < length:
                data = stream.read(min(_SPOOL_LIMIT, length - received))
                if not data:
                    break
                received += len(data)
                lines += data.count(b"\n")
                terminated = data.endswith(b"\n")
                sha256.update(data)
                window.write(data)
            if (received, lines, sha256.hexdigest(), terminated) != (length, rows, expected, True):
                raise ValueError(f"range chunk verification failed: {shard['path']}")
        if stream.read(1):
            raise ValueError(f"HTTP response exceeds requested range: {shard['path']}")


class ReleaseReader:
    """Iterate verified JSONL bytes for one rank. Save state_dict() with the trainer checkpoint."""

    def __init__(
        self,
        directory,
        *,
        rank=0,
        world_size=1,
        partition="shards",
        checkpoint=None,
        manifest_sha256=None,
        snapshot_sha256=None,
        shard_source=None,
        range_index=None,
    ):
        if type(world_size) is not int or type(rank) is not int or not 0 <= rank < world_size:
            raise ValueError("rank must be in [0, world_size)")
        if partition not in ("shards", "rows"):
            raise ValueError("partition must be 'shards' or 'rows'")
        self.root = Path(directory)
        manifest, self.manifest_sha256 = _load_manifest(self.root, snapshot_sha256)
        if manifest_sha256 is not None and self.manifest_sha256 != manifest_sha256:
            raise ValueError("release manifest differs from the requested snapshot")
        if shard_source is not None and manifest_sha256 is None and snapshot_sha256 is None:
            raise ValueError("remote shards require an explicit release manifest digest")
        self.provenance = manifest.get("provenance", {})
        if range_index is not None and (shard_source is None or range_index.manifest_sha256 != self.manifest_sha256):
            raise ValueError("range index requires a shard source and matching snapshot")
        self._shard_source = shard_source
        self._range_index = range_index
        self.rank, self.world_size = rank, world_size
        self.partition = partition
        self._shard_rows = manifest["shard_rows"]
        units = manifest["rows"] if partition == "rows" else len(manifest["shards"])
        per_rank, extra = divmod(units, world_size)
        first = rank * per_rank + min(rank, extra)
        stop = first + per_rank + (rank < extra)
        if partition == "shards":
            first = min(first * self._shard_rows, manifest["rows"])
            stop = min(stop * self._shard_rows, manifest["rows"])
        first_shard, self._first_offset = divmod(first, self._shard_rows)
        past_last_shard = (stop + self._shard_rows - 1) // self._shard_rows
        self._shards = manifest["shards"][first_shard:past_last_shard]
        self.num_rows = stop - first
        self._position = 0
        if checkpoint is not None:
            if not isinstance(checkpoint, dict) or any(
                type(checkpoint.get(key)) is not int for key in ("version", "rank", "world_size", "next_row")
            ):
                raise ValueError("invalid reader checkpoint")
            position = checkpoint["next_row"]
            self._position = position
            if not 0 <= position <= self.num_rows or checkpoint != self.state_dict():
                raise ValueError("checkpoint does not match this release, rank or row range")
        self._iterator = self._lines()

    def state_dict(self):
        state = {
            "version": 1,
            "manifest_sha256": self.manifest_sha256,
            "rank": self.rank,
            "world_size": self.world_size,
            "next_row": self._position,
        }
        if self.partition == "rows":
            state.update(version=2, partition="rows")
        return state

    def _lines(self):
        if self._position == self.num_rows:
            return
        start, skip = divmod(self._first_offset + self._position, self._shard_rows)
        for index in range(start, len(self._shards)):
            shard = self._shards[index]
            # Read storage once. Finish verification before exposing the first row.
            stop = min(shard["rows"], skip + self.num_rows - self._position)
            with tempfile.SpooledTemporaryFile(max_size=_SPOOL_LIMIT) as verified:
                chunks = ()
                partial = skip or stop < shard["rows"]
                if self._range_index is not None and partial:
                    selected = self._range_index.overlap(shard, skip, stop)
                    if selected[-1][0] + selected[-1][2] - selected[0][0] < shard["bytes"]:
                        chunks = selected
                if chunks:
                    _copy_verified_range(self._shard_source, shard, chunks, skip, stop, verified)
                    terminated = True
                    skip, stop = 0, stop - skip
                elif shard["bytes"] > _SPOOL_LIMIT and partial:
                    window = _RowSliceWriter(verified, skip, stop)
                    _read_shard(self.root, shard, copy=window, source=self._shard_source)
                    terminated = window.terminated
                    skip, stop = 0, stop - skip
                else:
                    _read_shard(self.root, shard, copy=verified, source=self._shard_source)
                    verified.seek(-1, os.SEEK_END)
                    terminated = verified.read(1) == b"\n"
                if not terminated:
                    raise ValueError(f"unterminated JSONL record in {shard['path']}")
                verified.seek(0)
                for line in islice(verified, skip, stop):
                    self._position += 1
                    yield line
                skip = 0

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._iterator)

    def close(self):
        self._iterator.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def trace_release_sample(directory, sample_id, *, id_key="id", snapshots=()):
    """Find the exact published row for a stable sample ID in each verified snapshot."""
    return trace_release_samples(directory, [sample_id], id_key=id_key, snapshots=snapshots)[0]


def trace_release_samples(directory, sample_ids, *, id_key="id", snapshots=()):
    """Find multiple samples in caller order with one verified scan per snapshot."""
    histories = {}
    for sample_id in sample_ids:
        if type(sample_id) not in (str, int) or sample_id == "":
            raise ValueError("sample ID must be a nonempty string or an integer")
        if sample_id in histories:
            raise ValueError("sample IDs must be unique")
        histories[sample_id] = []
    if not histories:
        raise ValueError("provide at least one sample ID")

    for snapshot in snapshots or (None,):
        with ReleaseReader(directory, snapshot_sha256=snapshot) as reader:
            matches = {}
            for ordinal, line in enumerate(reader):
                row = json.loads(line)
                row_id = row.get(id_key)
                if type(row_id) not in (str, int) or row_id not in histories:
                    continue
                if row_id in matches:
                    raise ValueError(f"duplicate sample ID in snapshot {reader.manifest_sha256}")
                matches[row_id] = {"row": ordinal, "row_sha256": hashlib.sha256(line).hexdigest(), "record": row}
            for sample_id, history in histories.items():
                history.append(
                    {
                        "manifest_sha256": reader.manifest_sha256,
                        "provenance": reader.provenance,
                        "match": matches.get(sample_id),
                    }
                )
    return [{"id_key": id_key, "sample_id": sample_id, "history": history} for sample_id, history in histories.items()]
