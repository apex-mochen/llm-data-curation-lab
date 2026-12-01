"""Publish and verify ordered, content-addressed JSONL training shards."""

import hashlib
import json
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path


def _measure(stream, corpus=None):
    digest = hashlib.sha256()
    size = rows = 0
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
        if corpus is not None:
            corpus.update(block)
        size += len(block)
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


class ReleaseWriter:
    """Write one serialized record per call. Only manifest replacement publishes a release."""

    def __init__(self, directory, shard_rows, provenance):
        if shard_rows <= 0:
            raise ValueError("shard_rows must be positive")
        self.root = Path(directory)
        self.shard_rows = shard_rows
        self.provenance = provenance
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
                with tempfile.NamedTemporaryFile(dir=self.root, prefix=".manifest-", delete=False) as pending:
                    self.stream = pending
                    pending.write((json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode())
                with _publication_lock(self.root):
                    os.replace(pending.name, self.root / "manifest.json")
        finally:
            if self.stream is not None:
                self.stream.close()
                Path(self.stream.name).unlink(missing_ok=True)


def verify_release(directory):
    """Read every published byte and check the declared training order and shard boundaries."""
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format") != "curation-jsonl-v1":
        raise ValueError("invalid release manifest format")
    shards = manifest.get("shards")
    if not isinstance(shards, list) or type(manifest.get("shard_rows")) is not int or manifest["shard_rows"] <= 0:
        raise ValueError("invalid shard layout")
    corpus = hashlib.sha256()
    size = rows = 0
    for i, shard in enumerate(shards):
        if not isinstance(shard, dict):
            raise ValueError(f"invalid shard descriptor at position {i}")
        digest = shard.get("sha256")
        if (
            not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
            or shard["path"] != f"{digest}.jsonl"
        ):
            raise ValueError(f"invalid digest or shard path at position {i}")
        with (root / shard["path"]).open("rb") as fin:
            nbytes, nrows, actual = _measure(fin, corpus)
        if (nbytes, nrows, actual) != (shard["bytes"], shard["rows"], digest):
            raise ValueError(f"shard verification failed at position {i}: {shard['path']}")
        if not 0 < nrows <= manifest["shard_rows"] or (i < len(shards) - 1 and nrows != manifest["shard_rows"]):
            raise ValueError(f"invalid shard boundary at position {i}")
        size += nbytes
        rows += nrows
    if (size, rows, corpus.hexdigest()) != (manifest["bytes"], manifest["rows"], manifest["sha256"]):
        raise ValueError("release totals or ordered corpus digest differ")
    return {"shards": len(shards), "rows": rows, "bytes": size, "sha256": corpus.hexdigest()}
