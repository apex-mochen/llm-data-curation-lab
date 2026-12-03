"""Read digest-addressed training shards from an HTTP object endpoint."""

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .release import _publication_lock, _verify_shard_stream


class HttpShardSource:
    """Open only assigned shards, with an optional shared local content cache."""

    def __init__(self, base_url, cache=None):
        endpoint = urlsplit(base_url)
        if endpoint.scheme not in ("http", "https") or not endpoint.netloc or endpoint.query or endpoint.fragment:
            raise ValueError("expected an HTTP(S) shard base URL without a query or fragment")
        self.base_url = base_url.rstrip("/") + "/"
        self.cache = Path(cache) if cache is not None else None
        self._transfer_locks = tuple(Lock() for _ in range(32)) if self.cache is not None else ()

    def _response(self, shard):
        return urlopen(self.base_url + shard["path"], timeout=60)

    @contextmanager
    def open_range(self, shard, start, end):
        request = Request(
            self.base_url + shard["path"],
            headers={"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"},
        )
        expected = f"bytes {start}-{end - 1}/{shard['bytes']}"
        with urlopen(request, timeout=60) as stream:
            if (
                stream.status != 206
                or stream.headers.get("Content-Range") != expected
                or stream.headers.get("Content-Encoding", "identity") != "identity"
            ):
                raise ValueError(f"unexpected HTTP byte range for {shard['path']}")
            yield stream

    @contextmanager
    def open(self, shard):
        if self.cache is None:
            with self._response(shard) as stream:
                yield stream
            return

        directory = self.cache / shard["sha256"]
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / shard["path"]
        cached = self._open_hit(target, shard)
        if cached is None:
            slot = int(shard["sha256"][:2], 16) % len(self._transfer_locks)
            with self._transfer_locks[slot]:
                cached = self._open_hit(target, shard)
                if cached is None:
                    with _publication_lock(directory):
                        cached = self._open_verified(target, shard)
                        if cached is None:
                            self._fetch(shard, target)
                            cached = target.open("rb")
        with cached:
            yield cached

    def _open_hit(self, target, shard):
        try:
            return self._open_verified(target, shard)
        except PermissionError:
            # Windows can reject an open while another process installs the file.
            # Retry under the same lock used for installation.
            return None

    @staticmethod
    def _open_verified(target, shard):
        try:
            cached = target.open("rb")
        except FileNotFoundError:
            return None
        try:
            _verify_shard_stream(cached, shard)
            cached.seek(0)
        except ValueError:
            cached.close()
            return None
        except BaseException:
            cached.close()
            raise
        return cached

    def _fetch(self, shard, target):
        pending = tempfile.NamedTemporaryFile(dir=target.parent, prefix=".pending-", delete=False)
        try:
            with pending, self._response(shard) as stream:
                _verify_shard_stream(stream, shard, copy=pending)
            os.replace(pending.name, target)
        finally:
            Path(pending.name).unlink(missing_ok=True)
