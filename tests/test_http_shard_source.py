import functools
import json
from concurrent.futures import ThreadPoolExecutor
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from shutil import copyfile
from threading import Thread

import pytest

from curation_lab.release import ReleaseReader, ReleaseWriter
from curation_lab.shard_source import HttpShardSource


@pytest.fixture
def endpoint(tmp_path):
    origin = tmp_path / "origin"
    with ReleaseWriter(origin, 4, {"source": "fixture"}) as writer:
        for i in range(8):
            writer.write(json.dumps({"id": i}) + "\n")

    requests = []

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            requests.append(self.path)
            super().do_GET()

    manifest_root = tmp_path / "manifest"
    manifest_root.mkdir()
    copyfile(origin / "manifest.json", manifest_root / "manifest.json")
    with ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=origin)) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield origin, manifest_root, writer.manifest_sha256, f"http://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            thread.join()


def test_shared_cache_reads_remote_shard_once_and_resumes(endpoint, tmp_path):
    origin, local, pin, url, requests = endpoint
    source = HttpShardSource(url, tmp_path / "cache")

    def first(rank):
        with ReleaseReader(
            local, snapshot_sha256=pin, rank=rank, world_size=4, partition="rows", shard_source=source
        ) as reader:
            return [next(reader)], reader.state_dict()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(first, range(4)))
    assert len(requests) == len(set(requests)) == 2
    ordered = []
    for rank, (prefix, cursor) in enumerate(results):
        with ReleaseReader(
            local,
            snapshot_sha256=pin,
            rank=rank,
            world_size=4,
            partition="rows",
            shard_source=HttpShardSource(url, source.cache),
            checkpoint=cursor,
        ) as reader:
            ordered.extend(prefix + list(reader))
    assert [json.loads(line)["id"] for line in ordered] == list(range(8))
    assert len(requests) == 2

    first_shard = json.loads((origin / "manifest.json").read_bytes())["shards"][0]
    cached = next(source.cache.rglob(first_shard["path"]))
    cached.write_bytes(b"bad")
    with ReleaseReader(
        local, snapshot_sha256=pin, rank=0, world_size=4, partition="rows", shard_source=source
    ) as reader:
        assert len(list(reader)) == 2
    assert len(requests) == 3


def test_corrupt_remote_object_never_advances_cursor_or_installs_cache(endpoint, tmp_path):
    origin, local, pin, url, requests = endpoint
    source = HttpShardSource(url, tmp_path / "cache")
    with pytest.raises(ValueError, match="explicit release manifest digest"):
        ReleaseReader(local, shard_source=source)
    assert not requests
    shard = json.loads((origin / "manifest.json").read_bytes())["shards"][0]
    path = origin / shard["path"]
    original = path.read_bytes()
    path.write_bytes(original[:-1] + b"!")
    with ReleaseReader(local, snapshot_sha256=pin, shard_source=source) as reader:
        before = reader.state_dict()
        with pytest.raises(ValueError, match="shard verification failed"):
            next(reader)
        assert reader.state_dict() == before
    assert not list(source.cache.rglob("*.jsonl"))
    assert not list(source.cache.rglob(".pending-*"))

    path.write_bytes(original + b"extra")
    with ReleaseReader(local, snapshot_sha256=pin, shard_source=HttpShardSource(url)) as reader:
        with pytest.raises(ValueError, match="shard verification failed"):
            next(reader)
        assert reader.state_dict() == before

    path.write_bytes(original)
    with ReleaseReader(local, snapshot_sha256=pin, shard_source=source) as reader:
        assert json.loads(next(reader)) == {"id": 0}
