import functools
import hashlib
import json
import threading

import pytest

from bench.bench_http_ranges import RangeHandler
from bench.bench_http_shards import ShardServer
from curation_lab.cli import main
from curation_lab.range_index import RangeIndex, build_range_index
from curation_lab.release import ReleaseReader, ReleaseWriter
from curation_lab.shard_source import HttpShardSource


@pytest.fixture
def remote(tmp_path):
    root = tmp_path / "origin"
    rows = [json.dumps({"id": i, "text": "x" * i}).encode() + b"\n" for i in range(20)]
    with ReleaseWriter(root, 20, {"source": "fixture"}) as writer:
        for row in rows:
            writer.write(row.decode())
    digest = writer.manifest_sha256
    index_path = tmp_path / "ranges.json"
    receipt = build_range_index(root, index_path, snapshot_sha256=digest, chunk_rows=2)
    local = tmp_path / "client"
    local.mkdir()
    (local / "manifest.json").write_bytes((root / "manifest.json").read_bytes())
    index = RangeIndex(local, index_path, snapshot_sha256=digest, index_sha256=receipt["sha256"])
    with ShardServer(("127.0.0.1", 0), functools.partial(RangeHandler, directory=str(root))) as server:
        server.metrics = threading.Condition()
        server.requests = server.transferred = server.active = 0
        server.delay = server.bytes_per_second = 0
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield root, local, digest, index_path, index, rows, server
        finally:
            server.shutdown()
            worker.join()


def test_same_checkpoint_and_merged_http_range(remote):
    _, local, digest, _, index, rows, server = remote
    source = HttpShardSource(f"http://127.0.0.1:{server.server_port}/")
    kwargs = {"rank": 1, "world_size": 4, "partition": "rows", "snapshot_sha256": digest, "shard_source": source}
    with ReleaseReader(local, range_index=index, **kwargs) as reader:
        assert next(reader) == rows[5]
        cursor = reader.state_dict()
        assert list(reader) == rows[6:10]
    with server.metrics:
        assert server.metrics.wait_for(lambda: server.active == 0, timeout=3)
        assert (server.requests, server.transferred) == (1, len(b"".join(rows[4:10])))
    with ReleaseReader(local, checkpoint=cursor, range_index=index, **kwargs) as reader:
        assert list(reader) == rows[6:10]
        range_state = reader.state_dict()
    with ReleaseReader(local, checkpoint=cursor, **kwargs) as reader:
        assert list(reader) == rows[6:10]
        assert reader.state_dict() == range_state


def test_corruption_in_second_chunk_exposes_no_rows(remote):
    root, local, digest, _, index, rows, server = remote
    shard = next(root.glob("*.jsonl"))
    data = bytearray(shard.read_bytes())
    data[sum(map(len, rows[:6]))] ^= 1
    shard.write_bytes(data)
    source = HttpShardSource(f"http://127.0.0.1:{server.server_port}/")
    with ReleaseReader(
        local, rank=1, world_size=4, partition="rows", snapshot_sha256=digest, shard_source=source, range_index=index
    ) as reader:
        with pytest.raises(ValueError, match="range chunk verification"):
            next(reader)
        assert reader.state_dict()["next_row"] == 0


def test_range_metadata_and_http_status_are_checked(remote, monkeypatch):
    _, local, digest, index_path, index, _, server = remote
    with pytest.raises(ValueError, match="failed SHA-256"):
        RangeIndex(local, index_path, snapshot_sha256=digest, index_sha256="0" * 64)
    malformed = json.loads(index_path.read_bytes())
    next(iter(malformed["shards"].values()))[0][0] += 1
    content = json.dumps(malformed).encode()
    index_path.write_bytes(content)
    with pytest.raises(ValueError, match="totals differ"):
        RangeIndex(local, index_path, snapshot_sha256=digest, index_sha256=hashlib.sha256(content).hexdigest())
    method = RangeHandler.partial_response
    monkeypatch.setattr(RangeHandler, "partial_response", lambda self, b, s, e, t: method(self, b, s, e, t + 1))
    source = HttpShardSource(f"http://127.0.0.1:{server.server_port}/")
    with ReleaseReader(
        local, rank=1, world_size=4, partition="rows", snapshot_sha256=digest, shard_source=source, range_index=index
    ) as reader:
        with pytest.raises(ValueError, match="unexpected HTTP byte range"):
            next(reader)


def test_cli_issues_range_and_preserves_output(remote, tmp_path, capsysbinary):
    _, local, digest, index_path, _, rows, server = remote
    state = tmp_path / "state.json"
    flags = [
        "read",
        "--release",
        str(local),
        "--snapshot-sha256",
        digest,
        "--partition",
        "rows",
        "--world-size",
        "4",
        "--rank",
        "1",
        "--shard-url",
        f"http://127.0.0.1:{server.server_port}/",
        "--range-index",
        str(index_path),
        "--range-index-sha256",
        hashlib.sha256(index_path.read_bytes()).hexdigest(),
    ]
    assert main(flags + ["--save-state", str(state), "--limit", "2"]) == 0
    assert capsysbinary.readouterr().out == b"".join(rows[5:7])
    assert main(flags + ["--resume", str(state)]) == 0
    assert capsysbinary.readouterr().out == b"".join(rows[7:10])
