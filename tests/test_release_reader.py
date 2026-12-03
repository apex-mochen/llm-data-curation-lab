import hashlib
import io
import json
import subprocess
import sys
from itertools import islice

import pytest

from curation_lab import release
from curation_lab.release import ReleaseReader, ReleaseWriter, trace_release_sample, trace_release_samples


def publish(path, n, shard_rows=3, version=0):
    rows = [json.dumps({"id": i, "text": "文"}, ensure_ascii=False).encode("utf8") + b"\n" for i in range(n)]
    with ReleaseWriter(path, shard_rows, {"version": version}) as out:
        for line in rows:
            out.write(line.decode())
    return rows


@pytest.mark.parametrize("partition", ["shards", "rows"])
@pytest.mark.parametrize("n,world", [(11, 3), (10, 1), (4, 7), (0, 3), (1, 1), (17, 5)])
def test_rank_partition_and_every_checkpoint(tmp_path, n, world, partition):
    rows = publish(tmp_path, n)
    joined = []
    for rank in range(world):
        kwargs = {"rank": rank, "world_size": world, "partition": partition}
        with ReleaseReader(tmp_path, **kwargs) as reader:
            part = list(reader)
            assert len(part) == reader.num_rows
            if partition == "rows":
                assert len(part) == n // world + (rank < n % world)
        joined.extend(part)
        for split in range(len(part) + 1):
            with ReleaseReader(tmp_path, **kwargs) as reader:
                assert list(islice(reader, split)) == part[:split]
                state = reader.state_dict()
            with ReleaseReader(tmp_path, **kwargs, checkpoint=state) as restarted:
                assert list(restarted) == part[split:]
    assert joined == rows


def test_row_cursor_pins_policy_and_accepts_legacy_shard_cursor(tmp_path):
    rows = publish(tmp_path, 10)
    opts = {"rank": 1, "world_size": 2}
    for partition, other in [("rows", "shards"), ("shards", "rows")]:
        with ReleaseReader(tmp_path, **opts, partition=partition) as reader:
            next(reader)
            state = reader.state_dict()
        with pytest.raises(ValueError, match="checkpoint"):
            ReleaseReader(tmp_path, **opts, partition=other, checkpoint=state)
    pin = hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest()
    legacy = dict(version=1, manifest_sha256=pin, next_row=1, **opts)
    assert list(ReleaseReader(tmp_path, **opts, checkpoint=legacy)) == rows[7:]
    with pytest.raises(ValueError, match="partition"):
        ReleaseReader(tmp_path, partition="unknown")


def test_row_slice_verifies_outside_its_range(tmp_path):
    rows = publish(tmp_path, 9, shard_rows=9)
    file = tmp_path / (hashlib.sha256(b"".join(rows)).hexdigest() + ".jsonl")
    # Rank 1 owns the middle third. A damaged last row still invalidates its first read.
    file.write_bytes(b"".join(rows[:-1]) + rows[-1].replace(b"8", b"9"))
    with ReleaseReader(tmp_path, rank=1, world_size=3, partition="rows") as reader:
        with pytest.raises(ValueError, match="verification"):
            next(reader)
        assert reader.state_dict()["next_row"] == 0


def test_range_copy_across_arbitrary_read_boundaries():
    rows = [b"\n", "汉字\r\n".encode(), b"x" * 37 + b"\n", b"z\n"]
    data = b"".join(rows)
    for block_size in (1, 2, 7, 13, len(data)):
        for start in range(len(rows)):
            for stop in range(start + 1, len(rows) + 1):
                out = io.BytesIO()
                writer = release._RowSliceWriter(out, start, stop)
                for i in range(0, len(data), block_size):
                    writer.write(data[i : i + block_size])
                assert out.getvalue() == b"".join(rows[start:stop]) and writer.terminated
                writer.write(b"unterminated trailing fragment")
                assert not writer.terminated


def test_large_shared_shard_spools_only_unconsumed_rows(tmp_path, monkeypatch):
    rows = publish(tmp_path, 80, shard_rows=80)
    monkeypatch.setattr(release, "_SPOOL_LIMIT", 256)
    sizes = []
    real = release._read_shard

    def record(*args, copy, **kwargs):
        real(*args, copy=copy, **kwargs)
        sizes.append(copy.output.tell())

    monkeypatch.setattr(release, "_read_shard", record)
    opts = dict(partition="rows", rank=3, world_size=8)
    with ReleaseReader(tmp_path, **opts) as reader:
        assert list(islice(reader, 3)) == rows[30:33]
        checkpoint = reader.state_dict()
    with ReleaseReader(tmp_path, **opts, checkpoint=checkpoint) as resumed:
        assert list(resumed) == rows[33:40]
    assert sizes == [len(b"".join(rows[30:40])), len(b"".join(rows[33:40]))]
    shard = next(tmp_path.glob("*.jsonl"))
    shard.write_bytes(shard.read_bytes().replace(b'"id": 79', b'"id": 78'))
    with ReleaseReader(tmp_path, **opts, checkpoint=checkpoint) as resumed:
        with pytest.raises(ValueError, match="verification"):
            next(resumed)
        assert resumed.state_dict() == checkpoint


def test_snapshot_and_topology_are_pinned(tmp_path):
    rows = publish(tmp_path, 7)
    old = ReleaseReader(tmp_path, rank=0, world_size=2)
    state = old.state_dict()
    with pytest.raises(ValueError, match="checkpoint"):
        ReleaseReader(tmp_path, checkpoint=state)
    with pytest.raises(ValueError, match="checkpoint"):
        ReleaseReader(tmp_path, world_size=2, rank=1, checkpoint=state)
    publish(tmp_path, 7, version=1)
    with pytest.raises(ValueError, match="checkpoint"):
        ReleaseReader(tmp_path, rank=0, world_size=2, checkpoint=state)
    with pytest.raises(ValueError, match="snapshot"):
        ReleaseReader(tmp_path, manifest_sha256=old.manifest_sha256)
    assert list(old) == rows[:6]


def test_touched_shards_read_once_and_detect_corruption_before_yield(tmp_path, monkeypatch):
    rows = publish(tmp_path, 10)
    seen = []
    original = release._read_shard

    def observe(root, shard, **kwargs):
        seen.append(shard["path"])
        return original(root, shard, **kwargs)

    monkeypatch.setattr(release, "_read_shard", observe)
    reader = ReleaseReader(tmp_path, rank=1, world_size=2)
    assert list(reader) == rows[6:]
    assert len(set(seen)) == len(seen) == 2
    first = tmp_path / seen[0]
    data = first.read_bytes()
    first.write_bytes(data[:-2] + b"x\n")  # Damage the final row, even a request for the first must fail.
    reader = ReleaseReader(tmp_path, rank=1, world_size=2)
    with pytest.raises(ValueError, match="verification"):
        next(reader)
    assert reader.state_dict()["next_row"] == 0


def test_resume_skips_prior_shards_and_spills_large_shard(tmp_path):
    rows = [b'{"text":"' + b"x" * (1024 * 1024) + b'"}\n', b'{"id":2}\n']
    with ReleaseWriter(tmp_path, 1, {}) as out:
        for row in rows:
            out.write(row.decode())
    with ReleaseReader(tmp_path) as reader:
        assert next(reader) == rows[0]
        state = reader.state_dict()
    first = tmp_path / (hashlib.sha256(rows[0]).hexdigest() + ".jsonl")
    first.unlink()
    assert list(ReleaseReader(tmp_path, checkpoint=state)) == rows[1:]


@pytest.mark.parametrize(
    "key,value", [("version", True), ("rank", False), ("world_size", 0), ("next_row", -1), ("next_row", 9)]
)
def test_malformed_cursor_fails_before_opening_a_shard(tmp_path, key, value):
    publish(tmp_path, 2)
    state = ReleaseReader(tmp_path).state_dict()
    state[key] = value
    with pytest.raises(ValueError, match="checkpoint"):
        ReleaseReader(tmp_path, checkpoint=state)


def test_cli_checkpoints_after_output_and_rejects_changed_release(tmp_path):
    root, state = tmp_path / "release", tmp_path / "state.json"
    rows = publish(root, 6)
    cmd = [sys.executable, "-m", "curation_lab.cli", "read", "--release", str(root)]
    p = subprocess.run([*cmd, "--save-state", str(state), "--limit", "2"], check=True, capture_output=True)
    assert p.stdout == b"".join(rows[:2])
    saved = state.read_bytes()
    assert subprocess.check_output([*cmd, "--resume", str(state)]) == b"".join(rows[2:])
    publish(root, 5)
    p = subprocess.run([*cmd, "--resume", str(state), "--save-state", str(state)], capture_output=True)
    assert p.returncode == 2 and not p.stdout and state.read_bytes() == saved


def test_rank_can_resume_retained_manifest_after_two_publications(tmp_path):
    rows = publish(tmp_path, 9)
    path = tmp_path / "manifest.json"
    data = path.read_bytes()
    pin = hashlib.sha256(data).hexdigest()
    opts = {"world_size": 2, "rank": 0, "snapshot_sha256": pin}
    with ReleaseReader(tmp_path, **opts) as reader:
        assert next(reader) == rows[0]
        state = reader.state_dict()
    publish(tmp_path, 9, version=1)  # Same shard bytes, different provenance.
    second = hashlib.sha256(path.read_bytes()).hexdigest()
    publish(tmp_path, 5, version=2)
    assert (tmp_path / "snapshots" / f"{pin}.json").read_bytes() == data
    with ReleaseReader(tmp_path, checkpoint=state, **opts) as resumed:
        assert list(resumed) == rows[1:6]
    assert release.verify_release(tmp_path, snapshot_sha256=second)["rows"] == 9
    assert release.verify_release(tmp_path)["rows"] == 5
    with pytest.raises(ValueError, match="checkpoint"):
        ReleaseReader(tmp_path, rank=0, world_size=2, checkpoint=state, snapshot_sha256=second)


def test_retained_manifest_is_verified_before_yield(tmp_path):
    publish(tmp_path, 7)
    pin = hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest()
    publish(tmp_path, 2, version=1)
    saved = tmp_path / "snapshots" / f"{pin}.json"
    saved.write_bytes(saved.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256 verification"):
        ReleaseReader(tmp_path, snapshot_sha256=pin)
    saved.unlink()
    with pytest.raises(FileNotFoundError):
        release.verify_release(tmp_path, snapshot_sha256=pin)
    with pytest.raises(ValueError, match="invalid snapshot"):
        ReleaseReader(tmp_path, snapshot_sha256="../manifest")


@pytest.mark.parametrize("fail_at", ["archive", "pointer"])
def test_failed_rotation_preserves_current_and_retry_restores_history(tmp_path, monkeypatch, fail_at):
    publish(tmp_path, 8)
    current = tmp_path / "manifest.json"
    old = current.read_bytes()
    pin = hashlib.sha256(old).hexdigest()
    archive = tmp_path / "snapshots" / f"{pin}.json"
    fail_target = archive if fail_at == "archive" else current
    replace = release.os.replace

    def interrupt(src, dst):
        if dst == fail_target:
            raise OSError("publication interrupted")
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(release.os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            publish(tmp_path, 2)
    assert current.read_bytes() == old and not list((tmp_path / "snapshots").glob(".pending-*"))
    publish(tmp_path, 2)
    assert archive.read_bytes() == old
    assert release.verify_release(tmp_path, snapshot_sha256=pin)["rows"] == 8
    assert release.verify_release(tmp_path)["rows"] == 2


def test_trace_published_sample_across_repair_and_removal(tmp_path):
    from curation_lab.cli import main

    pins = []
    for version, rows in enumerate(
        [[{"id": "case", "text": "old"}], [{"id": "other"}, {"id": "case", "text": "fixed"}], [{"id": "other"}]]
    ):
        with ReleaseWriter(tmp_path, 1, {"version": version}) as writer:
            for row in rows:
                writer.write(json.dumps(row) + "\n")
        pins.append(hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest())
    report = trace_release_sample(tmp_path, "case", snapshots=pins)
    old, fixed, removed = report["history"]
    assert old["match"]["record"]["text"] == "old"
    assert fixed["match"]["record"]["text"] == "fixed"
    assert fixed["match"]["row"] == 1
    assert fixed["match"]["row_sha256"] != old["match"]["row_sha256"]
    assert removed["match"] is None
    assert [snap["provenance"]["version"] for snap in report["history"]] == [0, 1, 2]
    assert main(["trace", "--release", str(tmp_path), "--id", "case", "--snapshot-sha256", pins[1]]) == 0


def test_trace_verifies_shards_past_the_matching_row(tmp_path):
    rows = publish(tmp_path, 3, shard_rows=1)
    corrupted = tmp_path / (hashlib.sha256(rows[-1]).hexdigest() + ".jsonl")
    corrupted.write_bytes(b"corrupt\n")
    with pytest.raises(ValueError, match="verification"):
        trace_release_sample(tmp_path, 0)


def test_batch_trace_preserves_typed_query_order_and_reads_each_shard_once(tmp_path, monkeypatch, capsys):
    from curation_lab.cli import main

    for version in range(2):
        with ReleaseWriter(tmp_path, 2, {"version": version}) as writer:
            for key in (True, 1, "1", "other"):
                writer.write(json.dumps({"key": key, "revision": version}) + "\n")
        if version == 0:
            old = hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest()
    current = hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest()
    ids = ["1", "absent", 1]
    ids_file = tmp_path / "ids.json"
    ids_file.write_text(json.dumps(ids))
    expected = [trace_release_sample(tmp_path, key, id_key="key", snapshots=[old, current]) for key in ids]
    read = release._read_shard
    calls = []

    def counted_read(*args, **kwargs):
        calls.append(1)
        return read(*args, **kwargs)

    monkeypatch.setattr(release, "_read_shard", counted_read)
    args = [
        "trace",
        "--release",
        str(tmp_path),
        "--ids-file",
        str(ids_file),
        "--id-key",
        "key",
        "--snapshot-sha256",
        old,
        "--snapshot-sha256",
        current,
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == {"samples": expected}
    assert len(calls) == 4
    assert expected[1]["history"][0]["match"] is None
    assert expected[2]["history"][0]["match"]["row"] == 1


@pytest.mark.parametrize("ids", [[], [True], ["x", "x"], [""]])
def test_batch_trace_rejects_invalid_requests(tmp_path, ids):
    with pytest.raises(ValueError):
        trace_release_samples(tmp_path, ids)
