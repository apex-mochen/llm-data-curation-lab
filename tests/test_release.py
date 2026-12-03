import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from curation_lab.cli import main
from curation_lab.release import ReleaseWriter, verify_release


def invoke(source, destination, *args):
    return main(["run", "--input", str(source), "--output", str(destination), "--min-chars", "1", *args])


def test_conditional_activation_accepts_only_one_concurrent_writer(tmp_path):
    with ReleaseWriter(tmp_path, 1, {}) as initial:
        initial.write('{"id":0}\n')
    ready = Barrier(2, timeout=5)

    def publish(index):
        try:
            with ReleaseWriter(tmp_path, 1, {}, allowed_current_sha256s=(initial.manifest_sha256,)) as writer:
                writer.write(json.dumps({"id": index}) + "\n")
                ready.wait()
        except ValueError as error:
            assert "current release changed" in str(error)
            return None
        return writer.manifest_sha256

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(publish, (1, 2)))
    (winner,) = [digest for digest in results if digest is not None]
    assert hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest() == winner
    assert verify_release(tmp_path, snapshot_sha256=initial.manifest_sha256)["rows"] == 1


def test_shards_match_plain_pipeline_and_track_reference(tmp_path):
    source, reference = tmp_path / "in", tmp_path / "ref"
    old, release = tmp_path / "old", tmp_path / "release"
    values = ["a long train sentence", "a long train sentence", "evaluation data", "保留该文档"]
    source.write_text("".join(json.dumps({"id": i, "text": t}) + "\n" for i, t in enumerate(values)))
    reference.write_text('{"text":"evaluation data"}\n')
    flags = ["--no-near-dedup", "--eval", str(reference), "--decontam-ngram", "1"]
    invoke(source, old, *flags)
    invoke(source, release, *flags, "--shard-rows", "1")
    assert main(["verify", "--release", str(release)]) == 0
    manifest = json.loads((release / "manifest.json").read_text())
    gathered = b"".join((release / shard["path"]).read_bytes() for shard in manifest["shards"])
    assert gathered == old.read_text(encoding="utf-8").encode("utf-8")
    assert [json.loads(line)["id"] for line in gathered.splitlines()] == [0, 3]
    for name, path in (("consumed_input_utf8_sha256", source), ("eval_utf8_sha256", reference)):
        assert manifest["provenance"][name] == hashlib.sha256(path.read_text().encode()).hexdigest()


def test_failure_then_retry_keeps_snapshot_and_repairs_corruption(tmp_path, monkeypatch):
    source, release = tmp_path / "in", tmp_path / "out"
    source.write_text('{"text":"retained sample"}\n')
    args = ("--no-near-dedup", "--shard-rows", "1")
    invoke(source, release, *args)
    old = (release / "manifest.json").read_bytes()
    source.write_text('{"text":"new first sample"}\n{"text":"new second sample"}\n')
    finish = ReleaseWriter._finish_shard

    def interrupt(self):
        finish(self)
        raise OSError("simulated interruption")

    with monkeypatch.context() as patch:
        patch.setattr(ReleaseWriter, "_finish_shard", interrupt)
        with pytest.raises(OSError, match="interruption"):
            invoke(source, release, *args)
    assert (release / "manifest.json").read_bytes() == old
    assert verify_release(release)["rows"] == 1
    invoke(source, release, *args)
    manifest = (release / "manifest.json").read_bytes()
    shard = release / json.loads(manifest)["shards"][0]["path"]
    shard.write_bytes(b"X" + shard.read_bytes()[1:])
    with pytest.raises(ValueError, match="shard verification"):
        verify_release(release)
    invoke(source, release, *args)
    assert verify_release(release)["rows"] == 2
    assert (release / "manifest.json").read_bytes() == manifest


def test_empty_shards_limits_and_reordered_manifest(tmp_path):
    source, output = tmp_path / "source", tmp_path / "result"
    source.write_text("")
    flags = ("--shard-rows", "1", "--no-near-dedup")
    invoke(source, output, *flags)
    assert verify_release(output)["shards"] == 0
    source.write_text('{"text":"one"}\n{"text":"two"}\n{"text":"three"}\n')
    invoke(source, output, *flags, "--limit", "2")
    path = output / "manifest.json"
    receipt = json.loads(path.read_text())
    assert (
        receipt["provenance"]["consumed_input_utf8_sha256"]
        == hashlib.sha256(b'{"text":"one"}\n{"text":"two"}\n').hexdigest()
    )
    receipt["shards"].reverse()
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="ordered corpus digest"):
        verify_release(output)
    receipt["shards"][0]["path"] = "../outside"
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="shard path"):
        verify_release(output)


def test_near_dedup_state_spans_training_shards(tmp_path):
    source, output = tmp_path / "in", tmp_path / "release"
    base = " ".join(f"token{i}alpha" for i in range(100))
    near = "changed " + base.partition(" ")[2]
    texts = [base, " ".join(f"delta{i}" for i in range(100)), near]
    source.write_text("".join(json.dumps({"id": i, "text": t}) + "\n" for i, t in enumerate(texts)))
    for algo in ("minhash", "simhash"):
        invoke(source, output, "--near-algo", algo, "--simhash-hamming", "8", "--shard-rows", "1")
        manifest = json.loads((output / "manifest.json").read_bytes())
        assert [json.loads((output / s["path"]).read_bytes())["id"] for s in manifest["shards"]] == [0, 1]
        assert verify_release(output)["rows"] == 2


def test_overlapping_publishers_only_expose_complete_releases(tmp_path):
    both_open = Barrier(2)

    def publish(value):
        with ReleaseWriter(tmp_path, 1, {}) as writer:
            writer.write('{"id":"shared"}\n')
            both_open.wait(timeout=10)
            writer.write(json.dumps({"id": value}) + "\n")

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(publish, ["a", "b"]))
    assert verify_release(tmp_path)["rows"] == 2
    manifest = json.loads((tmp_path / "manifest.json").read_bytes())
    ids = [json.loads((tmp_path / shard["path"]).read_bytes())["id"] for shard in manifest["shards"]]
    assert ids in (["shared", "a"], ["shared", "b"])
    [retained] = (tmp_path / "snapshots").glob("*.json")
    assert verify_release(tmp_path, snapshot_sha256=retained.stem)["rows"] == 2
    previous = json.loads(retained.read_bytes())
    old_last = json.loads((tmp_path / previous["shards"][-1]["path"]).read_bytes())["id"]
    assert {ids[-1], old_last} == {"a", "b"}
