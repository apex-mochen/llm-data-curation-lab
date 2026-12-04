import json
from hashlib import sha256

import pytest

from curation_lab.ade_selection import SOURCE_REVISION, _summarize, stage, trace
from curation_lab.release import ReleaseWriter, verify_release


def _write(path, value):
    body = (json.dumps(value, indent=2) + "\n").encode()
    path.write_bytes(body)
    return sha256(body).hexdigest()


@pytest.fixture
def fixture(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    keys = [f"openthoughts-{i:04d}" for i in range(5)]
    pool = b"".join(json.dumps({"row": i}).encode() + b"\n" for i in range(5))
    (bundle / "pool.jsonl").write_bytes(pool)
    pool_sha = sha256(pool).hexdigest()
    meta = {
        "pool_sha256": pool_sha,
        "pool_rows": 5,
        "source_ordered_ordinals": [2, 5, 7, 8, 12],
        "source_shard_row_count": 20,
        "source_shard": "test.parquet",
        "source_shard_sha256": "a" * 64,
        "source_revision": SOURCE_REVISION,
    }
    rows = {
        key: {
            "input_tokens": length,
            "supervised_tokens": length - 60,
            "expected_cutoff": i == 0,
            "closed_thought": i != 0,
            "terminal_eos": i != 0,
            "native_row_sha256": sha256(key.encode()).hexdigest(),
        }
        for i, (key, length) in enumerate(zip(keys, [4096, 1024, 4000, 1120, 2048], strict=True))
    }
    rows_data = b"".join(json.dumps(dict(row, candidate_id=key)).encode() + b"\n" for key, row in rows.items())
    (bundle / "rows.jsonl").write_bytes(rows_data)
    rows_sha = sha256(rows_data).hexdigest()
    before, after = [keys[0], keys[1], keys[4]], [keys[2], keys[3], keys[4]]
    before_budget, after_budget = (_summarize([rows[k] for k in arm]) for arm in (before, after))
    selection = {
        "source_sha256": pool_sha,
        "row_receipts_sha256": rows_sha,
        "tokenizer_sha256": "b" * 64,
        "pool_native_sha256": "c" * 64,
        "seeds": {
            "13": {
                "baseline": before,
                "matched": after,
                "before": before_budget,
                "after": after_budget,
                "exchanges": [{"removed": before[:2], "added": after[:2]}],
            },
        },
    }
    native = {
        "source_sha256": pool_sha,
        "checked": {
            "13": {
                "baseline": {"totals": before_budget, "ordered_native_sha256": "d" * 64},
                "matched": {"totals": after_budget, "ordered_native_sha256": "e" * 64},
            }
        },
    }
    pins = {
        "ade_revision": "f" * 40,
        "pool.jsonl": pool_sha,
        "rows.jsonl": rows_sha,
        "input.json": _write(bundle / "input.json", meta),
        "matched.json": _write(bundle / "matched.json", selection),
        "native.json": _write(bundle / "native.json", native),
    }
    return bundle, pins, keys


def test_staged_comparison_preserves_lineage_and_surviving_positions(fixture, tmp_path):
    bundle, pins, keys = fixture
    bundle_sha = _write(bundle / "bundle.json", pins)
    output = tmp_path / "output"
    first = stage(bundle, output, bundle_sha256=bundle_sha)
    assert stage(bundle, tmp_path / "alternate", bundle_sha256=bundle_sha) == first
    report = trace(output, snapshot_sha256=first["snapshot_sha256"], seed="13", sample_ids=keys)
    assert report["counts"] == {"removed": 2, "added": 2, "unchanged": 1}
    assert report["moved"] == 0
    assert report["changes"][2]["after"]["record"]["shard_row"] == 7
    assert report["changes"][4]["before"]["row"] == 2
    assert not (output / "packs" / "manifest.json").exists()
    assert not (output / "comparisons" / "manifest.json").exists()
    with ReleaseWriter(output / "packs", 1, {"purpose": "current-version"}) as writer:
        writer.write('{"id":"active"}\n')
    active = (output / "packs" / "manifest.json").read_bytes()
    assert stage(bundle, output, bundle_sha256=bundle_sha) == first
    assert (output / "packs" / "manifest.json").read_bytes() == active
    assert trace(output, snapshot_sha256=first["snapshot_sha256"], seed="13", sample_ids=keys) == report
    for arm in first["seeds"][0]["arms"].values():
        verify_release(output / "packs", snapshot_sha256=arm["manifest_sha256"])


def test_rejects_stale_pool_and_undeclared_reordering(fixture, tmp_path):
    bundle, pins, _ = fixture
    bundle_sha = _write(bundle / "bundle.json", pins)
    path = bundle / "pool.jsonl"
    original = path.read_bytes()
    path.write_bytes(original.replace(b"0", b"1", 1))
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="pool content"):
        stage(bundle, output, bundle_sha256=bundle_sha)
    assert not output.exists()
    path.write_bytes(original)

    selection = json.loads((bundle / "matched.json").read_bytes())
    matched = selection["seeds"]["13"]["matched"]
    matched[0], matched[-1] = matched[-1], matched[0]
    pins["matched.json"] = _write(bundle / "matched.json", selection)
    bundle_sha = _write(bundle / "bundle.json", pins)
    with pytest.raises(ValueError, match="position outside"):
        stage(bundle, output, bundle_sha256=bundle_sha)
    assert not output.exists()
