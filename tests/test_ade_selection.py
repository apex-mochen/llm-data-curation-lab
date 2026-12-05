import json
from hashlib import sha256
import sys

import pytest

from curation_lab import openthoughts_source
from curation_lab.ade_selection import SOURCE_REVISION, _summarize, main, stage, trace, trace_many
from curation_lab.release import ReleaseWriter, verify_release


def _write(path, value):
    body = (json.dumps(value, indent=2) + "\n").encode()
    path.write_bytes(body)
    return sha256(body).hexdigest()


@pytest.fixture
def fixture(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    keys = [f"openthoughts-{i:04d}" for i in range(7)]
    pool = b"".join(json.dumps({"row": i}).encode() + b"\n" for i in range(len(keys)))
    (bundle / "pool.jsonl").write_bytes(pool)
    pool_sha = sha256(pool).hexdigest()
    meta = {
        "pool_sha256": pool_sha,
        "pool_rows": len(keys),
        "source_ordered_ordinals": [2, 5, 7, 8, 12, 13, 14],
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
        for i, (key, length) in enumerate(zip(keys, [4096, 1024, 4000, 1120, 2048, 4016, 1104], strict=True))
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
                "matched": {"totals": after_budget, "ordered_native_sha256": "e" * 64, "data_sha256": "a" * 64},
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
    keys = keys[:5]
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


def test_trace_verifies_source_and_rebuilds_pool_records(fixture, tmp_path, monkeypatch, capsys):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    bundle, pins, keys = fixture
    meta = json.loads((bundle / "input.json").read_bytes())
    records = [
        {"system": "Solve the problem.", "conversations": [
            {"from": "user", "value": f"What is {i} + 1?"},
            {"from": "assistant", "value": f" <|begin_of_thought|>add one<|end_of_thought|>{i + 1}\n"},
        ]}
        for i in range(meta["source_shard_row_count"])
    ]
    shard = tmp_path / "source.parquet"
    parquet.write_table(arrow.Table.from_pylist(records), shard, row_group_size=3)
    meta["source_shard_sha256"] = sha256(shard.read_bytes()).hexdigest()
    pool_records = [
        {"conversations": [records[i]["conversations"][0],
                           {"from": "assistant", "value": f"<think>add one</think>{i + 1}"}]}
        for i in meta["source_ordered_ordinals"]
    ]
    pool_bytes = b"".join((json.dumps(record, separators=(",", ":")) + "\n").encode() for record in pool_records)
    (bundle / "pool.jsonl").write_bytes(pool_bytes)
    pool_sha = sha256(pool_bytes).hexdigest()
    pins["pool.jsonl"] = meta["pool_sha256"] = pool_sha
    pins["input.json"] = _write(bundle / "input.json", meta)
    for name in ("matched.json", "native.json"):
        receipt = json.loads((bundle / name).read_bytes())
        receipt["source_sha256"] = pool_sha
        pins[name] = _write(bundle / name, receipt)

    output = tmp_path / "releases"
    staged = stage(bundle, output, bundle_sha256=_write(bundle / "bundle.json", pins))
    sample_ids = [keys[2], "absent", keys[0], keys[4]]
    options = {"snapshot_sha256": staged["snapshot_sha256"], "seed": "13", "sample_ids": sample_ids}
    result = trace(output, **options, source_shard=shard)
    assert [change["id"] for change in result["changes"]] == sample_ids
    assert [change["source"] for change in result["changes"]] == [
        {"raw": records[7], "pool": pool_records[2]}, None,
        {"raw": records[2], "pool": pool_records[0]}, {"raw": records[12], "pool": pool_records[4]},
    ]
    assert result.pop("verified_source")["source_shard_sha256"] == meta["source_shard_sha256"]
    for change in result["changes"]:
        del change["source"]
    assert result == trace(output, **options)

    requests = [options, {**options, "sample_ids": [keys[4], keys[1], keys[2]]}]
    expected = [trace(output, **item, source_shard=shard) for item in requests]
    read_source_rows = openthoughts_source._read_source_rows
    reads = []

    def record_read(path, digest, ordinals):
        reads.append((path, digest, ordinals))
        return read_source_rows(path, digest, ordinals)

    monkeypatch.setattr(openthoughts_source, "_read_source_rows", record_read)
    batch = trace_many(output, requests, source_shard=shard)
    assert [report["trace"] for report in batch["reports"]] == expected
    assert [report["snapshot_sha256"] for report in batch["reports"]] == [staged["snapshot_sha256"]] * 2
    assert reads == [(shard, meta["source_shard_sha256"], {2, 5, 7, 12})]

    original_shard_sha = meta["source_shard_sha256"]
    meta["source_shard_sha256"] = "0" * 64
    pins["input.json"] = _write(bundle / "input.json", meta)
    other_shard = stage(bundle, output, bundle_sha256=_write(bundle / "bundle.json", pins))
    with pytest.raises(ValueError, match="same OpenThoughts source and pool"):
        trace_many(output, [options, {**options, "snapshot_sha256": other_shard["snapshot_sha256"]}], source_shard=shard)
    assert len(reads) == 1

    meta["source_shard_sha256"] = original_shard_sha
    meta["source_ordered_ordinals"][2] = 6
    pins["input.json"] = _write(bundle / "input.json", meta)
    wrong_pointer = stage(bundle, output, bundle_sha256=_write(bundle / "bundle.json", pins))
    with pytest.raises(ValueError, match="does not reproduce the pool record"):
        trace(output, **{**options, "snapshot_sha256": wrong_pointer["snapshot_sha256"]}, source_shard=shard)
    with pytest.raises(ValueError, match="does not reproduce the pool record"):
        trace_many(output, [options, {**options, "snapshot_sha256": wrong_pointer["snapshot_sha256"]}], source_shard=shard)
    request_file = tmp_path / "requests.json"
    _write(request_file, requests)
    monkeypatch.setattr(sys, "argv", [
        "ade_selection", "trace-many", str(output), str(request_file), "--source-shard", str(shard),
    ])
    main()
    assert capsys.readouterr().out == json.dumps(batch, indent=2) + "\n"

    with shard.open("ab") as stream:
        stream.write(b"wrong version")
    with pytest.raises(ValueError, match="source Parquet shard SHA-256"):
        trace(output, **options, source_shard=shard)
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "source Parquet shard SHA-256" in captured.err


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


def test_syntax_repair_reuses_verified_parent_and_rejects_a_different_handoff(fixture, tmp_path):
    bundle, pins, keys = fixture
    output = tmp_path / "output"
    initial = stage(bundle, output, bundle_sha256=_write(bundle / "bundle.json", pins))
    parent = initial["seeds"][0]["arms"]["matched"]
    selection = json.loads((bundle / "matched.json").read_bytes())
    case = selection["seeds"]["13"]
    exchange = {"removed": [keys[2], keys[3]], "added": keys[5:]}
    case.update(
        baseline=case["matched"],
        matched=[*exchange["added"], keys[4]],
        before=case["after"],
        exchanges=[exchange],
    )
    native = json.loads((bundle / "native.json").read_bytes())
    old_status = {"syntax_error": 1, "syntax_ok": 2}
    new_status = {"syntax_ok": 3}
    previous = {**native["checked"]["13"]["matched"], "python_labels": old_status}
    native["checked"]["13"] = {
        "baseline": previous,
        "matched": {**previous, "ordered_native_sha256": "1" * 64, "python_labels": new_status},
    }
    audit = {"seeds": {"13": {"exchange": exchange, "matched": old_status, "syntax_repair": new_status}}}
    pins.update(
        parent_comparison_sha256=initial["snapshot_sha256"],
        **{
            "matched.json": _write(bundle / "matched.json", selection),
            "native.json": _write(bundle / "native.json", native),
            "syntax-audit.json": _write(bundle / "syntax-audit.json", audit),
        },
    )
    repaired = stage(bundle, output, bundle_sha256=_write(bundle / "bundle.json", pins))
    assert repaired["seeds"][0]["arms"]["baseline"]["manifest_sha256"] == parent["manifest_sha256"]
    assert trace(output, snapshot_sha256=repaired["snapshot_sha256"], seed="13")["counts"] == {
        "removed": 2,
        "added": 2,
    }
    wrong_native = {**previous, "data_sha256": "2" * 64}
    native["checked"]["13"]["baseline"] = wrong_native
    pins["native.json"] = _write(bundle / "native.json", native)
    with pytest.raises(ValueError, match="prior native pack"):
        stage(bundle, output, bundle_sha256=_write(bundle / "bundle.json", pins))
