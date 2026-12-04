"""Replay source drill-down for the published OpenThoughts comparison and repair."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from curation_lab.ade_selection import trace
from curation_lab.release import ReleaseReader


def _read_json(path):
    return json.loads(path.read_bytes())


def _pack_ids(root, digest):
    with ReleaseReader(root / "packs", snapshot_sha256=digest) as pack:
        return [row["id"] for row in map(json.loads, pack)]


def _hash_pool_rows(path, rows, expected_digest):
    digest = sha256()
    verified = set()
    with path.open("rb") as stream:
        for offset, line in enumerate(stream):
            digest.update(line)
            if offset in rows:
                if rows[offset] != sha256(line).hexdigest():
                    raise ValueError(f"source does not reproduce frozen pool row {offset}")
                verified.add(offset)
    if digest.hexdigest() != expected_digest or verified != rows.keys():
        raise ValueError("wrong or incomplete fixed pool")


def replay(releases, source_shard, pool, pool_meta, results):
    meta = _read_json(pool_meta)
    source_map = meta["source_ordered_ordinals"]
    cases = []
    all_rows = {}
    repairs = (
        ("selection", _read_json(results / "ade-selection-lineage.json")),
        ("syntax_repair", _read_json(results / "ade-syntax-repair.json")),
    )
    for name, receipt in repairs:
        seed_cases = receipt["seeds"]
        if isinstance(seed_cases, dict):
            seed_cases = [{"id": seed, "arms": row["arms"]} for seed, row in seed_cases.items()]
        for seed_case in seed_cases:
            seed = seed_case["id"]
            manifests = {arm: record["manifest_sha256"] for arm, record in seed_case["arms"].items()}
            before = _pack_ids(releases, manifests["baseline"])
            after = _pack_ids(releases, manifests["matched"])
            ids = list(dict.fromkeys([*before, *after]))

            start = perf_counter()
            result = trace(
                releases, snapshot_sha256=receipt["snapshot_sha256"], seed=seed, sample_ids=ids,
                source_shard=source_shard,
            )
            seconds = perf_counter() - start
            assert result["verified_source"]["pool_sha256"] == meta["pool_sha256"]
            assert result["verified_source"]["source_shard_sha256"] == meta["source_shard_sha256"]
            legacy = trace(releases, snapshot_sha256=receipt["snapshot_sha256"], seed=seed, sample_ids=ids)
            checked = 0
            group_fingerprint = sha256()
            for change in result["changes"]:
                record = (change["before"] or change["after"])["record"]
                evidence = change.pop("source")
                raw, normalized = evidence["raw"], evidence["pool"]
                pool_offset = record["pool_row"]
                assert source_map[pool_offset] == record["shard_row"]
                encoded = (json.dumps(normalized, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                normalized_hash = sha256(encoded).hexdigest()
                assert normalized_hash == record["pool_record_sha256"]
                assert all_rows.setdefault(pool_offset, normalized_hash) == normalized_hash
                group_fingerprint.update(json.dumps(raw, ensure_ascii=False, sort_keys=True).encode() + b"\n")
                checked += int(change["before"] is not None) + int(change["after"] is not None)
            del result["verified_source"]
            assert result == legacy
            changed = 2 if name == "syntax_repair" else 12
            assert result["counts"] == {"added": changed, "removed": changed, "unchanged": 384 - changed}
            assert result["moved"] == 0 and checked == 768
            cases.append({
                "comparison": name, "seed": seed, "snapshot_sha256": receipt["snapshot_sha256"],
                "manifests": manifests, "counts": result["counts"], "positions_verified": checked,
                "source_rows": len(ids), "ordered_raw_rows_sha256": group_fingerprint.hexdigest(),
                "seconds_with_source": seconds,
            })

    _hash_pool_rows(pool, all_rows, meta["pool_sha256"])
    return {
        "source_shard_sha256": meta["source_shard_sha256"], "pool_sha256": meta["pool_sha256"],
        "unique_source_rows_verified": len(all_rows),
        "positions_verified": sum(case["positions_verified"] for case in cases),
        "comparisons": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("releases", "source_shard", "pool", "pool_meta"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(json.dumps(replay(args.releases, args.source_shard, args.pool, args.pool_meta, args.results), indent=2))
