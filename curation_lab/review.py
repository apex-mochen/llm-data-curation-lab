"""Deliver an explained, stable-ID review queue using the versioned release format."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .release import ReleaseReader, ReleaseWriter, _load_manifest

PURPOSE = "data-juicer-human-review-v1"
REASONS = "selection_reasons"
VERDICTS = ("same_problem", "same_template", "different", "unsure")


def _file_digest(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    stream.seek(0)
    return digest.hexdigest()


def _line(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"


def publish_review_queue(
    queue,
    scored_manifest,
    release,
    *,
    shard_rows=128,
    id_key="id",
    expected_queue_sha256=None,
    expected_scored_manifest_sha256=None,
):
    """Publish a finite JSON-compatible Parquet review queue after verifying its cited source rows."""
    import pyarrow.parquet as pq

    manifest_path = Path(scored_manifest)
    manifest_bytes = manifest_path.read_bytes()
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    if expected_scored_manifest_sha256 is not None and manifest_digest != expected_scored_manifest_sha256:
        raise ValueError("scored manifest differs from the supplied upstream SHA-256")
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict) or manifest.get("version") != 1 or not isinstance(manifest.get("shards"), list):
        raise ValueError("expected a Data-Juicer v1 scored-shard manifest")
    shards = manifest["shards"]
    with Path(queue).open("rb") as stream:
        queue_sha = _file_digest(stream)
        if expected_queue_sha256 is not None and queue_sha != expected_queue_sha256:
            raise ValueError("queue differs from the supplied upstream SHA-256")
        table = pq.ParquetFile(stream).read()
    if len(set(table.column_names)) != len(table.column_names) or not {id_key, REASONS}.issubset(table.column_names):
        raise ValueError("expected an explained queue with an unambiguous stable ID column")
    rows = table.to_pylist()
    payload_columns = [name for name in table.column_names if name != REASONS]
    citations = defaultdict(lambda: defaultdict(list))
    identities = set()
    for ordinal, row in enumerate(rows):
        identity = row[id_key]
        if type(identity) not in (str, int) or identity in identities:
            raise ValueError(f"missing or duplicate stable ID at ordinal {ordinal}")
        identities.add(identity)
        if not isinstance(row[REASONS], list) or not row[REASONS]:
            raise ValueError(f"missing selection reasons at ordinal {ordinal}")
        awards = set()
        for reason in row[REASONS]:
            if not isinstance(reason, dict) or not {"kind", "name", "shard", "row_group", "row"}.issubset(reason):
                raise ValueError(f"invalid selection reason at ordinal {ordinal}")
            coords = [reason.get(key) for key in ("shard", "row_group", "row")]
            kind, name = reason.get("kind"), reason.get("name")
            valid_name = name is None if kind == "global" else isinstance(name, str) and bool(name)
            if kind not in ("suite", "group", "global") or not valid_name:
                raise ValueError(f"invalid reason kind or name at ordinal {ordinal}")
            if (kind, name) in awards or (kind == "global" and len(row[REASONS]) != 1):
                raise ValueError(f"duplicate or ambiguous selection reason at ordinal {ordinal}")
            awards.add((kind, name))
            if any(type(value) is not int or value < 0 for value in coords) or coords[0] >= len(shards):
                raise ValueError(f"invalid source coordinates at ordinal {ordinal}")
            shard, group, offset = coords
            citations[shard][group].append((offset, ordinal, kind, name))

    matched = set()
    for shard, entry in enumerate(shards):
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError(f"invalid scored shard {shard}")
        with (manifest_path.parent / entry["path"]).open("rb") as stream:
            if _file_digest(stream) != entry.get("sha256"):
                raise ValueError(f"scored shard {shard} failed its manifest digest")
            source = pq.ParquetFile(stream)
            if source.metadata.num_rows != entry.get("rows"):
                raise ValueError(f"scored shard {shard} has an unexpected row count")
            for group, references in citations[shard].items():
                if group >= source.num_row_groups:
                    raise ValueError(f"missing row group {group} in scored shard {shard}")
                # Read a referenced group once, materializing only cited rows as Python objects.
                block = source.read_row_group(group, columns=payload_columns)
                offsets = [item[0] for item in references]
                if max(offsets) >= len(block):
                    raise ValueError(f"source row offset exceeds scored shard {shard} group {group}")
                for (_, ordinal, kind, name), source_row in zip(references, block.take(offsets).to_pylist()):
                    row = rows[ordinal]
                    if source_row.get(id_key) != row[id_key]:
                        raise ValueError(f"selection reason cites another ID at ordinal {ordinal}")
                    stats = source_row.get("__dj__stats__")
                    if (
                        kind == "suite"
                        and isinstance(stats, dict)
                        and isinstance(stats.get("contamination_breakdown"), dict)
                    ):
                        suites = stats["contamination_breakdown"].get("suites")
                        if not isinstance(suites, dict) or name not in suites or suites[name] is None:
                            raise ValueError(f"selection reason names a missing suite at ordinal {ordinal}")
                    original = {key: source_row.get(key) for key in payload_columns}
                    exported = {key: row[key] for key in payload_columns}
                    if _line(original) == _line(exported):
                        matched.add(ordinal)
    if len(matched) != len(rows):
        raise ValueError("selected payload differs from every cited occurrence of its ID")
    provenance = {
        "purpose": PURPOSE,
        "id_key": id_key,
        "queue_sha256": queue_sha,
        "scored_manifest_sha256": manifest_digest,
        "scored_shards": [{"sha256": entry["sha256"], "rows": entry["rows"]} for entry in shards],
    }
    with ReleaseWriter(release, shard_rows, provenance) as writer:
        for ordinal, row in enumerate(rows):
            writer.write(_line({"ordinal": ordinal, "record": row}))
    return {"rows": len(rows), "snapshot_sha256": writer.manifest_sha256}


def restore_review_order(release, deliveries, *, snapshot_sha256, purpose=PURPOSE):
    """Collect verified JSONL bytes in review order, accepting exact at-least-once redeliveries.

    The release manifest bounds the collector to one record per review slot. The
    ordered corpus digest detects lost, corrupted or cross-snapshot payloads.
    """
    if not snapshot_sha256:
        raise ValueError("an exact review snapshot is required")
    manifest, _ = _load_manifest(Path(release), snapshot_sha256)
    if not isinstance(manifest.get("provenance"), dict) or manifest["provenance"].get("purpose") != purpose:
        raise ValueError("expected a human-review release")
    slots = [None] * manifest["rows"]
    for line in deliveries:
        if not isinstance(line, bytes):
            raise ValueError("review deliveries must contain exact JSONL bytes")
        envelope = json.loads(line)
        ordinal = envelope.get("ordinal") if isinstance(envelope, dict) else None
        if type(ordinal) is not int or not 0 <= ordinal < len(slots):
            raise ValueError("invalid review ordinal")
        if slots[ordinal] is not None and slots[ordinal] != line:
            raise ValueError(f"conflicting deliveries at ordinal {ordinal}")
        slots[ordinal] = line
    ordered = hashlib.sha256()
    for ordinal, line in enumerate(slots):
        if line is None:
            raise ValueError(f"missing review ordinal {ordinal}")
        ordered.update(line)
    if ordered.hexdigest() != manifest["sha256"]:
        raise ValueError("review delivery differs from the pinned snapshot")
    return slots


def reconcile_review_decisions(release, decisions, *, snapshot_sha256):
    """Join retryable human verdicts to a verified, immutable assignment snapshot."""
    return _reconcile_review_decisions(
        release, decisions, snapshot_sha256=snapshot_sha256, purpose=PURPOSE, valid_verdicts=VERDICTS
    )


def _reconcile_review_decisions(release, decisions, *, snapshot_sha256, purpose, valid_verdicts):
    with ReleaseReader(release, snapshot_sha256=snapshot_sha256) as reader:
        assignments = restore_review_order(release, reader, snapshot_sha256=snapshot_sha256, purpose=purpose)
    digests = [hashlib.sha256(assignment).hexdigest() for assignment in assignments]
    verdicts = {}
    for decision in decisions:
        if not isinstance(decision, dict) or decision.get("snapshot_sha256") != snapshot_sha256:
            raise ValueError("decision is for a different review snapshot")
        ordinal = decision.get("ordinal")
        if type(ordinal) is not int or not 0 <= ordinal < len(assignments):
            raise ValueError("invalid decision ordinal")
        if decision.get("assignment_sha256") != digests[ordinal]:
            raise ValueError(f"decision cites a different assignment at ordinal {ordinal}")
        verdict = decision.get("verdict")
        if verdict not in valid_verdicts:
            raise ValueError(f"invalid verdict at ordinal {ordinal}")
        if ordinal in verdicts and verdicts[ordinal] != verdict:
            raise ValueError(f"conflicting verdicts at ordinal {ordinal}")
        verdicts[ordinal] = verdict

    counts = dict.fromkeys((*valid_verdicts, "pending"), 0)
    ordered = []
    for ordinal, digest in enumerate(digests):
        verdict = verdicts.get(ordinal)
        counts[verdict or "pending"] += 1
        ordered.append(
            {
                "ordinal": ordinal,
                "assignment_sha256": digest,
                "verdict": verdict,
            }
        )
    return {"snapshot_sha256": snapshot_sha256, "counts": counts, "decisions": ordered}
