"""Resolve OpenThoughts records from the shard pinned by an ADE comparison."""

from hashlib import sha256
import json
import os
from pathlib import Path


SOURCE_FIELDS = ("source_revision", "source_shard", "source_shard_sha256", "pool_sha256")


def _normalize_pool_record(raw):
    # Match the OpenThoughts ShareGPT conversion used when staging this pool.
    markers = (
        ("<|begin_of_thought|>", "<think>"),
        ("<|end_of_thought|>", "</think>"),
        ("<|begin_of_solution|>", ""),
        ("<|end_of_solution|>", ""),
    )
    messages = []
    for message in raw["conversations"]:
        role = str(message.get("from", ""))
        content = "" if message.get("value") is None else str(message["value"])
        if role == "assistant":
            for old, new in markers:
                content = content.replace(old, new)
            content = content.strip()
        messages.append({"from": role, "value": content})
    return {"conversations": messages}


def _read_source_rows(path, expected_sha256, ordinals):
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ValueError("source shard tracing requires curation-lab[review]") from error

    rows = {}
    with Path(path).open("rb") as stream:
        start = os.fstat(stream.fileno())
        digest = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != expected_sha256:
            raise ValueError("source Parquet shard SHA-256 does not match the comparison")
        stream.seek(0)
        parquet = pq.ParquetFile(stream)
        if any(type(ordinal) is not int or not 0 <= ordinal < parquet.metadata.num_rows for ordinal in ordinals):
            raise ValueError("comparison contains a source row outside the Parquet shard")
        wanted = iter(sorted(ordinals))
        target = next(wanted, None)
        offset = 0
        for group in range(parquet.num_row_groups):
            if target is None:
                break
            end = offset + parquet.metadata.row_group(group).num_rows
            if target < end:
                batch_start = offset
                for batch in parquet.iter_batches(
                    batch_size=128, row_groups=[group], columns=["system", "conversations"]
                ):
                    batch_end = batch_start + batch.num_rows
                    while target is not None and target < batch_end:
                        rows[target] = batch.slice(target - batch_start, 1).to_pylist()[0]
                        target = next(wanted, None)
                    if target is None or target >= end:
                        break
                    batch_start = batch_end
            offset = end
        finish = os.fstat(stream.fileno())
        if (start.st_size, start.st_mtime_ns, start.st_ctime_ns) != (
            finish.st_size, finish.st_mtime_ns, finish.st_ctime_ns
        ):
            raise ValueError("source Parquet shard changed during tracing")
    if rows.keys() != ordinals:
        raise ValueError("failed to read the requested source Parquet rows")
    return rows


def _source_locators(result):
    before = result["before"]["provenance"]
    after = result["after"]["provenance"]
    source = {field: before[field] for field in SOURCE_FIELDS}
    if any(after[field] != value for field, value in source.items()):
        raise ValueError("the two training packs refer to different OpenThoughts sources")

    locators = {}
    for change in result["changes"]:
        matches = [match["record"] for match in (change["before"], change["after"]) if match is not None]
        pointers = {(record["pool_row"], record["shard_row"], record["pool_record_sha256"]) for record in matches}
        if len(pointers) > 1:
            raise ValueError(f"conflicting source pointers for {change['id']}")
        if pointers:
            _, shard_row, pool_digest = pointers.pop()
            locators[change["id"]] = shard_row, pool_digest
    return source, locators


def attach_source_rows_many(results, source_shard):
    """Verify one shared Parquet shard and attach source records to each trace."""
    sources_and_locators = [_source_locators(result) for result in results]
    if not sources_and_locators:
        raise ValueError("at least one OpenThoughts comparison is required")
    shared_source = sources_and_locators[0][0]
    if any(source != shared_source for source, _ in sources_and_locators):
        raise ValueError("batch comparisons must refer to the same OpenThoughts source and pool")

    ordinals = {ordinal for _, locators in sources_and_locators for ordinal, _ in locators.values()}
    raw_rows = _read_source_rows(source_shard, shared_source["source_shard_sha256"], ordinals)
    evidence = {}
    for ordinal, raw in raw_rows.items():
        pool = _normalize_pool_record(raw)
        payload = (json.dumps(pool, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        evidence[ordinal] = sha256(payload).hexdigest(), {"raw": raw, "pool": pool}

    for _, locators in sources_and_locators:
        for candidate, (ordinal, pool_digest) in locators.items():
            if evidence[ordinal][0] != pool_digest:
                raise ValueError(f"source Parquet row does not reproduce the pool record for {candidate}")

    for result, (_, locators) in zip(results, sources_and_locators, strict=True):
        for change in result["changes"]:
            locator = locators.get(change["id"])
            change["source"] = evidence[locator[0]][1] if locator is not None else None
        result["verified_source"] = shared_source.copy()
    return results


def attach_source_rows(result, source_shard):
    """Join historical sample matches to verified raw and normalized records."""
    return attach_source_rows_many([result], source_shard)[0]
