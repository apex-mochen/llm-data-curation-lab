"""Publish a frozen ADE selection comparison and trace its source rows."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import re
import sys

from .openthoughts_source import attach_source_rows, attach_source_rows_many
from .release import ReleaseReader, ReleaseWriter
from .release_diff import compare_release_samples


FORMAT = "curation-ade-selection-v1"
SOURCE_REVISION = "bd093c3994fd54d2390985b66988ddf282a55eb6"
FIXED_FIELDS = ("examples", "input_tokens", "supervised_tokens", "per_example_pad_to_8_tokens", "length_buckets")
MARKER_FIELDS = ("expected_cutoff", "closed_thought", "terminal_eos")


def _digest(raw):
    return sha256(raw).hexdigest()


def _read(path, expected):
    raw = path.read_bytes()
    if _digest(raw) != expected:
        raise ValueError(f"{path.name} SHA-256 does not match the frozen bundle")
    return raw


def _pool_sources(path, meta, expected, wanted):
    ordinals = meta["source_ordered_ordinals"]
    if (
        meta["source_revision"] != SOURCE_REVISION
        or meta["pool_sha256"] != expected
        or meta["pool_rows"] != len(ordinals)
        or any(type(ordinal) is not int for ordinal in ordinals)
        or sorted(set(ordinals)) != ordinals
        or not ordinals
        or not 0 <= ordinals[0] <= ordinals[-1] < meta["source_shard_row_count"]
    ):
        raise ValueError("invalid OpenThoughts pool source map")
    digest = sha256()
    sources = {}
    with path.open("rb") as stream:
        for ordinal, (line, source_ordinal) in enumerate(zip(stream, ordinals, strict=True)):
            digest.update(line)
            candidate = f"openthoughts-{ordinal:04d}"
            if candidate in wanted:
                sources[candidate] = {
                    "pool_row": ordinal,
                    "shard_row": source_ordinal,
                    "pool_record_sha256": _digest(line),
                }
    if digest.hexdigest() != expected or sources.keys() != wanted:
        raise ValueError("pool content or selected source rows do not match the frozen bundle")
    return sources


def _summarize(rows):
    lengths = [row["input_tokens"] for row in rows]
    return {
        "examples": len(rows),
        "input_tokens": sum(lengths),
        "supervised_tokens": sum(row["supervised_tokens"] for row in rows),
        "per_example_pad_to_8_tokens": sum((length + 7) // 8 * 8 for length in lengths),
        "length_buckets": dict(sorted(Counter(str((length - 1) // 4096) for length in lengths).items())),
        "expected_cutoff": sum(row["expected_cutoff"] for row in rows),
        "complete_targets": sum(row["closed_thought"] and row["terminal_eos"] for row in rows),
        "closed_thought": sum(row["closed_thought"] for row in rows),
        "terminal_eos": sum(row["terminal_eos"] for row in rows),
    }


def _publish(root, rows, provenance):
    with ReleaseWriter(root, 128, provenance, activate=False) as writer:
        for row in rows:
            writer.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    return writer.manifest_sha256


def _validate_case(case, native, row_receipts, *, syntax_repair=False):
    before, after = (case[arm] for arm in ("baseline", "matched"))
    if not before or len(set(before)) != len(before) or len(set(after)) != len(after):
        raise ValueError("selection contains an empty arm or duplicate candidates")
    exchanges = case["exchanges"]
    if not exchanges or any(len(pair["removed"]) != 2 or len(pair["added"]) != 2 for pair in exchanges):
        raise ValueError("expected nonempty two-for-two exchanges")
    removed = [key for pair in exchanges for key in pair["removed"]]
    added = [key for pair in exchanges for key in pair["added"]]
    if (
        len(set(removed)) != len(removed)
        or len(set(added)) != len(added)
        or set(removed) != set(before) - set(after)
        or set(added) != set(after) - set(before)
    ):
        raise ValueError("declared exchanges do not match the changed membership")
    replacements = dict(zip(removed, added, strict=True))
    if [replacements.get(key, key) for key in before] != after:
        raise ValueError("selection changed a position outside the declared exchanges")
    for pair in exchanges:
        left = _summarize([row_receipts[key] for key in pair["removed"]])
        right = _summarize([row_receipts[key] for key in pair["added"]])
        if (
            any(left[field] != right[field] for field in FIXED_FIELDS)
            or left["complete_targets"] != (2 if syntax_repair else 1)
            or right["complete_targets"] != 2
            or (left["expected_cutoff"] != 0 if syntax_repair else left["expected_cutoff"] < 1)
            or right["expected_cutoff"] != 0
        ):
            raise ValueError("an exchange violates the token or target constraints")
    for arm, budget in (("baseline", "before"), ("matched", "after")):
        actual = _summarize([row_receipts[key] for key in case[arm]])
        if actual != case[budget] or actual != native[arm]["totals"]:
            raise ValueError(f"{arm} budgets disagree with the native handoff")
    return removed, added


def _verify_syntax_repair(case, native, audited):
    if case["exchanges"] != [audited["exchange"]] or native["baseline"]["totals"] != native["matched"]["totals"]:
        raise ValueError("syntax repair differs from the audited fixed-budget exchange")
    before = native["baseline"]["python_labels"]
    after = native["matched"]["python_labels"]
    if before != audited["matched"] or after != audited["syntax_repair"] or before.get("syntax_error") != 1:
        raise ValueError("syntax repair differs from the decoded label audit")
    expected = before.copy()
    del expected["syntax_error"]
    expected["syntax_ok"] = expected.get("syntax_ok", 0) + 1
    if after != expected or sum(expected.values()) != len(case["baseline"]):
        raise ValueError("syntax repair changes statuses beyond the one verified error")


def _parent_arms(root, snapshot, provenance, cases, handoff):
    with ReleaseReader(root / "comparisons", snapshot_sha256=snapshot) as reader:
        identity = ("format", "ade_revision", "pool_sha256", "pool_native_sha256", "tokenizer_sha256")
        if any(reader.provenance.get(field) != provenance[field] for field in identity):
            raise ValueError("syntax repair parent uses a different comparison or candidate pool")
        previous = {row["id"]: row["arms"]["matched"] for row in map(json.loads, reader)}
    parents = {}
    for seed, case in cases.items():
        original = previous[seed]
        baseline = handoff[seed]["baseline"]
        for field in ("ordered_native_sha256", "data_sha256"):
            if original[field] != baseline[field]:
                raise ValueError("syntax repair baseline differs from the prior native pack")
        with ReleaseReader(root / "packs", snapshot_sha256=original["manifest_sha256"]) as reader:
            if [row["id"] for row in map(json.loads, reader)] != case["baseline"]:
                raise ValueError("syntax repair baseline order differs from the prior pack")
        parents[seed] = original["manifest_sha256"]
    return parents


def stage(bundle, output, *, bundle_sha256):
    """Validate all seeds and publish two immutable versions per seed."""
    root = Path(bundle)
    pins = json.loads(_read(root / "bundle.json", bundle_sha256))

    def load(name):
        return json.loads(_read(root / name, pins[name]))

    selection = load("matched.json")
    handoff = load("native.json")
    meta = load("input.json")
    parent_snapshot = pins.get("parent_comparison_sha256")
    syntax_repair = parent_snapshot is not None
    if ("syntax-audit.json" in pins) != syntax_repair:
        raise ValueError("syntax repair requires both an audit and a prior selection snapshot")
    syntax_audit = load("syntax-audit.json") if syntax_repair else None
    source_sha256 = pins["pool.jsonl"]
    cases = selection["seeds"]
    if (
        source_sha256 != selection["source_sha256"]
        or source_sha256 != handoff["source_sha256"]
        or selection["row_receipts_sha256"] != pins["rows.jsonl"]
        or not cases
        or cases.keys() != handoff["checked"].keys()
    ):
        raise ValueError("selection and native handoff refer to different frozen inputs")

    rows = {}
    for line in _read(root / "rows.jsonl", pins["rows.jsonl"]).splitlines():
        row = json.loads(line)
        key = row.pop("candidate_id")
        if key in rows:
            raise ValueError("native row receipt contains duplicate candidates")
        input_tokens, supervised_tokens = row["input_tokens"], row["supervised_tokens"]
        native_digest = row["native_row_sha256"]
        if (
            type(input_tokens) is not int
            or type(supervised_tokens) is not int
            or not 0 <= supervised_tokens <= input_tokens <= 16384
            or input_tokens == 0
            or any(type(row[field]) is not bool for field in MARKER_FIELDS)
            or not isinstance(native_digest, str)
            or not re.fullmatch("[0-9a-f]{64}", native_digest)
        ):
            raise ValueError("invalid native token receipt")
        rows[key] = {
            "input_tokens": input_tokens,
            "supervised_tokens": supervised_tokens,
            **{field: row[field] for field in MARKER_FIELDS},
            "native_row_sha256": native_digest,
        }
    if len(rows) != meta["pool_rows"]:
        raise ValueError("native row receipt count differs from the fixed pool")

    wanted = {key for case in cases.values() for arm in ("baseline", "matched") for key in case[arm]}
    if not wanted <= rows.keys():
        raise ValueError("selection refers to an unknown native receipt")
    sources = _pool_sources(root / "pool.jsonl", meta, source_sha256, wanted)
    changes = {
        seed: _validate_case(case, handoff["checked"][seed], rows, syntax_repair=syntax_repair)
        for seed, case in cases.items()
    }
    provenance = {
        "format": FORMAT,
        "bundle_sha256": bundle_sha256,
        "ade_revision": pins["ade_revision"],
        "pool_sha256": source_sha256,
        "source_revision": meta["source_revision"],
        "source_shard": meta["source_shard"],
        "source_shard_sha256": meta["source_shard_sha256"],
        "tokenizer_sha256": selection["tokenizer_sha256"],
        "pool_native_sha256": selection["pool_native_sha256"],
    }
    packs_root = Path(output) / "packs"
    parents = {}
    if syntax_repair:
        parents = _parent_arms(Path(output), parent_snapshot, provenance, cases, handoff["checked"])
        for seed, case in cases.items():
            _verify_syntax_repair(case, handoff["checked"][seed], syntax_audit["seeds"][seed])
        provenance.update(
            parent_comparison_sha256=parent_snapshot,
            syntax_audit_sha256=pins["syntax-audit.json"],
        )
    comparisons = []
    for seed, case in sorted(cases.items()):
        arms = {}
        for arm in ("baseline", "matched"):
            native = handoff["checked"][seed][arm]
            if arm == "baseline" and syntax_repair:
                manifest_digest = parents[seed]
            else:
                records = ({"id": key, **sources[key], **rows[key]} for key in case[arm])
                manifest_digest = _publish(packs_root, records, {**provenance, "seed": seed, "arm": arm, **native})
            arms[arm] = {**native, "manifest_sha256": manifest_digest}
        removed, added = changes[seed]
        comparisons.append(
            {"id": seed, "arms": arms, "removed": removed, "added": added, "exchanges": case["exchanges"]}
        )
    snapshot = _publish(Path(output) / "comparisons", comparisons, provenance)
    return {"snapshot_sha256": snapshot, "seeds": comparisons}


def trace(directory, *, snapshot_sha256, seed, sample_ids=(), source_shard=None):
    """Resolve membership and source pointers in both historical packs."""
    root = Path(directory)
    with ReleaseReader(root / "comparisons", snapshot_sha256=snapshot_sha256) as reader:
        if reader.provenance.get("format") != FORMAT:
            raise ValueError("snapshot is not an ADE selection comparison")
        comparisons = {row["id"]: row for row in map(json.loads, reader)}
    comparison = comparisons.get(seed)
    if comparison is None:
        raise ValueError(f"unknown selection seed {seed}")
    arms = comparison["arms"]
    result = compare_release_samples(
        root / "packs",
        sample_ids or [*comparison["removed"], *comparison["added"]],
        before_sha256=arms["baseline"]["manifest_sha256"],
        after_sha256=arms["matched"]["manifest_sha256"],
    )
    return attach_source_rows(result, source_shard) if source_shard is not None else result


def trace_many(directory, requests, *, source_shard):
    """Trace ordered snapshot/seed requests against one verified source shard."""
    if not isinstance(requests, list) or not requests:
        raise ValueError("trace requests must be a nonempty JSON array")

    reports = []
    for request in requests:
        if not isinstance(request, dict) or request.keys() - {"snapshot_sha256", "seed", "sample_ids"}:
            raise ValueError("each trace request needs a snapshot_sha256, a seed, and optional sample_ids")
        snapshot = request.get("snapshot_sha256")
        seed = request.get("seed")
        ids = request.get("sample_ids", [])
        if (
            not isinstance(snapshot, str)
            or not snapshot
            or not isinstance(seed, str)
            or not seed
            or not isinstance(ids, list)
            or any(not isinstance(item, str) or not item for item in ids)
        ):
            raise ValueError("invalid snapshot digest, seed, or sample IDs in trace request")
        report = trace(directory, snapshot_sha256=snapshot, seed=seed, sample_ids=ids)
        reports.append({"snapshot_sha256": snapshot, "seed": seed, "trace": report})

    attach_source_rows_many([report["trace"] for report in reports], source_shard)
    return {"reports": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    publish = commands.add_parser("stage")
    publish.add_argument("bundle", type=Path)
    publish.add_argument("directory", type=Path)
    publish.add_argument("--bundle-sha256", required=True)
    lookup = commands.add_parser("trace")
    lookup.add_argument("directory", type=Path)
    lookup.add_argument("--snapshot", required=True)
    lookup.add_argument("--seed", required=True)
    lookup.add_argument("--id", dest="sample_id", action="append", default=[])
    lookup.add_argument("--source-shard", type=Path, help="Read raw examples from the verified OpenThoughts Parquet shard")
    batch_lookup = commands.add_parser("trace-many", help="Trace several comparisons against one Parquet shard")
    batch_lookup.add_argument("directory", type=Path)
    batch_lookup.add_argument("requests", type=Path)
    batch_lookup.add_argument("--source-shard", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "stage":
            result = stage(args.bundle, args.directory, bundle_sha256=args.bundle_sha256)
        elif args.command == "trace-many":
            result = trace_many(args.directory, json.loads(args.requests.read_bytes()), source_shard=args.source_shard)
        else:
            result = trace(
                args.directory,
                snapshot_sha256=args.snapshot,
                seed=args.seed,
                sample_ids=args.sample_id,
                source_shard=args.source_shard,
            )
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(2, f"ADE selection verification failed: {exc}\n")
    # Batch encoder writes to bound the temporary serialization buffer.
    chunks = json.JSONEncoder(indent=2).iterencode(result)
    while block := "".join(islice(chunks, 1024)):
        sys.stdout.write(block)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
