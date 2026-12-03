"""Command-line entry point for the curation lab."""

import argparse
import json
import os
import sys
import tempfile
from itertools import islice
from pathlib import Path

from .filters import FilterConfig
from .lsh_params import optimal_lsh_params
from .mixing import MixSource, mix_jsonl, mix_jsonl_quality, mix_jsonl_temperature
from .pipeline import PipelineConfig, run
from .release import ReleaseReader, trace_release_sample, trace_release_samples, verify_release
from .release_diff import compare_release_samples
from .review import publish_review_queue, reconcile_review_decisions


def _parse_source(spec: str) -> MixSource:
    path, separator, weight = spec.rpartition(":")
    if not separator or not path:
        raise argparse.ArgumentTypeError(f"expected path:weight, got {spec!r}")
    try:
        return MixSource(path=path, weight=float(weight))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid weight in {spec!r}") from exc


def _emit(stats: dict, stats_path: str) -> None:
    text = json.dumps(stats, indent=2, ensure_ascii=False)
    print(text)
    if stats_path:
        with open(stats_path, "w", encoding="utf-8") as fout:
            fout.write(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="curation-lab")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="run the curation pipeline on JSONL")
    run_parser.add_argument("--input", required=True)
    run_parser.add_argument("--output", required=True)
    run_parser.add_argument("--shard-rows", type=int, help="publish ordered JSONL shards and a manifest in --output")
    run_parser.add_argument("--exact-db", default=None, help="optional SQLite file for exact-dedup digests")
    run_parser.add_argument("--eval", default=None, help="optional decontamination reference JSONL")
    run_parser.add_argument("--stats", default=None, help="write stats JSON here")
    run_parser.add_argument("--limit", type=int, default=None)
    run_parser.add_argument("--min-chars", type=int, default=50)
    run_parser.add_argument("--max-chars", type=int, default=200_000)
    run_parser.add_argument(
        "--quality-min",
        type=float,
        default=None,
        help="drop documents whose lexical quality score is below this threshold",
    )
    run_parser.add_argument("--no-near-dedup", action="store_true")
    run_parser.add_argument(
        "--near-algo",
        choices=["minhash", "simhash"],
        default="minhash",
        help="near-duplicate algorithm",
    )
    run_parser.add_argument("--simhash-hamming", type=int, default=3)
    run_parser.add_argument(
        "--jaccard-threshold",
        type=float,
        default=None,
        help="auto-select LSH bands/rows for this target Jaccard threshold",
    )
    run_parser.add_argument("--decontam-ngram", type=int, default=13)
    run_parser.add_argument("--decontam-threshold", type=float, default=0.5)

    verify_parser = sub.add_parser("verify", help="verify the ordered training release and every shard")
    verify_parser.add_argument("--release", required=True)
    verify_parser.add_argument("--snapshot-sha256", help="verify this current or retained release")

    read_parser = sub.add_parser("read", help="stream one ranked partition of a training release to stdout")
    read_parser.add_argument("--release", required=True)
    read_parser.add_argument("--rank", type=int, default=0)
    read_parser.add_argument("--world-size", type=int, default=1)
    read_parser.add_argument(
        "--partition",
        choices=("shards", "rows"),
        default="shards",
        help="assign consecutive whole shards or balance row counts across ranks",
    )
    version = read_parser.add_mutually_exclusive_group()
    version.add_argument("--manifest-sha256", help="require the current manifest to have this digest")
    version.add_argument("--snapshot-sha256", help="open this exact current or retained release")
    read_parser.add_argument("--shard-url", help="HTTP(S) base URL for immutable shard objects")
    read_parser.add_argument("--shard-cache", type=Path, help="shared local cache for HTTP(S) shards")
    read_parser.add_argument("--range-index", type=Path, help="pinned row range sidecar for HTTP reads")
    read_parser.add_argument("--range-index-sha256", help="expected SHA-256 of the sidecar bytes")
    read_parser.add_argument("--resume", type=Path, help="read a saved reader checkpoint")
    read_parser.add_argument("--save-state", type=Path, help="save the next position after flushing stdout")
    read_parser.add_argument("--limit", type=int, help="maximum rows to emit in this invocation")

    index_parser = sub.add_parser("index-ranges", help="verify a release and build its HTTP row range index")
    index_parser.add_argument("--release", type=Path, required=True)
    index_parser.add_argument("--snapshot-sha256", required=True)
    index_parser.add_argument("--output", type=Path, required=True)
    index_parser.add_argument("--chunk-rows", type=int, default=32)

    trace = sub.add_parser("trace", help="find a sample in current or retained training snapshots")
    trace.add_argument("--release", required=True)
    sample = trace.add_mutually_exclusive_group(required=True)
    sample.add_argument("--id", help="string sample ID")
    sample.add_argument("--integer-id", type=int, help="numeric sample ID")
    sample.add_argument("--ids-file", type=Path, help="JSON array of string or integer sample IDs")
    trace.add_argument("--id-key", default="id")
    trace.add_argument("--snapshot-sha256", action="append", help="repeat to trace multiple exact snapshots")

    diff = sub.add_parser("trace-diff", help="compare selected sample IDs across two pinned releases")
    diff.add_argument("--release", required=True)
    diff.add_argument("--ids-file", required=True, type=Path, help="JSON array of stable sample IDs")
    diff.add_argument("--before", required=True, help="old snapshot manifest SHA-256")
    diff.add_argument("--after", required=True, help="new snapshot manifest SHA-256")
    diff.add_argument("--id-key", default="id")

    review = sub.add_parser("publish-review", help="deliver an explained Data-Juicer queue for human review")
    review.add_argument("--queue", type=Path, required=True)
    review.add_argument("--scored-manifest", type=Path, required=True)
    review.add_argument("--output", type=Path, required=True)
    review.add_argument("--id-key", default="id")
    review.add_argument("--expected-queue-sha256", help="pin the queue to an independent upstream receipt")
    review.add_argument("--expected-scored-manifest-sha256", help="pin the exact bytes of the scored-shard manifest")
    review.add_argument("--shard-rows", type=int, default=128)

    reconcile = sub.add_parser("reconcile-review", help="join human verdicts to a pinned review snapshot")
    reconcile.add_argument("--release", type=Path, required=True)
    reconcile.add_argument("--snapshot-sha256", required=True)
    reconcile.add_argument("--decisions", type=Path, required=True, help="JSONL review decisions")

    mix_parser = sub.add_parser("mix", help="weighted mix of JSONL sources")
    mix_parser.add_argument(
        "--input",
        action="append",
        required=True,
        type=_parse_source,
        help="path:weight; repeat for each source",
    )
    mix_parser.add_argument("--output", required=True)
    mix_parser.add_argument("--total", type=int, required=True)
    mix_parser.add_argument("--seed", type=int, default=42)
    mix_parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="use DoReMi-style p_i ∝ count_i**alpha instead of explicit weights",
    )
    mix_parser.add_argument(
        "--quality",
        type=float,
        action="append",
        default=None,
        help="per-source quality score, same order as --input; enables quality weighting",
    )
    mix_parser.add_argument("--quality-beta", type=float, default=1.0)
    mix_parser.add_argument("--stats", default=None)

    lsh_parser = sub.add_parser("lsh-params", help="choose LSH bands/rows for a Jaccard threshold")
    lsh_parser.add_argument("--threshold", type=float, default=0.7)
    lsh_parser.add_argument("--num-perm", type=int, default=128)
    return parser


def _read_partition(args):
    if args.limit is not None and args.limit < 0:
        raise ValueError("--limit must be nonnegative")
    if args.save_state and args.save_state.resolve().is_relative_to(Path(args.release).resolve()):
        raise ValueError("save the reader checkpoint outside the release directory")
    from .shard_source import HttpShardSource

    if args.shard_cache and not args.shard_url:
        raise ValueError("--shard-cache requires --shard-url")
    shard_source = HttpShardSource(args.shard_url, args.shard_cache) if args.shard_url else None
    range_index = None
    if args.range_index is not None or args.range_index_sha256 is not None:
        if not (args.shard_url and args.range_index and args.range_index_sha256):
            raise ValueError("range reads require --shard-url, --range-index and --range-index-sha256")
        from .range_index import RangeIndex

        range_index = RangeIndex(
            args.release,
            args.range_index,
            snapshot_sha256=args.snapshot_sha256 or args.manifest_sha256,
            index_sha256=args.range_index_sha256,
        )
    checkpoint = json.loads(args.resume.read_bytes()) if args.resume else None
    with ReleaseReader(
        args.release,
        rank=args.rank,
        world_size=args.world_size,
        partition=args.partition,
        checkpoint=checkpoint,
        manifest_sha256=args.manifest_sha256,
        snapshot_sha256=args.snapshot_sha256,
        shard_source=shard_source,
        range_index=range_index,
    ) as reader:
        for line in islice(reader, args.limit):
            sys.stdout.buffer.write(line)
        sys.stdout.buffer.flush()
        if args.save_state:
            pending = tempfile.NamedTemporaryFile("w", dir=args.save_state.parent, delete=False, encoding="utf-8")
            try:
                with pending:
                    json.dump(reader.state_dict(), pending)
                    pending.write("\n")
                os.replace(pending.name, args.save_state)
            finally:
                Path(pending.name).unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        config = PipelineConfig(
            filters=FilterConfig(min_chars=args.min_chars, max_chars=args.max_chars),
            near_dedup=not args.no_near_dedup,
            near_algo=args.near_algo,
            exact_db=args.exact_db,
            simhash_hamming=args.simhash_hamming,
            jaccard_threshold=args.jaccard_threshold,
            decontam_ngram=args.decontam_ngram,
            decontam_threshold=args.decontam_threshold,
            quality_min=args.quality_min,
        )
        if (
            args.shard_rows is not None
            and args.stats
            and Path(args.stats).resolve().is_relative_to(Path(args.output).resolve())
        ):
            parser.error("write --stats outside the release directory")
        stats = run(
            args.input, args.output, eval_path=args.eval, config=config, limit=args.limit, shard_rows=args.shard_rows
        )
    elif args.command == "publish-review":
        try:
            stats = publish_review_queue(
                args.queue,
                args.scored_manifest,
                args.output,
                id_key=args.id_key,
                shard_rows=args.shard_rows,
                expected_queue_sha256=args.expected_queue_sha256,
                expected_scored_manifest_sha256=args.expected_scored_manifest_sha256,
            )
        except ModuleNotFoundError as exc:
            if exc.name != "pyarrow":
                raise
            parser.exit(2, "review publication requires PyArrow; install curation-lab[review]\n")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.exit(2, f"review publication failed: {exc}\n")
    elif args.command == "reconcile-review":
        try:
            with args.decisions.open("rb") as stream:
                stats = reconcile_review_decisions(
                    args.release,
                    (json.loads(line) for line in stream if line.strip()),
                    snapshot_sha256=args.snapshot_sha256,
                )
        except (OSError, ValueError, KeyError) as exc:
            parser.exit(2, f"review reconciliation failed: {exc}\n")
    elif args.command == "index-ranges":
        from .range_index import build_range_index

        try:
            stats = build_range_index(
                args.release, args.output, snapshot_sha256=args.snapshot_sha256, chunk_rows=args.chunk_rows
            )
        except (OSError, ValueError) as exc:
            parser.exit(2, f"range index failed: {exc}\n")
    elif args.command == "read":
        try:
            _read_partition(args)
        except (ValueError, OSError) as exc:
            parser.exit(2, f"release read failed: {exc}\n")
        return 0
    elif args.command == "trace":
        try:
            if args.ids_file is None:
                sample_id = args.id if args.integer_id is None else args.integer_id
                stats = trace_release_sample(
                    args.release, sample_id, id_key=args.id_key, snapshots=args.snapshot_sha256
                )
            else:
                ids = json.loads(args.ids_file.read_text(encoding="utf-8"))
                if not isinstance(ids, list):
                    raise ValueError("IDs file must contain a JSON array")
                stats = {
                    "samples": trace_release_samples(
                        args.release, ids, id_key=args.id_key, snapshots=args.snapshot_sha256
                    )
                }
        except (OSError, ValueError) as exc:
            parser.exit(2, f"release trace failed: {exc}\n")
    elif args.command == "trace-diff":
        try:
            ids = json.loads(args.ids_file.read_text(encoding="utf8"))
            if not isinstance(ids, list):
                raise ValueError("IDs file must contain a JSON array")
            stats = compare_release_samples(
                args.release, ids, before_sha256=args.before, after_sha256=args.after, id_key=args.id_key
            )
        except (OSError, ValueError) as exc:
            parser.exit(2, f"release comparison failed: {exc}\n")
    elif args.command == "verify":
        try:
            stats = verify_release(args.release, snapshot_sha256=args.snapshot_sha256)
        except (OSError, ValueError, KeyError) as exc:
            parser.exit(2, f"release verification failed: {exc}\n")
    elif args.command == "mix":
        if args.quality is not None:
            if len(args.quality) != len(args.input):
                parser.error("--quality must be given once per --input")
            for source, quality in zip(args.input, args.quality):
                source.quality = quality
            alpha = args.temperature if args.temperature is not None else 1.0
            stats = mix_jsonl_quality(
                args.input,
                args.output,
                args.total,
                alpha=alpha,
                beta=args.quality_beta,
                seed=args.seed,
            )
        elif args.temperature is not None:
            stats = mix_jsonl_temperature(args.input, args.output, args.total, args.temperature, seed=args.seed)
        else:
            stats = mix_jsonl(args.input, args.output, args.total, seed=args.seed)
    elif args.command == "lsh-params":
        stats = optimal_lsh_params(args.threshold, args.num_perm)
    else:
        raise SystemExit(f"unknown command: {args.command}")
    _emit(stats, getattr(args, "stats", None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
