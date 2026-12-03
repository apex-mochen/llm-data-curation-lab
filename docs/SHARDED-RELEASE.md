# Publishing a reproducible training corpus

A training consumer can read one manifest to select a version of the cleaned corpus. The normal `run` entry point streams accepted JSONL records directly into bounded-row shards. The exact and near-duplicate indexes and evaluation-overlap filter span shard boundaries. Source order, document IDs, other fields and per-record curation statistics survive publication.

```bash
python -m curation_lab.cli run --input train.jsonl --eval heldout.jsonl --output release --shard-rows 256
python -m curation_lab.cli verify --release release
```

Read `manifest.json` once, then read the files in the order of its `shards` array. Each descriptor records the row count, byte length and SHA-256. The top-level digest covers the concatenated UTF-8/LF JSONL bytes in training order. The provenance fields bind the recipe, optional input limit and UTF-8 hashes of consumed input and reference lines after universal newline decoding. With a limit, the input fingerprint covers the prefix used by the pipeline. Record provenance and hashes support reproducibility across hosts. They do not authenticate who created the manifest.

The writer installs immutable, content-addressed shards, then atomically replaces the manifest in the same local filesystem. A failed publication leaves the previous manifest readable. Retrying reruns curation from the beginning to reconstruct its global deduplication state, verifies existing shards, repairs corruption and publishes the new manifest. Unreferenced files may remain after a failed job. Use the manifest for discovery. Concurrent local publishers serialize final file installation with an OS lock. The last completed manifest selects the current release. Tests cover process termination and concurrent writers on local storage. Power-loss durability and object-store transactions remain outside this implementation. Persistent `--exact-db` contents would affect retry decisions, so this mode uses fresh in-memory deduplication state. Its memory use grows with the deduplication index.

## Feeding a training job across ranks

A launcher can compute the SHA-256 of the committed `manifest.json` once and distribute that value to each rank. By default, each reader checks this pin and assigns consecutive whole shards to its rank. The first ranks take one extra shard when the division has a remainder. Concatenating the partitions in rank order reconstructs the published byte stream. The final shard can be short and ranks beyond the shard count receive zero rows.

```python
import json
from itertools import islice
from curation_lab.release import ReleaseReader

# snapshot_digest comes from the launcher; the checkpoint is None for a fresh epoch.
with ReleaseReader("release", rank=rank, world_size=world_size,
                   manifest_sha256=snapshot_digest, checkpoint=checkpoint) as reader:
    while batch := list(islice(reader, batch_size)):
        train_step([json.loads(line) for line in batch])
        save_training_checkpoint(model, optimizer, reader.state_dict())
```

Persist each rank's reader state with the model and optimizer at the same committed update. It records the next local row, exact manifest identity, rank and world size. Reopening skips completed shards and re-verifies the current shard before resuming mid-shard. A changed manifest, even one with identical output bytes but new provenance, or a different topology invalidates the cursor. A reader already running uses its original manifest for the full iteration. Callers that keep a version of the release available can resume that version.

The reader verifies the length, row count and SHA-256 of every assigned shard before exposing its first line. It reads source storage once per visited shard, buffering up to a 1 MiB spool threshold before spilling to local temporary storage. The buffer can also hold a read block and the current record. Unvisited shards are not opened. The separate `verify` command checks the whole release and its global order. The manifest digest supplied to workers should come from the same trusted publisher.

The CLI emits original UTF-8/LF JSONL on standard output. This example writes the first 1,025 rows for rank 0 and resumes its remaining rows in a new process. The CLI saves its cursor after flushing the emitted bytes; downstream training commits are coordinated by the caller. Use one checkpoint file per rank.

```bash
pin=$(sha256sum release/manifest.json | cut -d' ' -f1)
python -m curation_lab.cli read --release release --manifest-sha256 "$pin" --rank 0 --world-size 4 \
  --limit 1025 --save-state rank-0.json > first.jsonl
python -m curation_lab.cli read --release release --manifest-sha256 "$pin" --rank 0 --world-size 4 \
  --resume rank-0.json > remaining.jsonl
```

### Reading immutable shards over HTTP

Distribute a trusted local manifest and its SHA-256 to every worker. The
HTTP endpoint needs only the immutable JSONL files named by the manifest.
Each worker fetches the shards it visits and verifies the declared byte
length, row count, digest, and JSONL boundary before yielding rows. Pass a
shared local cache directory to reuse those objects across ranks or resumes.

~~~bash
python -m curation_lab.cli read --release manifest-only --snapshot-sha256 "$pin" --rank 0 --world-size 32 --partition rows --shard-url "$objects" --shard-cache worker-cache --save-state rank-0.json
~~~

The cache installs only fully verified objects. A per-digest publication
lock coordinates cold fills. Verified hits can read concurrently. A damaged
cache entry is fetched again, and an invalid response fails before the
cursor advances into that shard. The checkpoint remains tied to the
manifest digest, rank, and partition, so switching storage endpoints
preserves the original training snapshot.

The branch verification used 7,290 published GSM8K records and 32 ranks
served by eight simultaneous readers on one host. Each case ran three times.
The timing table uses a local HTTP endpoint with a 5 ms request delay and
a 12 MiB/s cap per response. The resume phase reads half of each partition
and then reopens independent readers from their cursors.

| Layout | Mode | GETs | Response bytes | Median seconds |
| --- | --- | ---: | ---: | ---: |
| 29 shards | Direct epoch | 60 | 9,267,065 | 0.201 |
| 29 shards | Cold cache epoch | 29 | 4,434,039 | 0.194 |
| 29 shards | Direct resume | 92 | 14,177,507 | 0.319 |
| 29 shards | Warm cache resume | 0 | 0 | 0.049 |
| One shared shard | Direct epoch | 32 | 141,889,248 | 1.650 |
| One shared shard | Cold cache epoch | 1 | 4,434,039 | 0.606 |
| One shared shard | Direct resume | 64 | 283,778,496 | 3.264 |
| One shared shard | Warm cache resume | 0 | 0 | 0.386 |

The warm runs use the cache filled by the cold epoch. Every attempt
reconstructed the same ordered bytes. A separate eight-process CLI replay
over four ranks fetched 29 objects across the initial read and resume,
and reproduced the expected epoch digest. The receipt also records the
uncapped loopback control. Byte counts include response bodies, with HTTP
headers, provider billing, cache eviction, and cross-host latency outside
the measurement.

~~~bash
python -m bench.bench_http_shards release http-replay --mib-per-second 12
~~~

[Per-run data and CLI replay receipt](../bench/http_shard_results.json)

### Balancing examples across training ranks

Pass `--partition rows` to the CLI or `partition="rows"` to `ReleaseReader` when synchronized workers need similar example counts. For N examples and W ranks, every rank consumes N // W consecutive rows and the first N % W ranks take one more. This preserves publication order, avoids padding and covers each example once. Fewer examples than ranks will still leave idle ranks. Variable token lengths and partial final batches can require additional handling in the trainer.

Use the same partition policy when you resume. Row cursors encode the policy and reopening a cursor under the other policy raises an error. Existing whole-shard checkpoints retain their original format. Each rank verifies the full contents of every shard it touches, including a shared boundary shard.

The experiment below ran the public `read` CLI entry point for every rank against a 7,290-example, 29-shard GSM8K release. The benchmark counts verified source bytes across ranks while reading a complete epoch. It then independently saves and reopens each rank's cursor halfway through its range. All four configurations reproduced the original SHA-256 in both passes. Rows per rank are measured. Common batches are computed from the smallest rank at eight examples per rank per step, with no padding or repeats.

| Ranks | Partition | Rows per rank (min–max) | Idle ranks | Common full batches per rank | Shard reads | Verified bytes |
|---:|---|---:|---:|---:|---:|---:|
| 4 | Whole shards | 1,658–2,048 | 0 | 207 | 29 | 4,434,039 |
| 4 | Rows | 1,822–1,823 | 0 | 227 | 32 | 4,903,013 |
| 32 | Whole shards | 0–256 | 3 | 0 | 29 | 4,434,039 |
| 32 | Rows | 227–228 | 0 | 28 | 60 | 9,267,065 |

At 32 ranks, row partitioning gave every rank 28 complete batches and verified 2.09 times as many bytes. This counts application-level reads, which may hit the filesystem cache. The replay measures input distribution and integrity on local storage. GPU training time and token balance require separate measurement. [Per-rank counts and output digests](../bench/reader_balance_results.json)

```bash
python -m bench.bench_reader_balance --cache ./gsm8k-cache --output balance.json
```

### Reading verified byte ranges over HTTP

For row-balanced ranks and mid-shard checkpoints, the reader can request one contiguous byte range covering the selected rows. Build the range index once from the verified local release and pin its SHA-256 alongside the manifest SHA-256. The index records complete row chunks, their lengths and their digests. The reader requires HTTP 206 with the exact Content-Range and verifies all selected chunks before yielding any row from that shard. Whole shards still use their original digest. The existing checkpoint works with local, full-object HTTP and range readers.

```bash
python -m curation_lab.cli index-ranges --release release --snapshot-sha256 "$pin" \
  --chunk-rows 32 --output ranges.json
python -m curation_lab.cli read --release local-manifest --snapshot-sha256 "$pin" \
  --shard-url "$endpoint" --range-index ranges.json --range-index-sha256 "$index_pin" \
  --partition rows --rank 16 --world-size 32 --resume rank-16.json > rank-16-rest.jsonl
```

Here `index_pin` is the digest printed by `index-ranges`. A partial request reads the complete chunks bordering the rank window and can include adjacent rows. The next-row cursor defines the beginning of that window. Range mode only changes consumption of selected rows. The release manifest and the training distribution stay the same. The index is verified during each CLI invocation, and SDK callers can share one validated index in-process. When set, the whole-object cache applies to reads that cover the entire shard. Partial reads fetch from the endpoint.

The benchmark used the same 7,290 GSM8K training examples in a single 4.43 MB object and across 29 smaller objects. It used 32 row-balanced ranks, at most 8 concurrent reader threads and three rotated trials per arm on a Windows loopback HTTP endpoint with 5 ms handler delay and a 12 MiB/s cap per response. Timing includes reader startup, verification and collection of every requested row. The range arm loads and validates the index inside the timed operation. Resume uses the same checkpoint in each arm, at 75% of each rank's rows. This replay measures the training input path on one host. [Raw per-run output digests and timings](../bench/http_range_results.json)

| Layout and workload | Direct full-object GETs / bytes | Cold shared cache GETs / bytes | Range GETs / bytes | Median seconds, direct / cache / range |
|---|---:|---:|---:|---:|
| One object, one resumed rank (57 rows) | 1 / 4,434,039 | 1 / 4,434,039 | 1 / 57,694 | 0.3934 / 0.3990 / 0.0135 |
| One object, all ranks fresh (7,290 rows) | 32 / 141,889,248 | 1 / 4,434,039 | 32 / 4,965,025 | 1.6101 / 0.5595 / 0.1113 |
| 29 objects, all ranks fresh (7,290 rows) | 60 / 9,267,065 | 29 / 4,434,039 | 60 / 4,965,025 | 0.2158 / 0.1593 / 0.1533 |
| 29 objects, all ranks resumed (1,824 rows) | 38 / 5,851,459 | 29 / 4,434,039 | 38 / 1,717,065 | 0.1265 / 0.1334 / 0.0852 |

Use range reads for sparse or cold mid-shard resumes. Consider the shared cache when colocated ranks repeatedly consume the full dataset. On the 29-object full scan it issued fewer requests and read fewer bytes than ranges. It also avoids HTTP on verified hits. The one-object index was 17,969 bytes and is read as local metadata. Range request billing, shared provider bandwidth, GPU utilization and multi-host behavior require a separate measurement.

```bash
python -m bench.bench_http_ranges release-replay/pair-0-direct ./http-ranges \
  --ranks 32 --workers 8 --repeats 3 --chunk-rows 32 --delay-ms 5 --mib-per-second 12
```

### Reading part of a large shared shard

For a shard over 1 MiB, a rank needing only a prefix, middle range or suffix now copies just those rows into its verification buffer. It still hashes every source byte, counts every LF and checks the shard terminator before yielding rows. A failure anywhere in the shard prevents delivery from that shard. The same path applies when a checkpoint resumes partway through a shard. A selected range larger than the in-memory spool limit can still spill to disk.

The replay used the same 7,290 curated GSM8K examples and 32 row-balanced ranks with two physical layouts. Each fresh process invoked the public `read` entry point for the ranks sequentially and wrote the combined output to disk. Timings include process startup, output flush and exit. Both versions verified the same number of source bytes, and every run matched the independent byte boundary of every rank and the original corpus SHA-256. Each throughput figure uses four alternating paired runs. [Individual measurements](../bench/reader_spool_results.json)

| Layout | Source bytes verified per epoch | Verification buffer bytes written, before → after | Spools moved to disk, before → after | Median rows/s, before → after |
|---|---:|---:|---:|---:|
| 1 shared shard, 4.43 MB | 141,889,248 | 141,889,248 → 4,434,039 | 32 → 0 | 17,183 → 21,598 |
| 29 shards, each below 1 MiB | 9,267,065 | 9,267,065 → 9,267,065 | 0 → 0 | 35,834 → 36,466 |

The four whole-epoch times for the single large shard ranged from 0.407–0.431 s on the baseline and 0.321–0.343 s on the updated reader. On the 29-shard control they ranged from 0.198–0.208 s and 0.196–0.206 s, respectively.

On the shared shard, the reader cut verification-buffer writes by 96.875% and delivered 25.69% more rows per second. The small-shard control uses the existing full-shard buffer. Its 1.76% timing difference falls within the observed run variation. In a separate run, each rank saved its cursor halfway through its partition and then resumed. The shared-shard baseline moved 64 buffers to disk, while the updated reader completed both halves from memory and reproduced the same epoch. Each process used local storage and consumed its 32 rank partitions sequentially. Measuring simultaneous training ranks or network storage requires a separate replay.

```bash
git worktree add --detach ../reader-before 4886b515a8f77a0d3b230af11c1e46950c0dfba1
python -m bench.bench_reader_spool --before ../reader-before --after . --cache ./gsm8k-cache --output spool.json
```

### Resuming after a new release

Each time a publication changes `manifest.json`, the writer retains its outgoing bytes in `snapshots/<manifest-sha256>.json` before replacing the current manifest. This also preserves an existing v1 manifest the first time the updated writer replaces it. Unchanged releases reuse their files. Storage for historical versions consists of one manifest per distinct version and the unique shards those versions reference. Retention is indefinite, so include the snapshots and all referenced shards in any backup or cleanup policy.

Use `--manifest-sha256` to require that the **current** publication matches the training job's pin. To restart against the **original** version after a new release, pass the saved pin to `--snapshot-sha256`. The reader resolves and hashes the requested manifest before applying the normal rank, cursor and per-shard checks. With the Python API, pass `snapshot_sha256=pin` to `ReleaseReader` or `verify_release`.

```bash
pin=$(python -c 'import json; print(json.load(open("rank-0.json"))["manifest_sha256"])')
python -m curation_lab.cli read --release release --rank 0 --world-size 4 \
  --resume rank-0.json --snapshot-sha256 "$pin" > remaining.jsonl
python -m curation_lab.cli verify --release release --snapshot-sha256 "$pin"
```

In a local GSM8K replay, four ranks saved separate checkpoints partway through a 29-shard epoch. Two new publications then replaced the 7,290-row release with releases of 994 and 500 rows. Separate CLI processes resumed all four original ranks and reconstructed every byte of the first epoch in order. Five checks covered a changed current pin, a cursor for a different version, a missing historical manifest, an altered manifest and same-size corruption in the next shard to be consumed. Each failed before emitting bytes and preserved its input cursor. Restoring the damaged shard reproduced the expected remaining rows. The experiment exercises training-input recovery on a local filesystem. [Raw per-rank digests and failure results](../bench/snapshot_resume_results.json)

```bash
python -m bench.bench_snapshot_resume --cache ./gsm8k-cache --output snapshot-results.json
```

### Four-rank replay

The fixture is the 29-shard GSM8K release from the publication experiment below. Four fresh local Python processes start together, read the release via the normal `read` entry point and write a separate JSONL output each. A full-scan reference opens a single-rank reader in each process and discards lines outside that rank's assigned interval. The assigned arm opens a partitioned reader. Both arms use the same launch wrapper, per-shard integrity checks, record filter and output sink. The timed wall clock starts before worker launch and ends after the last worker exits. Digest checks then independently verify per-rank row counts and the SHA-256 of the reconstructed 7,290-row corpus.

| Reader strategy | Shards verified across ranks | Source bytes verified | Median elapsed | Median throughput |
| --- | ---: | ---: | ---: | ---: |
| Full scan on each rank | 116 | 17,736,156 | 0.1715 s | 42,517 rows/s |
| Read assigned shards | 29 | 4,434,039 | 0.1588 s | 45,903 rows/s |

In eight alternating pairs on Windows, each assigned run completed first. Median throughput increased 7.96% on this 4.43 MB local release. Source bytes represent data processed by the verifier, and OS caching can reduce physical disk reads. Both arms produce identical training inputs in all 16 sessions. A separate prefix at row 1,025 and resume produced exactly the full 2,048-row rank-0 digest. These timings include local process startup and output writes. Tokenization, optimizer steps, distributed filesystems and multi-host training were outside this replay. [Timings, bytes and cursor digest](../bench/release_reader_results.json)

```bash
python -m bench.bench_release_reader --release release-replay/pair-0-direct \
  --world-size 4 --pairs 8 --output reader-replay/results.json
```

## Measured replay

The benchmark pins both GSM8K source files by Git revision and SHA-256. Each row joins the public question and answer. The input contains all 7,473 training records plus 64 repeated training examples and 64 copied test examples. The 1,319 official test records supply the held-out n-gram reference. The workload enables exact deduplication, the default quality filters and 13-gram decontamination. Separate regression tests exercise the MinHash and SimHash paths. [Source dataset](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data)

Both arms enter the same Python benchmark module in a fresh process and call the normal curation CLI. The two-pass arm writes the original single output, fingerprints the original inputs inside the timed process, then splits and hashes the output using the same release writer. The direct arm fingerprints and shards during curation. Timing starts before process launch and ends after exit, including all output writes. Source preparation and independent byte verification are outside timing. Six pairs alternate execution order on a Windows host.

| Path | Median wall time | Input rows/s | Median sampled peak process-tree RSS |
| --- | ---: | ---: | ---: |
| Single output, followed by sharding | 1.123 s | 6,766 | 53.29 MiB |
| Direct sharded release | 1.093 s | 6,954 | 53.49 MiB |

Direct publication avoided writing and rereading a 4,441,329-byte intermediate. Its median throughput increased 2.78% on this corpus and it finished first in five of six pairs. The timing difference is small compared with variation between runs. Peak RSS was sampled approximately every 5 ms. The benchmark measures one local worker and a 4.4 MB output.

All twelve runs produced the same manifest, scores and 7,290 ordered records across 29 shards. Of 7,601 input rows, the pipeline filtered 186 for low alphabetic content, removed 63 exact duplicates and rejected 62 by reference overlap. Every retained ID was unique and belonged to the training split. The full ordered stream matched the original single-file output after newline normalization. Its SHA-256 was `3ebcac045f9315f8b85266543b946ffede057a2b5c83980d33993220e19f86b0`.

The retry experiment first published 500 records. It then forced a second process to exit after installing three complete shards. The old 500-record version passed verification, and a normal retry recreated the complete benchmark manifest in 1.118 s. An additional unit test corrupts a shard while preserving its filename and length, checks that verification fails, and confirms that replay restores it. [Raw trial timings and checksums](../bench/sharded_release_results.json)

```bash
python -m pip install -e ".[bench,dev]"
python -m bench.bench_sharded_release --cache ./gsm8k-cache --output ./release-replay --pairs 6
python -m pytest tests -q
```

Choose a fresh output directory for each benchmark. Only timing data and fingerprints are checked in.
