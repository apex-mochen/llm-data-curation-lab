# Publishing a reproducible training corpus

A training consumer can read one manifest to select a version of the cleaned corpus. The normal `run` entry point streams accepted JSONL records directly into bounded-row shards. The exact and near-duplicate indexes and evaluation-overlap filter span shard boundaries. Source order, document IDs, other fields and per-record curation statistics survive publication.

```bash
python -m curation_lab.cli run --input train.jsonl --eval heldout.jsonl --output release --shard-rows 256
python -m curation_lab.cli verify --release release
```

Read `manifest.json` once, then read the files in the order of its `shards` array. Each descriptor records the row count, byte length and SHA-256. The top-level digest covers the concatenated UTF-8/LF JSONL bytes in training order. The provenance fields bind the recipe, optional input limit and UTF-8 hashes of consumed input and reference lines after universal newline decoding. With a limit, the input fingerprint covers the prefix used by the pipeline. Record provenance and hashes support reproducibility across hosts. They do not authenticate who created the manifest.

The writer installs immutable, content-addressed shards, then atomically replaces the manifest in the same local filesystem. A failed publication leaves the previous manifest readable. Retrying reruns curation from the beginning to reconstruct its global deduplication state, verifies existing shards, repairs corruption and publishes the new manifest. Unreferenced files may remain after a failed job. Use the manifest for discovery. Concurrent local publishers serialize final file installation with an OS lock. The last completed manifest selects the current release. Tests cover process termination and concurrent writers on local storage. Power-loss durability and object-store transactions remain outside this implementation. Persistent `--exact-db` contents would affect retry decisions, so this mode uses fresh in-memory deduplication state. Its memory use grows with the deduplication index.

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
