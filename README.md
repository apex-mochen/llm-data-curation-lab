# LLM Data Curation Lab

[![ci](https://github.com/apex-mochen/llm-data-curation-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/apex-mochen/llm-data-curation-lab/actions/workflows/ci.yml)

A small, reproducible data-engineering project for LLM pretraining/SFT data:

**quality filters → exact dedup → MinHash-LSH near dedup → n-gram decontamination → stats**

`curation-lab run --shard-rows 256` publishes the kept records directly as ordered
training shards. A manifest records their checksums, input and reference fingerprints,
and the curation settings. The GSM8K replay covers complete output parity and recovery
after a forced worker exit. [Run the training release benchmark](docs/SHARDED-RELEASE.md).

It is intentionally dependency-light (Python + NumPy) so every algorithm is
readable, testable, and benchmarkable. The goal is to demonstrate the data
algorithms and the streaming engineering around them, not to replace a
production framework.

For the narrative version — decisions, failed experiments and limits — see
[docs/CASE-STUDY.md](docs/CASE-STUDY.md).

The [training release reader](docs/SHARDED-RELEASE.md#feeding-a-training-job-across-ranks) assigns verified JSONL shards to ranks and restores the data position with a model checkpoint. In the published four-process GSM8K replay, the ranks read 75% fewer source bytes and reconstructed the same 7,290 records after partitioning.

The reader can also [resume a previous corpus version](docs/SHARDED-RELEASE.md#resuming-after-a-new-release). Four rank checkpoints survived two intervening publications and reproduced the original epoch byte for byte.

Explained Data-Juicer queues can be published as [versioned human-review assignments](docs/REVIEW-DELIVERY.md). A real two-worker Ray Data replay restored six queues to all 319 original positions after duplicate delivery and a task retry, preserving the source location behind every selection reason.

For training jobs with more ranks than shards, the reader can [balance examples across ranks](docs/SHARDED-RELEASE.md#balancing-examples-across-training-ranks). Reading the same 29-shard release at 32 ranks gave each rank 227–228 examples and preserved the full epoch across checkpoint recovery. Verifying shared boundary shards raised total source reads from 4.43 MB to 9.27 MB.

On a single shared 4.43 MB shard, [buffering each rank's assigned rows](docs/SHARDED-RELEASE.md#reading-part-of-a-large-shared-shard) reduced temporary buffer writes from 141.89 MB to 4.43 MB. In each run, one process read 32 local rank partitions sequentially and wrote the full epoch. Including startup and output, median throughput rose from 17,183 to 21,598 rows/s. With 29 small shards it measured 35,834 and 36,466 rows/s.

## Why this project exists

Most "data engineering" portfolio projects stop at `pandas.read_csv` + a few
filters. LLM data work has three harder properties:

1. **Scale**: documents are long-tail; a single 10 MB document can OOM a worker.
2. **Algorithms**: exact dedup is easy, but near dedup (MinHash + LSH) and
   benchmark decontamination (n-gram overlap) have real precision/recall and
   memory trade-offs.
3. **Measurability**: throughput, peak RSS, dedup rate, and contamination
   removal must be reported with reproducible commands.

This project implements those pieces directly and measures them.

## Layout

```
curation_lab/
  hashing.py    stable 32-bit shingle hashes + 128-bit exact hashes
  minhash.py    MinHash signatures (universal hashing) + LSH banding
  lsh_params.py  choose LSH bands/rows from a target Jaccard threshold
  dedup.py      ExactDedup + MinHashLSHDedup
  filters.py    length / alpha / symbol / repeated-line filters
  decontam.py   n-gram overlap against an evaluation set
  mixing.py     weighted quotas + per-source reservoir sampling
  simhash.py    64-bit SimHash fingerprints + Hamming distance
  simhash_dedup.py  pigeonhole-banded SimHash near dedup
  pipeline.py   streaming JSONL pipeline + stats
  cli.py        `curation-lab run ...` / `curation-lab mix ...`
tests/          algorithm, CLI and release-integrity regression tests
bench/          synthetic corpus generator + benchmark scripts
docs/DESIGN.md  memory model, algorithm details, limitations
```

Design trade-offs (why 32-bit shingle hashes, why 61-bit modulo, why the
dedup index is the only growing state) are documented in
[docs/DESIGN.md](docs/DESIGN.md).

## Usage

```bash
python -m curation_lab.cli run \
  --input corpus.jsonl \
  --output kept.jsonl \
  --eval eval.jsonl \
  --stats stats.json
```

Input/output are JSONL with a `text` field (configurable in
`PipelineConfig`). The pipeline is streaming: it never loads the corpus into
memory, but the exact-hash set and LSH band buckets do grow with the number of
kept documents.

## Data mixing

```bash
python -m curation_lab.cli mix \
  --input code.jsonl:0.5 \
  --input web.jsonl:0.3 \
  --input math.jsonl:0.2 \
  --output mixed.jsonl \
  --total 100000
```

Quotas are allocated proportionally with deterministic remainder handling; each
source contributes a uniform reservoir sample of its quota, seeded per source.
Sources shorter than their quota underfill (the remainder is not redistributed
in v1). Memory is O(total output documents) because the reservoir is held
before writing.

Temperature mixing (`p_i ∝ count_i ** alpha`, DoReMi-style) is available
without explicit weights:

```bash
python -m curation_lab.cli mix \
  --input small.jsonl:1.0 \
  --input large.jsonl:1.0 \
  --output mixed.jsonl --total 10 --temperature 0.5
```

`alpha=0` is uniform, `alpha=1` is proportional to source size, and
`0 < alpha < 1` upweights smaller sources. For a 10/90 source split and a
target of 10 documents: `alpha=1` gives `[1, 9]`, `alpha=0.5` gives `[3, 7]`,
and `alpha=0` gives `[5, 5]`.

## Mixing quality (proportional vs temperature)

`bench/bench_mixing_quality.py` mixes 400 documents from a clean 1,000-document
source A and a 200-document source B whose first 100 records are exact copies of
A documents. Averages over seeds 1–3:

| alpha | A docs | B docs | B copy docs | Duplicate texts | Unique texts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 (proportional) | 333 | 67 | 35.3 | 13.0 | 387.0 |
| 0.5 | 276 | 124 | 66.0 | 20.3 | 379.7 |
| 0.0 (uniform) | 200 | 200 | 100.0 | 23.3 | 376.7 |

`B copy docs` counts known copies regardless of whether their A twin happened
to be sampled, so it measures quota spent on duplicate-heavy content;
`duplicate texts` counts exact duplicate texts actually present in the mix,
which is lower because not every copy's twin is in the sample. Upweighting the
small source raises copy quota from 35 to 66 to 100 and lowers unique-text yield
from 387 to 380 to 377. Mixing alone does not fix a duplicate-heavy source;
this is why the pipeline applies exact/near dedup after mixing.

## Quality-weighted mixing

`mix_jsonl_quality` extends temperature mixing with a per-source quality score:

```text
p_i ∝ count_i**alpha * quality_i**beta
```

```bash
python -m curation_lab.cli mix \
  --input source_a.jsonl:1 --input source_b.jsonl:1 \
  --quality 1.0 --quality 0.25 \
  --total 400 --output mixed.jsonl
```

With the same 10/90 setup, source B quality 0.25, `alpha=1`, 400 documents:

| beta | Quotas (A, B) | B copy docs | Unique texts |
| ---: | ---: | ---: | ---: |
| 0.0 (temperature only) | 333, 67 | 35.3 | 387.0 |
| 1.0 | 381, 19 | 8.0 | 396.0 |

`beta` is a policy knob, not a measured downstream-quality gain: the 0.25 score
is a synthetic proxy. The experiment only shows that quality weighting can
reduce quota spent on a duplicate-heavy source without changing the mixing
machinery.

### Downstream proxy: filter pass rate

`bench/bench_mixing_downstream.py` adds a more end-to-end proxy. Source A has
1,000 clean documents; source B has 100 copies of A plus 100 short/symbol-heavy
documents. The mix is evaluated by the pipeline's quality filters, not by a
model.

| beta | Quotas (A, B) | Passed filters | Pass rate | Unique texts | Duplicate texts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 333, 67 | 368.3 | 0.920 | 356.3 | 43.7 |
| 1.0 | 381, 19 | 389.0 | 0.970 | 386.0 | 14.0 |

Quality weighting raises the filter pass rate from 92% to 97% and unique texts
from 356 to 386 on this synthetic setup. Filter pass rate is still a proxy, not
downstream LLM quality; it is included because it is measurable and reproducible.

## Ray parallel signature computation

`bench/bench_ray_signatures.py` shards MinHash signature computation across Ray
tasks; documents are generated inside each worker, so no text is shipped through
the object store. Each task returns a digest of its shard's signatures, and the
driver hashes the ordered shard digests.

500,000 synthetic documents × 20 tokens, 128 permutations, 16 tasks:

| Ray workers | Ray time | Speedup vs local | Shard digest |
| ---: | ---: | ---: | --- |
| 1 | 22.68 s | 1.00× | match |
| 2 | 11.43 s | 1.94× | match |
| 4 | 6.58 s | 3.36× | match |
| 8 | 3.68 s | 6.09× | match |

This parallelizes the **signature stage only**; LSH clustering and the global
union-find merge are still single-process. It is a 500k-document synthetic demo,
not a billion-document production result.

Raw log: `bench/ray_signatures.log`.

### Limited speedup: band-sharded LSH with per-task edge dedup

`bench/bench_ray_lsh.py` shards 16 LSH bands across Ray tasks over 200k
signatures (20k duplicate groups × 10 copies). Each task deduplicates its own
candidate edges before returning; the driver applies one global union-find.

| Ray workers | Ray time | Speedup vs local |
| ---: | ---: | ---: |
| 1 | 8.51 s | 1.09× |
| 2 | 6.10 s | 1.40× |
| 4 | 5.05 s | 1.62× |
| 8 | 5.24 s | 1.60× |

Clusters matched (20,000) in every run. The gain is limited: there are only 16
bands, and each task still receives the 204 MB signature array; 8 workers are
no faster than 4. Per-task edge dedup is necessary but not sufficient — a larger
band count or doc-sharded signatures would be needed for stronger scaling.

Raw log: `bench/ray_lsh.log`.
## Lexical quality scoring (synthetic baseline)

`curation_lab/quality.py` is a model-free quality baseline: token diversity,
4-gram repetition, and normalized token entropy, combined into a 0–1 score.
The default `QualityScorer(min_score=0.65)` is a conservative pre-filter, not a
learned quality classifier.

1,000 synthetic documents per class:

| Class | Mean score | Keep rate @0.65 |
| --- | ---: | ---: |
| clean random 30-word docs | 0.988 | 1.000 |
| repeated single token | 0.024 | 0.000 |
| low diversity (3-word vocab) | 0.588 | 0.000 |

The threshold was chosen on this synthetic separation; it has **not** been
validated against human quality labels or downstream training. Raw result:
`bench/quality_results.json`.

On full WikiText-2 (14,324 docs), scores are min 0.696, median 0.859, and the
0.65 threshold keeps 100% — it removes extreme noise, not a ranking of clean
text (`bench/quality_wikitext.json`).

## Disk-backed exact dedup

`--exact-db seen.sqlite` stores 128-bit exact-dedup digests in SQLite instead of
a Python set. Semantics are unchanged (first occurrence wins); memory becomes
bounded by SQLite's cache, at the cost of disk I/O.

`bench/bench_exact_db.py`, one fresh process per run:

| Rows | Backend | Time | Docs/s | Peak RSS |
| ---: | --- | ---: | ---: | ---: |
| 100,000 | memory | 0.090 s | 1,106,103 | 52.2 MiB |
| 100,000 | SQLite | 1.303 s | 76,725 | 42.8 MiB |
| 1,000,000 | memory | 1.027 s | 973,964 | 132.2 MiB |
| 1,000,000 | SQLite | 79.504 s | 12,578 | 42.8 MiB |

SQLite is the memory-constrained option, not a throughput option: at 1M rows it
uses ~43 MiB instead of ~132 MiB but is ~77× slower. It is a single-writer local
index, not a distributed dedup service.

## Algorithms

- **Exact dedup**: BLAKE2b-128 of the NFKC-normalized text; first occurrence wins.
- **MinHash**: 128 permutations; each shingle hash `h` (CRC32) is mapped by
  `(a*h + b) mod (2^61-1)` with `a, b < 2^31`, so the product fits in
  `uint64`. Shingles are folded in 4,096-hash blocks; the signature is
  `O(num_perm)` memory regardless of document length.
- **LSH**: 16 bands × 8 rows (approximate Jaccard threshold 0.66). A document
  is a near duplicate if any band bucket already contains its band key.
  `transitive=True` (default) also records keys from dropped documents, so the
  result is the connected components of the band graph; `transitive=False`
  compares only against kept documents (first-match).
- **Decontamination**: BLAKE2b-64 hashes of 13-grams from the reference set;
  a document is dropped when the fraction of its n-grams present in the
  reference set is at least the threshold (default 0.5).
- **SimHash**: each 5-gram shingle hash votes on all 64 fingerprint bits; the
  sign of the vote sets the bit. Two documents are near duplicates when their
  Hamming distance is below a threshold. Used as a second near-duplicate
  algorithm and as a cross-check on MinHash.

## LSH parameter selection

`curation_lab/lsh_params.py` chooses bands/rows from a target Jaccard
threshold. It minimizes the average area of the S-curve's false-positive
region below the target and false-negative region above it, subject to
`bands * rows <= num_perm`.

```bash
python -m curation_lab.cli lsh-params --threshold 0.7 --num-perm 128
```

| Target Jaccard | Bands | Rows | S-curve threshold | Weighted error |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 25 | 5 | 0.525 | 0.0218 |
| 0.7 | 12 | 10 | 0.780 | 0.0158 |
| 0.9 | 3 | 42 | 0.974 | 0.0033 |

The fixed 16 × 8 configuration used by the pipeline has an S-curve threshold of
0.707. The selected parameters can differ because the objective is the
integrated error, not the point where the curve crosses 0.5. The integration is
a 200-step numeric approximation.

## Auto LSH configuration

`curation-lab run` accepts `--jaccard-threshold`; when set, the pipeline calls
`optimal_lsh_params` and uses the selected bands/rows instead of the fixed
16 × 8 default. The resolved parameters are stored in `stats["lsh"]`.

```bash
python -m curation_lab.cli run \
  --input corpus.jsonl --output kept.jsonl --jaccard-threshold 0.7
```

On the 20k-document synthetic corpus, auto selection for 0.7 gives 12 × 10 and
removes 2,941 near duplicates; the fixed 16 × 8 removes 2,962. The difference is
0.7% and wall time is similar on the same machine. This is a threshold-driven
trade-off knob, not an automatic quality win; the default stays explicit so a
recipe's behavior does not change silently.

## LSH banding quality

`bench/bench_lsh_quality.py` evaluates the actual any-band-match decision (not
just the MinHash signature estimate) on the same 1,000 labeled pairs:

| Bands × rows | S-curve | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: |
| 8 × 16 | 0.878 | 1.000 | 0.894 | 0.944 |
| 12 × 10 | 0.780 | 1.000 | 0.936 | 0.967 |
| 16 × 8 | 0.707 | 1.000 | 0.948 | 0.973 |
| 25 × 5 | 0.525 | 1.000 | 0.970 | 0.985 |
| 3 × 42 | 0.974 | 1.000 | 0.606 | 0.755 |

All configurations have precision 1.0 on this set because the labeled pairs are
exact or high-overlap changes; recall is the differentiator. That does not mean
the lowest-threshold configuration is universally best: a corpus with
borderline pairs would trade some precision for that recall. The table is a
configuration sanity check, not a leaderboard.

## SimHash near dedup (pipeline)

`--near-algo simhash --simhash-hamming 3` switches the pipeline from MinHash-LSH
to SimHash. The implementation splits the 64-bit fingerprint into
`max_hamming + 1` blocks; by pigeonhole, any pair within the Hamming threshold
shares at least one block, so only candidates from shared blocks need a full
Hamming comparison.

On the 20k-document synthetic corpus:

| Algorithm | Near dups | Output | Docs/s | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| MinHash 16×8 | 2,962 | 10,038 | 4,976–5,055 | 69.4–69.7 MiB |
| SimHash H=3 | 2,937 | 10,063 | 1,249–1,338 | 45.2–45.4 MiB |
| SimHash H=8 | 12,066 | 959 | 2,295–2,338 | 41.0–41.2 MiB |

H=3 removes almost the same count as MinHash with lower memory, but the pure
Python SimHash fingerprint is slower. H=8 over-deduplicates this corpus
(12,066 near duplicates, 959 documents kept), so the Hamming threshold must be
tuned per corpus; SimHash is not the default. H=8 is faster than H=3 here only
because the kept index becomes much smaller.

Raw files: `bench/pipeline_results_fixed.jsonl`,
`bench/pipeline_results_simhash_h3.jsonl`,
`bench/pipeline_results_simhash_h8.jsonl`.

### Real WikiText-2 (14,324 docs)

| Algorithm | Near dups | Output | Docs/s | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| MinHash 16×8 | 71 | 14,247 | 4,476.6 | 78.9 MiB |
| SimHash H=3 | 125 | 14,193 | 725.8 | 47.7 MiB |
| SimHash H=8 | 13,280 | 1,038 | 1,264.4 | 41.7 MiB |

On real text, H=3 removes more documents than MinHash (125 vs 71) and is about
6× slower; H=8 removes 93% of the corpus. SimHash's lower memory does not
compensate for the speed and threshold sensitivity, so MinHash remains the
default. This also shows why a synthetic threshold sweep is not enough: the
same H=3 behaves differently on real borderline pairs.

Raw files: `bench/pipeline_results_wikitext_full_minhash.jsonl`,
`bench/pipeline_results_wikitext_full_simhash_h3.jsonl`,
`bench/pipeline_results_wikitext_full_simhash_h8.jsonl`.

## MinHash vs SimHash (quality)

`bench/bench_dedup_quality.py` builds 1,000 labeled pairs (200 base documents ×
exact / 1-word / 5-word / 10-word changes / unrelated). Ground truth is exact
5-gram Jaccard on shingle sets; a pair is a duplicate when Jaccard ≥ 0.7.

| Algorithm | Threshold | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| MinHash (128 perms) | Jaccard 0.7 | 1.000 | 0.939 | 0.968 |
| SimHash (64 bit) | Hamming 3 | 1.000 | 0.658 | 0.793 |
| SimHash (64 bit) | Hamming 5 | 0.998 | 0.784 | 0.878 |
| SimHash (64 bit) | Hamming 11 (best F1) | 0.987 | 0.986 | 0.987 |

800 of the 1,000 pairs are duplicates by true Jaccard. MinHash's mean absolute
Jaccard error is 0.047. SimHash's mean Hamming distance is 2.93 for duplicates
and 16.2 for non-duplicates, so the threshold choice is the main trade-off:
strict thresholds give perfect precision but lose recall.

This is a synthetic, single-configuration comparison (100-token documents,
5-grams); it is not a claim that one algorithm is universally better.

## Tests

```bash
python -m pytest tests -q
```

`58 passed` locally. The suite covers MinHash estimate accuracy vs brute-force
Jaccard, deterministic signatures, block-boundary equivalence, exact/LSH dedup,
transitive vs first-match chain handling, SimHash fingerprints/Hamming, banded
SimHash dedup, LSH parameter selection, filter boundaries, decontamination
ratio, weighted/temperature/quality quota allocation + reservoir mixing, and the
full pipeline stats/output.

## Benchmark

Synthetic corpus: 20,000 documents × 100 whitespace tokens, 50% unique, 25%
exact duplicates, 15% one-token near duplicates, 10% benchmark copies.
Three fresh processes; identical corpus; `bench/bench_pipeline.py`.

```bash
python bench/make_corpus.py --docs 20000 --tokens 100 --out-dir bench/data
NEAR_DEDUP=1 python bench/bench_pipeline.py   # exact + near
NEAR_DEDUP=0 python bench/bench_pipeline.py   # exact only
```

| Variant | Exact dups | Near dups | Output | Docs/s | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| exact only (`NEAR_DEDUP=0`) | 6,950 | 0 | 13,000 | 11,518–11,842 | 40.7 MiB |
| exact + MinHash-LSH | 6,950 | 2,962 | 10,038 | 7,420–7,682 | 69.3–69.6 MiB |

The near-dedup stage removes a further 2,962 documents (22.8% of the exact-only
output) at a cost of about +55% wall time and +29 MiB peak RSS. That is the
trade-off a curation pipeline has to make explicitly; both variants are
measured on the same corpus.

Standalone MinHash-LSH benchmark (`bench/bench_dedup.py`): 10k docs at
~12.7k docs/s (72 MiB), 50k docs at ~12.9k docs/s (176 MiB). The end-to-end
pipeline is slower because it also parses JSON, runs filters, decontaminates,
and writes output.

Raw files: `bench/pipeline_results.jsonl`, `bench/pipeline_exact_only.jsonl`,
`bench/results.jsonl`, `bench/pipeline.err`, `bench/bench.err`.

## Real-text check (local OSS corpus)

To exercise the pipeline on real text without network access, the corpus below
is built from the public Data-Juicer repository's `.md` / `.txt` / `.py` files:

```bash
python bench/make_repo_corpus.py \
  --root /path/to/data-juicer \
  --out-dir bench/real_corpus \
  --exts .md .txt .py
DATA_DIR=bench/real_corpus EVAL=none NEAR_DEDUP=1 python bench/bench_pipeline.py
```

| Docs | Chars | Filtered | Exact dups | Near dups | Output | Docs/s | Peak RSS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,177 | 12.0 M | 72 low-alpha + 2 too-long | 0 | 99 | 1,004 | 670–697 | 57–59 MiB |

This is a convenience sample of one public repository, not a public benchmark
and not a claim about web-scale data. It does show that the pipeline handles
real Markdown/Python text (including Chinese docs and code punctuation), and
that near-dedup finds 99 similar documents where exact hashing finds none.
Raw file: `bench/real_pipeline_results.jsonl`.

## Public corpus (WikiText-2)

A real public corpus check, using the raw WikiText-2 training split
(`Salesforce/wikitext`, `wikitext-2-raw-v1`) via the Hugging Face `datasets`
loader:

```bash
python bench/make_hf_corpus.py \
  --dataset Salesforce/wikitext --config wikitext-2-raw-v1 \
  --split train --limit 40000 --min-chars 200 --out-dir bench/public_corpus_full
DATA_DIR=bench/public_corpus_full EVAL=none NEAR_DEDUP=1 python bench/bench_pipeline.py
```

| Corpus | Docs | Chars | Filtered | Exact dups | Near dups | Output | Docs/s | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5k sample | 5,000 | 3.71 M | 4 low-alpha | 0 | 17 | 4,979 | 3,279–3,967 | 65.0–65.3 MiB |
| full train (≥200 chars) | 14,324 | 10.4 M | 6 low-alpha | 0 | 71 | 14,247 | 3,169–4,086 | 79.2–80.2 MiB |

The 14,324 documents are all non-empty rows of the 36,718-row train split with
at least 200 characters. This is a public-corpus engineering check, not a
downstream-quality claim. It confirms that the pipeline runs on real Wikipedia
text and that near-dedup finds repeated/similar documents where exact hashing
finds none (17/5k and 71/14.3k). Raw files:
`bench/public_pipeline_results.jsonl`, `bench/public_full_pipeline_results.jsonl`.
The corpus is downloaded at run time and is not committed.

## Decontamination control (WikiText-2 + GSM8K)

A positive/negative control for the decontamination stage, using real public
data: 2,000 clean WikiText-2 documents as the corpus, 300 GSM8K test questions
as the reference set, and 100 exact + 100 one-word-changed GSM8K questions
injected into the corpus.

```bash
python bench/bench_decontam_control.py \
  --wikitext-corpus bench/public_corpus/corpus.jsonl \
  --out-dir bench/decontam_control --n-eval 300 --n-inject 100 --n-clean 2000
```

| Clean docs | Eval questions | Injected exact | Injected near | Index 13-grams | Precision | Recall | Max clean ratio | Min near ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000 | 300 | 100 | 100 | 10,146 | 1.0 | 1.0 | 0.0 | 0.857 |

The control shows the intended behavior: no clean WikiText document reaches the
0.5 threshold, every exact copy has ratio 1.0, and every one-word-changed copy
stays above 0.857. This is a controlled synthetic injection on real text, not a
measurement of how contaminated a real training corpus is. Raw file:
`bench/decontam_control/result.json`.

## Decontamination threshold sweep

The same WikiText-2 / GSM8K control (2,000 clean docs, 300 eval questions, 100
exact + 100 one-word-changed injections) was run across n-gram sizes and
thresholds:

| n-gram | Threshold | Precision | Recall | Max clean ratio | Min near ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.3 / 0.5 / 0.7 / 0.9 | 1.000 | 1.000 | 0.0204 | 0.933 |
| 13 | 0.3 / 0.5 / 0.7 | 1.000 | 1.000 | 0.000 | 0.857 |
| 13 | 0.9 | 1.000 | 0.980 | 0.000 | 0.857 |

Two observations: 13-grams have zero clean overlap on this corpus while 5-grams
already reach 0.020, and a 0.9 threshold loses 4 of the 100 near copies because
their ratio is 0.857. Thresholds up to 0.7 are equivalent on this controlled
set; the sweep is what shows where the choice starts to matter, not a claim that
one threshold is universally best. Raw file: `bench/decontam_sweep.jsonl`.

## Real-corpus LSH quality (WikiText-2)

`bench/bench_dedup_real.py` repeats the LSH banding evaluation on real
WikiText-2 documents: 200 base documents × exact / one-word / five-word change /
unrelated = 800 pairs, with exact 5-gram Jaccard ≥ 0.7 as ground truth (600
duplicates).

| Bands × rows | S-curve | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: |
| 8 × 16 | 0.878 | 1.000 | 0.948 | 0.973 |
| 12 × 10 | 0.780 | 1.000 | 0.957 | 0.978 |
| 16 × 8 | 0.707 | 1.000 | 0.965 | 0.982 |
| 25 × 5 | 0.525 | 1.000 | 0.982 | 0.991 |

The ordering matches the synthetic set, and all configurations keep precision
at 1.0 because the injected changes are still high-overlap. The 25 × 5 row is
the best on this controlled set, but its lower S-curve threshold can trade
precision for recall on a corpus with genuinely borderline pairs; this is a
sanity check, not a universal recommendation.

## Cross-check against Data-Juicer

To check that the MinHash-LSH implementation finds the same near-duplicate
population as a mature implementation, both were run on the same 13,000
exact-deduplicated documents with 128 permutations, 16 bands × 8 rows and
5-word shingles:

```bash
LIMIT=13000 VARIANT=ours python bench/compare_dj_minhash.py
LIMIT=13000 VARIANT=dj   python bench/compare_dj_minhash.py
```

| Implementation | Removed | Docs/s | Peak RSS |
| --- | ---: | ---: | ---: |
| lab `MinHashLSHDedup` | 2,962 | 12,451 | 79.7 MiB |
| Data-Juicer `document_minhash_deduplicator` | 3,000 | 2,046 | 302.8 MiB |

The removal counts agree within 1.3%. The 38-document difference is consistent
with hash/LSH randomness: the lab hashes shingles with CRC32 and Data-Juicer
uses SHA-1, so borderline pairs can fall on different sides of the band
collision. It is not evidence of a semantic gap. The lab also supports
transitive clustering (`transitive=True`, the default); on this corpus it gives
the same 2,962 removals as first-match because there are no chain cases, but it
is covered by a dedicated chain test.
Throughput and RSS are **not** directly comparable: the Data-Juicer run also
builds an Arrow dataset and runs its `process()` clustering stage. The useful
signal is the near-identical duplicate population, not a speed ranking.
Raw file: `bench/compare_results.jsonl`.

## What this does not prove

- Synthetic corpus only; no real FineWeb/C4 sample yet, no downstream model
  evaluation, no comparison with Data-Juicer or datatrove on the same data.
- Single process only; no Ray/multiprocessing, checkpointing, or sharding.
- Dedup state is in memory; memory grows with the number of unique/kept
  documents (inherent to this design, and documented).
- No tokenizer-based token statistics yet.

## Roadmap

1. Run on a real public corpus (FineWeb / Wikipedia sample) and compare with
   Data-Juicer / datatrove on the same subset.
2. Add checkpoint/resume and shard-level parallelism; measure the scaling curve.
3. Add a token-count stage and a data-mixing sampler.
4. Publish charts and a short design note in the README.

## Trace a sample through release history

The trace command accepts a string ID (or an integer via --integer-id) and
defaults to the current release. Supply repeated --snapshot-sha256 flags to
compare retained releases in the specified order.

~~~bash
python -m curation_lab.cli trace --release runs/release --id sample-001
~~~

Each result includes the release manifest digest and publication provenance.
A matched row includes its zero-based position, hash of the exact published
JSONL bytes, and record. A null match indicates an absent ID. The reader
verifies every shard while streaming it. Duplicate matches stop the trace.
Runtime scales with the size of the selected snapshots.

The end-to-end demo takes the train-actions JSONL produced by STEM Data Lab's
trajectory_audit.py. Run it from this repository with a new output directory.

~~~bash
python -m bench.demo_trajectory_lineage ../stem-data-lab/runs/gsm8k/train-actions.jsonl runs/trajectory-lineage
~~~

In the demo, original GSM8K training row 67 has a repeated verified calculator
action. The two publications contain the same sample ID, text, source revision
and original row. The review metadata moves from pending to reviewed, and the
published row digest changes. The generated trace.json shows both releases
side by side. The review status change is scripted.

### Batch review lookups

Pass --ids-file with a JSON array of stable string or integer IDs to trace
multiple review items. Each verified snapshot is scanned once. Output preserves
ID and snapshot order and contains the same row, digest, provenance and absence
information as individual lookups.

~~~bash
python -m curation_lab.cli trace --release runs/release --ids-file review-ids.json
python -m bench.bench_batch_release_trace ../stem-data-lab/runs/gsm8k/train-actions.jsonl runs/trace-bench
~~~

The [benchmark](results/batch-release-trace.json) published 7,473 GSM8K training
rows in each of two immutable snapshots. Over five alternating local runs,
8 lookups took a median 0.506 s individually and 0.065 s in one batch (7.79x).
32 lookups took 1.969 s and 0.061 s (32.36x). One lookup took about 0.061 s
in either mode. Every benchmark result matched repeated single-ID lookups.
These timings cover verified local filesystem snapshots.

### Review what changed between releases

Run trace-diff for a review queue to compare two manifest digests explicitly.
It reports added, removed, absent, modified, or unchanged records. A separate
moved flag records ordinal changes. Modification means the exact published
JSONL row bytes differ. Each side includes the original row, its hash and the
release's publication provenance.

~~~bash
python -m curation_lab.cli trace-diff --release runs/release --ids-file review-ids.json --before OLD_SHA256 --after NEW_SHA256
~~~

The [GSM8K release comparison](results/release-review-diff.json) uses the two
7,473-row snapshots in the batch trace benchmark. The selected IDs show one
revision with a review status change, one unchanged published row, and one
ID absent from both versions. The benchmark is reproduced with the same
downloaded training split and the deterministic initial audit. Sample IDs
for this comparison can be read from the result's changes array.

### Repair frozen evaluation labels from a trajectory review

Use STEM Data Lab's export_step_review.py on the frozen GSM8K rollout trial.
The bundle pins each artifact by hash. The consumer publishes a baseline
score snapshot and a review assignment release, binds each verdict to that
assignment's ordinal and SHA-256, and rejects stale decisions before publishing
the revised score snapshot. Unreviewed steps keep their original rows.

~~~bash
python -m bench.replay_step_review ../stem-data-lab/runs/frozen-step-review runs/step-repair
~~~

The [before/after report](results/frozen-step-review-repair.json) uses the same
20 frozen rollouts and 21 calculator calls. Five rows carry Codex review
metadata, with label corrections on R03 and R04. Sixteen rows retain their
original bytes. All 21 steps keep their original model outputs, source IDs,
source row hashes and ordering. Two fresh runs produced identical decisions,
reports and snapshot digests.

This is an evaluation-only replay. The 3/5 baseline agreement and 5/5 agreement
after applying the same five labels verify that the repair took effect. They
do not measure generalization or independent reviewer agreement.

### Verify a historical repair without republishing

The verifier independently reconstructs the expected scored rows from a pinned
baseline, the review queue and bound decisions. It checks the repaired
manifest's links and compares every published row byte for byte. A validly
hashed replacement still fails if it changes a record that the decisions
did not authorize.

~~~bash
python -m bench.verify_step_review runs/step-repair --baseline BASELINE_SHA256 --queue QUEUE_SHA256 --repaired REPAIRED_SHA256
~~~

Use the three manifest hashes from the frozen step review report. The verifier
checked all 21 rows from the existing GSM8K repair without generating new model
outputs or publishing a new snapshot.

### Retry a trajectory repair safely

Re-run the same replay command in the same output directory to retry. The
baseline can be read by digest while the replay runs. The scores' current
manifest is replaced only after reconciled rows are written. Replay writers
sharing the output directory serialize publication.

The [retry check](results/review-repair-retry.json) injected a stop after
writing the retained baseline and queue for the same 20 frozen rollouts.
The previously repaired scores remained current during the stop and after
retry. The completed retry reproduced the report and verified all 21
evaluation rows from the original decision set.

### Resolve decisions from an older repaired snapshot

New repaired manifests pin an immutable decision ledger before becoming
current. The verification command above reads that ledger from the selected
snapshot, so it can verify older repairs even when the current score release
has different decisions. For pre-ledger snapshots, the command uses the
original bound-decisions.json file or an explicit --decisions path.

On the [frozen GSM8K replay](results/review-decision-ledger.json), the same
21 steps were published with five decisions and again with only two decisions
as a delivery test. With the convenience file unavailable, both snapshots
resolved their respective ledgers and verified all rows. Reordering and
redelivering the same decisions produced the same newer snapshot.

### Verify a repair on another machine

Export a selected repair into a new directory. The export holds the baseline,
review queue, repaired rows, and the pinned decisions. It verifies the copied
files before making the directory available.

~~~bash
python -m bench.export_step_review runs/step-repair runs/portable-repair --repaired REPAIRED_SHA256
python -m bench.verify_step_review runs/portable-repair --baseline BASELINE_SHA256 --queue QUEUE_SHA256 --repaired REPAIRED_SHA256
~~~

The export prints the manifest hashes for the second command. The portable
directory can be moved to another machine with this checkout installed.

Both releases from the [GSM8K portability check](results/portable-trajectory-repair.json)
verified all 21 scored steps using only their exported files and pinned hashes.
The older release carries its five decisions even after a newer two-decision
release becomes current. Each export contains one decision ledger.

### Trace a label correction to its source

Add `--diagnostics` to the verification command to count pending,
confirmed, corrected, and uncertainty-related steps by the original
scoring reason. Add `--case-id gsm8k-test:1265` to inspect the ordered
steps for that case, including the calculator action and observation,
source row and hash, and the bound review decision when one exists.

The [archived GSM8K audit](results/trajectory-review-drilldown.json) verified
all 21 steps and found two corrections under the original new-action rule.
The original five decisions were made by Codex. This example shows where
the reviewer disagreed with the heuristic on those cases.

### Verify against the original model rollout and dataset

Pass the original [GSM8K test JSONL](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl)
and the frozen STEM run to verify the lineage beyond the portable archive.

~~~bash
python -m bench.verify_step_review runs/portable-repair --baseline BASELINE_SHA256 --queue QUEUE_SHA256 --repaired REPAIRED_SHA256 --source-dataset test.jsonl --source-rollouts runs/gsm8k/rollouts.jsonl
~~~

The verifier checks both input digests, the cited source questions, and all
calculator steps in their original order. Each repaired step must retain
the original action, observation, model text, and baseline scoring fields.
Line endings in rollout JSONL are normalized as in the STEM exporter.

[Results for both archived repairs](results/trajectory-source-verification.json)
verify the same 20 original rollouts and 21 calculator steps.

### Check original sources before publishing a repair

Export the public frozen rollout with
[STEM Data Lab at 53b5876](https://github.com/apex-mochen/stem-data-lab/tree/53b5876c891a8784029372f9e5d1121855b4f22c)
and download the original GSM8K test JSONL linked above. Save it as
`test.jsonl`. Run these commands from the curation checkout.

~~~bash
python ../stem-data-lab/export_step_review.py ../stem-data-lab/results/gsm8k-tool-rollouts runs/frozen-review
python -m bench.replay_step_review runs/frozen-review runs/checked-repair --source-dataset test.jsonl --source-rollouts ../stem-data-lab/results/gsm8k-tool-rollouts/rollouts.jsonl
~~~

When both source options are present, replay validates the input hashes and
every calculator step before writing the baseline, assignment, or repaired
snapshot. A frozen bundle must start with its original heuristic labels.
The CLI prints the digests used by the export and verify commands above.

In the [recorded comparison](results/trajectory-preflight.json), two fresh
checked runs reproduced the existing baseline and repair digests for all 20
rollouts and 21 steps. The five archived Codex decisions corrected two labels
and left 16 steps pending. The portable export re-verified all 21 steps against
the original files. Four invalid inputs were rejected in both a fresh directory
and one with an existing verified repair. They included changed dataset bytes,
rewritten model text with a matching bundle hash, a pre-applied baseline label
change, and a wrong rollout count. Every existing release file was unchanged
after the rejected attempts.

### Import labels from a separate review pass

Use the STEM blind packet and its frozen assignment digest. The label file
maps IDs such as R01 to helpful, unhelpful, or uncertain. The rubric file
and declared reviewer metadata are bound to the new review release. The
import retains its repaired snapshot by digest for review before adoption.

~~~bash
python -m bench.ingest_step_review runs/step-repair --assignments QUEUE_SHA256 --labels labels.json --rubric rubric.md --reviewer REVIEWER_NAME --kind human
~~~

Use the emitted digests to verify or export that repair. The export carries
the original assignments, and verification compares their ordered records
with the reviewer-specific queue.

The [recorded replay](results/ingest-trajectory-review.json) reused the five
existing Codex judgments, with heuristic visibility declared. The emitted
repair verified all 21 calculator steps against the original sources after
export. Independent human labels have yet to be collected.

### Assign every step for a fresh blind review

Export from the checked repair above. Use the original baseline digest and
the [review rubric](docs/TRAJECTORY-RUBRIC.md).

~~~bash
python -m bench.export_blind_step_review runs/checked-repair runs/blind-review.json --baseline BASELINE_SHA256 --source-dataset test.jsonl --source-rollouts ../stem-data-lab/results/gsm8k-tool-rollouts/rollouts.jsonl --rubric docs/TRAJECTORY-RUBRIC.md
~~~

Give the reviewer the packet and rubric. The packet shows each question, its
calculator prefix, the current action, and its result. The order and opaque
IDs are reproducible. The assignment pins the baseline, packet and rubric by
their hashes. Use the printed assignment digest to import the returned labels.

~~~bash
python -m bench.ingest_step_review runs/checked-repair --assignments ASSIGNMENT_SHA256 --labels labels.json --rubric docs/TRAJECTORY-RUBRIC.md --reviewer REVIEWER_NAME --kind human
python -m bench.compare_step_reviews runs/checked-repair --left PRIOR_REPAIR_SHA256 --right NEW_REPAIR_SHA256 --by-step
~~~

Use human for labels authored by a person. The import retains its repair by
digest alongside the active release. Step comparison verifies both repairs
against the same baseline before comparing decisions from different assignments.

The [frozen replay](results/trajectory-blind-assignment.json) assigns all
21 steps across 20 rollouts, including 16 that lacked a prior review ID.
Two exports produced the same packet and assignment hashes. A delivery test
reused the five existing labels, added 16 placeholder labels and verified
every step from a portable export against the original sources. Its coverage
counts show which positions can be compared. Independent judgments are
pending.

### Compare two review passes

~~~bash
python -m bench.compare_step_reviews runs/step-repair --left FIRST_REPAIR_SHA256 --right SECOND_REPAIR_SHA256
~~~

Both repairs must cite the same scored baseline and frozen assignments.
Agreement uses steps with decisions on both sides. The report separately
counts coverage, includes a label-by-label matrix, and gives source
coordinates for each disagreement. No shared decisions produces a null
agreement value.

The [published replay](results/trajectory-review-comparison.json) compares
five- and two-label deliveries from the same Codex review. Two labels are
shared and match, three appear only in the fuller delivery, and 16 steps
are pending in both deliveries. This replay checks coverage accounting.

### Open the trajectory audit dashboard

Download the [self-contained HTML](results/trajectory-audit-dashboard.html)
and open it in a browser. The run includes 2 correct answers, 14 incorrect
answers and 4 cases without a final answer. Filter by final result, tool use,
original scoring rule, or review outcome. Select a case to see the observed
turns, label history, review ID, and source and release hashes.

Start with `gsm8k-test:1265`. The fourth observed turn evaluated `16/6` to
`8/3`. The new-action heuristic labeled it helpful and the five-decision
Codex snapshot corrected it to unhelpful. In the two-decision view it is
pending. For a correct comparison case, filter to Correct and select
`gsm8k-test:1081`. These snapshots use the same frozen model answers and
21 verified calculator steps. They compare review coverage from one AI
reviewer. Human blinded labels are pending.

To regenerate the page, follow the checked replay above using the rollout
directory from the pinned STEM checkout. The second snapshot retains the two
helpful judgments from the original review, a deliberately partial delivery.
Replay it alongside the complete historical snapshot.

~~~bash
src=../stem-data-lab/results/gsm8k-tool-rollouts
python ../stem-data-lab/export_step_review.py "$src" runs/dashboard-bundle
python -m bench.replay_step_review runs/dashboard-bundle runs/dashboard-replay \
  --source-dataset test.jsonl --source-rollouts "$src/rollouts.jsonl"

python - <<'PY'
import json
from pathlib import Path
from curation_lab.trajectory_review import apply_trajectory_reviews

root = Path("runs/dashboard-replay")
report = json.loads((root / "report.json").read_bytes())
decisions = json.loads((root / "bound-decisions.json").read_bytes())
partial, _ = apply_trajectory_reviews(
    root / "scores",
    [row for row in decisions if row["verdict"] == "helpful"],
    queue=root / "review",
    queue_sha256=report["after"]["provenance"]["queue_sha256"],
    baseline_sha256=report["before"]["manifest_sha256"],
    activate=False,
)
print(report["after"]["manifest_sha256"], partial)
PY

python -m bench.render_trajectory_dashboard runs/dashboard-replay runs/dashboard.html \
  --repair 327e0749ae859a73498806b8f63ef6fdfbff138ea5f43397d9a9bb98d3cda942 \
  --repair 0199295b48d705770abe8c6956c52ebd51a9f7a7d1c1e6a4b1b3ff8a44f17d13 \
  --dataset test.jsonl --rollouts "$src/rollouts.jsonl" --summary "$src/summary.json"
~~~

The renderer checks the pinned baseline, review queue, decision ledger,
repaired rows and original sources before writing. Rebuilding from new
release directories reproduced the published HTML byte for byte.
