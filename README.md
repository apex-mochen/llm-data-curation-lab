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

The [STEM Data Lab walkthrough](https://github.com/apex-mochen/stem-data-lab/blob/f45752f034265df8415bb9d0f19defe2f9956430/README.md#replay-a-model-error-and-training-data-repair) replays one archived evaluation disagreement through a simulated review, two historical training packs and four verified exports. It links the repaired examples to their original GSM8K rollouts and checks that changing a prompt under an existing ID is rejected.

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


### Trace a paired model review to its training packs

`comparison_lineage` stages a checksummed paired evaluation bundle as a versioned comparison. It keeps the reviewer-facing questions and A/B responses apart from references, arm labels, adapter digests and ordered training packs. The comparison manifest pins all child releases. Use that manifest digest when revisiting a case after newer versions have been staged.

```bash
python -m curation_lab.comparison_lineage stage bundle.json runs/comparison \
  --bundle-sha256 "$BUNDLE_SHA256"
python -m curation_lab.comparison_lineage trace runs/comparison "$REVIEW_ID" \
  --snapshot "$COMPARISON_SHA256" --training-id "$TRAINING_ID"
```

Tracing returns both prediction and adapter identities, ordered pack membership, and the source row for any requested training ID in both snapshots. Give a blind reviewer only the `blind` release. The evidence records which training pack produced each response and which samples changed across packs. It does not identify a training example as the cause of an individual prediction.

The [STEM Data Lab refill comparison](https://github.com/apex-mochen/stem-data-lab/tree/a833f4909cfecb18b033fdd1594c6cbcb9ba4eea/experiments/ade-matched-llamafactory/refill/sft) supplied 16 changed-outcome cases and eight controls. Two independent staging runs yielded the same comparison digest and verified the 48 evaluation-to-run links and 35 training sources. The records contain automated evaluation outcomes. Independent human judgments are still pending.

### Archive returned A/B verdicts

Export a packet for a specific reviewer and comparison, then fill either response verdict while leaving the question, outputs, and assignment hashes intact. A `null` verdict records an open response. Pass the previous receipt to extend a partial return. The publisher rejects conflicting verdicts and stale updates, and retrying the same completed update yields the same digest.

```bash
python -m curation_lab.comparison_feedback runs/comparison \
  --comparison "$COMPARISON_SHA256" --reviewer "$REVIEWER_ID" --source human export blind.json
python -m curation_lab.comparison_feedback runs/comparison \
  --comparison "$COMPARISON_SHA256" --reviewer "$REVIEWER_ID" --source human apply part-one.json
python -m curation_lab.comparison_feedback runs/comparison \
  --comparison "$COMPARISON_SHA256" --reviewer "$REVIEWER_ID" --source human \
  apply part-two.json --extend "$FIRST_RECEIPT_SHA256"
python -m curation_lab.comparison_feedback runs/comparison \
  --comparison "$COMPARISON_SHA256" --reviewer "$REVIEWER_ID" --source human \
  trace "$REVIEW_ID" --receipt "$RECEIPT_SHA256" --training-id "$TRAINING_ID"
```

The trace shows each returned judgement alongside the recorded model score and the pinned training lineage. Each source and reviewer has a separate receipt history. Use `--source simulation` for validation runs. The source records the origin declared by the submitter. A receipt does not change the original scores or training data.

### Stage a blind queue from a controlled feedback replay

The [STEM Data Lab intervention](https://github.com/apex-mochen/stem-data-lab/blob/bfdd022c57bf25fe080e7c4d4f2da75781863a52/README.md#can-a-valid-tool-response-carry-the-wrong-number)
runs the same calculator action with exact, incorrect and withheld feedback.
Pin its published JSONL by SHA-256 to carry the evidence into this project.

~~~bash
python -m curation_lab.feedback_review trials.jsonl runs/feedback-review \
  --trials-sha256 54185b69007c9c023b5d06915c4180daec064c1f99ea52987d137271747eebfd \
  --reviewer independent-review-pending
~~~

Use the reported review snapshot to open the assignment release. The
reviewer sees the problem, preceding actions, selected action and exact
calculator result. Branch outcomes, target answers and injected values
are absent from the assignment. The source row and exact trial-line
digest support later evidence lookup. Assignment IDs and SHA-256 let a
receipt cite the specific material reviewed. The staged scores are
retained for evaluation and do not replace any active repaired snapshot.

The [replay receipt](results/calculator-feedback-review.json) records
34 pending assignments and identical manifests from three stagings,
including a fresh fetch of the published STEM commit. No independent
decisions have been applied. A separate delivery test applied two
simulated receipt sets to the same source, verified 34 rows in each
historical snapshot and verified that restaging did not replace the
current repaired scores. In the two-receipt control, the other 32 rows
remained byte-for-byte identical. The simulated labels were excluded
from the pending queue.

### Exchange a blind packet with a reviewer

Export the portable packet using the queue digest reported by the staging
command. It contains the question, preceding actions, calculator action and
result. The source row, target answer and branch outcomes stay in the pinned
evidence. The reviewer only edits the "verdict" fields. An untouched field is
pending, and an explicit "uncertain" is a completed judgment.

~~~bash
python -m curation_lab.feedback_packet runs/feedback-review --snapshot QUEUE_SHA256 export blind.json
python -m curation_lab.feedback_packet runs/feedback-review --snapshot QUEUE_SHA256 apply returned.json
~~~

Use the same packet for cumulative verdicts. Each successful import creates
a scored version from the complete set of verdicts in that packet. The
importer checks the displayed material against the original assignments and
binds each verdict to the exact assignment digest before publication.
Reapplying an identical packet produces the same version. The existing
snapshot verifier accepts the three digests printed by "apply".

The [real-trajectory replay](results/portable-feedback-review.json) exported
two byte-identical 34-item packets. Applying two simulated verdicts twice
produced the same score version. Independent snapshot verification checked
every row and found changes only at the two reviewed ordinals. Editing a
question in the returned file was rejected, leaving the current version
unchanged. This run collected zero independent verdicts.


### Apply partial feedback packets together

Pass all packets returned for the same frozen assignment in one command.
The score release records the union of verdicts from those files.
Reordered packets and exact duplicate verdicts yield the same version.
A conflicting verdict or change to reviewed material rejects the complete
batch before the score pointer or decision ledger changes.

~~~bash
python -m curation_lab.feedback_packet runs/feedback-review --snapshot QUEUE_SHA256 apply part-a.json part-b.json part-c.json
~~~

The [batch replay receipt](results/batch-feedback-review-packets.json)
records the same 34 real feedback trials. Three simulated partial
returns produced eight verdicts and left the other 26 rows byte-identical
to the baseline. Reordering, duplicating a return, and including a blank
packet reproduced the same repaired digest. A conflicting verdict and an
edited question both left the published version unchanged. This delivery
test collected zero independent verdicts.

### Extend a published review when packets arrive separately

For staggered returns, pass the current **score manifest digest** to
`apply --extend`. The first upload can pin the staged baseline digest.
After that, each successful upload prints `repaired_sha256`, the digest
to use when the next packet arrives.

~~~bash
python -m curation_lab.feedback_packet runs/feedback-review --snapshot QUEUE_SHA256 apply part-a.json --extend BASELINE_SHA256
python -m curation_lab.feedback_packet runs/feedback-review --snapshot QUEUE_SHA256 apply part-b.json --extend FIRST_REPAIRED_SHA256
~~~

The importer verifies the previous score version and its pinned decision
ledger, then merges the new verdicts under the same frozen queue. Before
activating the result it checks the parent digest again under the local
publication lock. If another upload advanced the pointer, read the SHA-256
of `scores/manifest.json` and retry with that digest. A conflicting verdict
still fails. An accepted incremental release has the same digest as applying
the same set of verdicts together. Previous score versions remain readable
by their original digests.

The [incremental replay receipt](results/incremental-feedback-review.json)
uses [34 recorded calculator-feedback trials](https://github.com/apex-mochen/stem-data-lab/blob/bfdd022c57bf25fe080e7c4d4f2da75781863a52/results/gsm8k-calculator-feedback-integrity/trials.jsonl).
Two concurrent uploads used the same parent in both delivery orders. In
each round, one published and the other refreshed its parent and retried.
The final snapshot matched the one-shot import of all eight simulated
verdicts. The verifier read all 34 rows and the original partial snapshot.
The replay collected zero independent verdicts.

~~~bash
python bench/replay_incremental_feedback.py trials.jsonl runs/incremental-replay
~~~

### Stage a teacher-supported training repair

Use `curation_lab.training_repair` to stage a training-pack candidate from a
pinned teacher-reference snapshot. Supply explicit training IDs and a complete
paired-review receipt. The review locates the comparison that motivated the
work. The teacher reference supplies the evidence for each edit. The two forms
of evidence are recorded separately.

```bash
python -m curation_lab.training_repair releases stage teacher/repairs \
  --comparison COMPARISON_SHA --receipt RECEIPT_SHA --reviewer REVIEWER \
  --source simulation --review-id PAIR_ID --arm clean \
  --teacher-snapshot TEACHER_SHA TRAINING_ID

python -m curation_lab.training_repair releases trace teacher/repairs \
  --candidate CANDIDATE_SHA TRAINING_ID
```

The candidate keeps the training IDs and their order. It rechecks calculator
results, attaches only intermediate observations to the prompt, and corrects
an answer-only target when the previous answer and the teacher reference agree
with the corresponding source records. The original training pack and its
evaluation evidence stay available by digest. Training candidates require
explicit adoption by a consumer.

Tracing uses the pinned review receipt to verify the parent training arm. The
sample must occupy the same position in both snapshots. For a changed row,
the trace reconstructs the full record from the original row and teacher
evidence, including source metadata and training-content digests.

The [GSM8K repair trace replay](results/training-repair-trace.json) covers both
24-row packs from the [archived STEM comparison](https://github.com/apex-mochen/stem-data-lab/tree/2f80e6838c68f444d1f4b279162ca612b954d208/experiments/ade-matched-llamafactory/refill/sft).
Generate the comparison directory and `repair-replay.json` with STEM's
`replay_training_repair.py`, then replay the trace against the same teacher
release.

```bash
python -m bench.replay_training_repair_trace --comparison REPLAY/feedback/one-shot \
  --teacher TEACHER/repairs --reference REPLAY/repair-replay.json --output TRACE_REPLAY
```

### Trace a batch of repaired training samples

Ask for several IDs when reviewing the same candidate. The command returns one
trace per ID in the requested order. It verifies one scan per training snapshot
and shares the paired review and teacher evidence across the lookup.

```bash
python -m curation_lab.training_repair COMPARISON trace-many TEACHER/repairs \
  --candidate CANDIDATE_SHA first-id second-id
```

Use `verify` before training to check every ordered row in the pack.

The [batch replay](results/training-repair-batch.json) used the two archived
24-row GSM8K packs and five paired Windows CPU runs. All 48 traces matched the
prior singleton implementation, including nine teacher-backed repairs. The
clean pack went from 262.17 to 11.48 ms and the refill pack from 271.88 to
11.90 ms. Verified shard bytes across the two lookups went from 11,252,508 to
434,950. These timings cover in-process lookups on existing replay data and use
the original simulated review receipts.

Run the benchmark with the same comparison root and teacher release as the
training repair replay. Supply `curation_lab/training_repair.py` from
`7640bed52a4469da699d562fbe1b6ce05bad0f63` as `PREVIOUS_PY`.

```bash
python -m bench.benchmark_training_repair_batch --comparison REPLAY/feedback/one-shot \
  --teacher TEACHER/repairs --reference REPLAY/repair-replay.json \
  --previous PREVIOUS_PY --output batch-replay.json
```

### Verify an entire repaired training pack

Before handing a staged repair to a trainer, verify every ordered row against
its reviewed parent and the pinned teacher evidence.

```bash
python -m curation_lab.training_repair COMPARISON verify TEACHER/repairs \
  --candidate CANDIDATE_SHA256
```

The command streams both snapshots and emits a receipt only after every row
passes. Changed rows must match the teacher-backed reconstruction. The receipt
includes the unchanged row count and identifies which rows and training targets
were repaired. For a handoff, retain the JSON result from `stage` separately
from the training data and pass `--stage-receipt stage.json` to `verify`. The
command checks the candidate and source versions, the review context, and the
exact sets of changed rows and targets against that receipt. It returns a SHA-256
of the checked receipt fields. Existing snapshots can be verified the same way
using their original staging receipts.

The [whole-pack replay](results/whole-pack-repair-verification.json) checked
48 rows across the two archived GSM8K packs, including nine repairs. It
rejected four releases where the selected sample still traced successfully but
another row had changed, moved, disappeared or been inserted. The replay uses
recorded simulated review receipts. Add `--verify-all` to the benchmark above
to reproduce both checks.

### Trace calculator observation repairs

The [controlled arithmetic replay](https://github.com/apex-mochen/stem-data-lab/tree/620b0baac01c6552bb77df3e1b9839e8c62ae3f1/experiments/ade-trajectory-selection#calculator-observation-verification-and-repair-replay) uses 17 real calculator steps
and paired changes to their numeric observations. Exact rational verification
routes the changed observations to a source-backed repair. Two independent
publications recreate the before and after snapshot digests. The 17 original
rows remain byte-identical, 17 controlled observations are restored, and no
row positions change. The records remain evaluation fixtures, with semantic
review separately tracked and training eligibility disabled.

[Snapshot and source lineage receipt](results/calculator-observation-replay.json).

### Verify rendered calculator observations before semantic review

`curation_lab.feedback_review` now publishes an `observation-evidence` snapshot
with the same pinned input and baseline digest. It checks the feedback text
shown to the model using exact rational arithmetic, alongside the separate
blinded review assignments. A `mismatch` identifies conflicting numeric
feedback. A `withheld` result or a `needs_review` result stays distinct from
an incorrect observed number. The evidence release is evaluation-only and
contains no human verdicts.

The [recorded feedback replay](results/calculator-feedback-observations.json)
checks all 102 first-observation branches from 34 GSM8K trials. It finds 34
matches, 34 mismatches and 34 withheld results. Independent publications
reproduce the evidence digest and preserve the baseline and blind packet.
The receipt gives the `observation_evidence_sha256` required to read the
auxiliary release by digest.

### Trace a fixed-budget ADE selection to its source

The [OpenThoughts selection replay](https://github.com/apex-mochen/stem-data-lab/tree/12173774fae7852e25f991c6a35c658a2f7fd672/experiments/ade-native-token-budget#exact-budget-selection-on-openthoughts)
produces two ordered training selections per seed. Curation Lab publishes
each arm by digest and links every selected ID to its original Parquet row,
the exact pool record, and the native input-and-label fingerprint.

The [replay receipt](results/ade-selection-lineage.json) covers 2,304 ordered
records across three seeds. Each seed keeps 372 rows at their original
positions, removes 12 rows, and adds 12 rows. The input and supervised
token totals, length distribution, and per-example padding estimate match.
Two independent publications reproduced every snapshot digest. The
published comparison contains provenance and hashes for the six packs.

Prepare the pinned source, token audit, selection manifest, and Linux handoff
receipt using the linked replay. Copy them into `BUNDLE` as `pool.jsonl`,
`input.json`, `rows.jsonl`, `matched.json`, and `native.json`. Use the
[frozen checksums](results/ade-selection-lineage-inputs.json) as
`BUNDLE/bundle.json`.

```bash
python -m curation_lab.ade_selection stage BUNDLE releases \
  --bundle-sha256 dc439093aa72f6009b8f76d21c1832351b0b6519fc28bf7210a682a0d6640bea

python -m curation_lab.ade_selection trace releases \
  --snapshot 5b3d25ca67bea2d616d975efb8ef27a5d35c7cf06083a577800f8d96bdda1652 \
  --seed 13 --id openthoughts-1027 --id openthoughts-0032
```

To replay and verify both publications, run
`python -m bench.replay_ade_selection BUNDLE runs/ade-lineage --bundle-sha256 BUNDLE_SHA`.

### Stage a syntax repair against the verified selection

The [Python label audit](https://github.com/apex-mochen/stem-data-lab/tree/39274d84db0493389d30efc6b9e531ca267f81d0/experiments/ade-native-token-budget#check-python-syntax-in-retained-labels)
found one invalid Python target in the seed-27 matched pack. The new
candidate changes exactly two selection positions and keeps the token and
label budgets. Curation Lab reuses the existing parent pack by digest.
It checks the parent order and the Engine data and label fingerprints
before publishing the repair. The parent comparison remains readable.

Stage the original comparison in `releases` first. Copy the generated
`syntax-repair.json` into the repair bundle as `matched.json`, the syntax
audit as `syntax-audit.json`, and the native repair handoff receipt as
`native.json`. Reuse the original pool, source map, and row receipts.
Use the [syntax repair pins](results/ade-syntax-repair-inputs.json) as
`bundle.json`.

```bash
python -m curation_lab.ade_selection stage REPAIR_BUNDLE releases \
  --bundle-sha256 3d9d33d8a8fdc941fd3f8c9c1053a6f461a80386fee0f7e814688e0f9dbdd764

python -m curation_lab.ade_selection trace releases \
  --snapshot fd018030aa5da2795517c6f499a53385f54be52a1947eea528b15f7c49f13695 \
  --seed 27
```

The [native pack and snapshot receipt](results/ade-syntax-repair.json)
records the old and new pack digests and the exchanged IDs.

### Open the source record for a changed example

Pass the original OpenThoughts Parquet shard to the trace command. The
command uses the source digest stored in the two training snapshots, reads
the relevant row groups, and verifies that the normalized source row
reproduces the recorded pool record. Each matching case receives its raw
source and normalized conversations alongside the versioned training
positions and fingerprints. Omit `--source-shard` for the compact trace.
The source option uses the `review` dependency extra.

```bash
python -m curation_lab.ade_selection trace releases \
  --snapshot fd018030aa5da2795517c6f499a53385f54be52a1947eea528b15f7c49f13695 \
  --seed 27 --id openthoughts-1174 --id openthoughts-3646 \
  --source-shard "$SHARD"
```

In this repair, `openthoughts-3646` takes the zero-based training position
111 of `openthoughts-1174`. Both originals can be read from their pinned
Parquet rows. The [replay receipt](results/ade-source-drilldown.json) covers
3,072 historical training positions and 1,054 distinct source records across
the original and repaired packs. Both independent publications produced the
same source and pool results.

```bash
python -m bench.replay_ade_source releases "$SHARD" BUNDLE/pool.jsonl BUNDLE/input.json
```

### Trace several selections from one Parquet shard

Use `trace-many` to check several seeds or snapshot versions together. It
requires a shared source shard and pool. The command hashes the shard once,
reads the union of requested source rows, and checks every normalized record
against its own historical fingerprint. Reports preserve request order and
include the same positions and source evidence as individual traces.

Save the comparison requests in `trace-requests.json`.

```json
[
  {"snapshot_sha256": "5b3d25ca67bea2d616d975efb8ef27a5d35c7cf06083a577800f8d96bdda1652", "seed": "27"},
  {"snapshot_sha256": "fd018030aa5da2795517c6f499a53385f54be52a1947eea528b15f7c49f13695", "seed": "27", "sample_ids": ["openthoughts-1174", "openthoughts-3646"]}
]
```

```bash
python -m curation_lab.ade_selection trace-many releases trace-requests.json --source-shard "$SHARD"
```

Omit `sample_ids` to trace the declared exchanges for that comparison. A
source or pool mismatch fails the entire request before any report is printed.

The CLI verifies the full batch before writing the formatted JSON in chunks.
With the three original OpenThoughts seeds repeated to 12 requests, the
339 MB response matched byte for byte. Median peak working set fell from
1,280 to 315 MiB and startup-to-exit time fell from 3.23 to 2.58 seconds
over three alternating pairs on Windows. The 12-request case was replayed
against a second independently published copy of the same releases.

```bash
python -m bench.replay_ade_trace_stdout "$BASELINE" "$CANDIDATE" releases stage-receipt.json "$SHARD" replay-out
```

Use the receipt from `ade_selection stage`, the Parquet shard it pins, and
the `bench` and `review` extras. [Raw CLI metrics](results/ade-trace-stdout.json)

On the frozen OpenThoughts comparison and syntax repair, four reports
covering 3,072 historical training positions and 1,054 distinct source rows
were byte-identical to sequential tracing. Across three paired Windows CPU
runs the median end-to-end time was 3.33 seconds sequentially and 1.89 seconds
in a batch. The digest pass read 1,000,451,380 bytes sequentially and
250,112,845 bytes in a batch. Median peak working set was 369.94 MiB and
312.05 MiB respectively. The [paired measurements](results/ade-source-batch.json)
include fresh process startup, the source verification and trace, JSON output,
and its final digest. The source shard and releases were local files.

```bash
python -m bench.replay_ade_source_batch \
  --baseline "$BASELINE" --candidate "$CANDIDATE" \
  --releases releases --shard "$SHARD" --results results \
  --out runs/ade-source-batch --pairs 3
```
