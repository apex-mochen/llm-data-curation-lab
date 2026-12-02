# Deliver a versioned human-review queue

A review team may split a ranked contamination queue among workers and receive duplicate or out-of-order results. Each exported assignment here carries its zero-based queue ordinal, the scored document and its selection reasons. It is a pending human-review assignment. Training eligibility still requires a separate decision.

### Publish

```sh
python -m pip install -e '.[review]'
curation-lab publish-review --queue queue.parquet --scored-manifest scores.json \
  --expected-queue-sha256 "$UPSTREAM_QUEUE_SHA256" \
  --expected-scored-manifest-sha256 "$UPSTREAM_SCORED_MANIFEST_SHA256" \
  --output review-release --shard-rows 64
```

The command accepts one explained Data-Juicer Parquet queue, UTF-8 JSON-compatible payloads with finite numbers and an ordered v1 scored-shard manifest. Each selected record must carry a unique string or integer ID. Use `--id-key` if the column is named differently. Source paths resolve relative to the scored manifest.

For a handoff, obtain both expected SHA-256 digests through a trusted producer receipt. The queue pin detects a changed winning occurrence even if two occurrences share the same ID and suite. The scored-manifest pin checks the exact manifest bytes before reading the queue or opening any scored shard. It binds the ordered source collection, including shards that contribute zero selected records. Changes in JSON whitespace or line endings also require a new receipt. A digest calculated from the inbound copy identifies that copy; independent producer digests let the consumer verify what the producer intended to deliver. Either pin is optional for local use.

Before publication the adapter hashes every scored shard, verifies its row count and checks that each cited shard, row group and row points to an occurrence of the selected ID. It compares the exported payload, including all suite scores, against the cited occurrences. Different occurrences of the same ID can legitimately earn different seats. At least one occurrence must match the selected representative in full. The upstream selector determines which suite or group earns a seat. The adapter preserves those labels and their original order.

The returned snapshot digest identifies the ordered release manifest. Its provenance records the input queue digest, the scored-manifest digest and the digest and row count of every scored shard. Retain the original scored manifest and Parquet files for later evidence lookup. The existing content-addressed publication mechanism keeps previous snapshots available and installs a new manifest only after successful completion.

### Read, retry and reassemble

```sh
curation-lab read --release review-release --snapshot-sha256 "$SNAPSHOT" --rank 0 --world-size 4 --partition rows
```

Workers can also use `ReleaseReader` directly, saving its checkpoint on interruption. Transport the original JSONL bytes. Distribution order, task completion order and exact redelivery do not determine the final order.

```python
from curation_lab.review import restore_review_order

ordered_lines = restore_review_order("review-release", delivered_lines, snapshot_sha256=snapshot)
```

The collector keeps one line per original ordinal and checks the complete ordered corpus digest in the pinned release. It rejects gaps, out-of-range ordinals, conflicting redeliveries and payloads that differ from the snapshot. Store human labels or reviewer notes separately, keyed by snapshot and ordinal. Collection memory is proportional to the selected queue. Publication additionally reads all scored-shard bytes for verification and decodes the Parquet row groups that contain evidence.

### Ray Data replay

Six inputs came from the upstream three-layout group-routing replay, one baseline and candidate queue for each layout. Their original review budgets were 319 across three benchmark suites. The driver verifies the public input queue checksum and scored manifest before each publication. It uses a shared local filesystem and real Ray Data `map_batches` tasks with two CPUs. Each run reads four contiguous rank partitions, deliberately submits rank 1 twice and emits each partition in reverse. A separate rank throws once; the successful retry must have the same Ray task ID.

| Input layout | Published snapshots for baseline and candidate | Reasons per queue | Received → ordered rows | Publish including source verification (s), baseline / candidate | Ray Data read including failure/retry (s), baseline / candidate |
| --- | --- | ---: | ---: | ---: | ---: |
| Original three source labels | `accfbd71` / `accfbd71` | 368 | 399 → 319 | 0.049 / 0.062 | 1.727 / 0.958 |
| Simulated source buckets, partitioned | `2d5df760` / `2d5df760` | 387 | 399 → 319 | 0.081 / 0.084 | 0.873 / 0.911 |
| Same buckets, interleaved | `f42a69ae` / `f42a69ae` | 387 | 399 → 319 | 0.077 / 0.054 | 0.956 / 0.917 |

All 2,394 delivered rows across the six runs reconstructed 1,914 assignments. For each run, every original field and ordinal matched, including nested scores and reason coordinates. The ordered ID and reason digests also matched the upstream full-sort receipts. The six runs recorded 395–396 adjacent backward ordinal steps before reassembly, two distinct Ray workers each and 80 rows recovered from the retried task each time. The separate duplicate submission delivered 80 identical rows a second time. The ordered collector took 2.6–8.0 ms per queue. Cluster startup took 1.841 s and shutdown took 0.357 s. These single-run timings describe the local delivery path, including first-dataset initialization and injected failure. The experiment measures lineage and retry correctness, with no human accuracy labels.

Reproduce the upstream inputs first, keeping both the generated working directory and its public `results.json`. Install Ray Data in the same environment and run the driver from the project root. The measured environment used Python 3.12.14, Ray 2.52.0, pandas 2.3.3 and PyArrow 26.0.1. Codex executed this downstream replay. [Upstream inputs and generation commands](https://github.com/apex-mochen/data-juicer/tree/f30390e79ece567585d5733453221e7c584e3f4e/benchmarks/contamination_ngram/group-routing) · [Per-run receipts and timings](../bench/review_delivery_results.json)

```sh
python -m pip install -e '.[review]' 'ray[data]==2.52.0' 'pandas==2.3.3' 'pyarrow==26.0.1'
python bench/bench_review_delivery.py group-routing-work group-routing/results.json delivery-work --report replay.json
```

### Replaying a changed scored manifest

The source-receipt replay reads the previously published SHA-256 values and snapshots for the same three layouts, each with 35,189 scored rows. With both producer pins, all three restored their original snapshots. All 957 assignments matched their input records and original ordered JSONL digests, including ordinals, nested suite scores and citation coordinates. [Original independent receipts](../bench/review_delivery_results.json)

For each layout the replay then appended a correctly checksummed copy of one scored shard under a fresh name, keeping the original queue file and every citation. A control publication with only the queue pin accepted the enlarged manifest and produced identical assignments under a new snapshot. With both pins, the publisher rejected each substitution. Each prior release manifest was byte-identical after rejection and could still be read by the original snapshot ID. This checks review lineage. Evaluating the accuracy of the contamination decisions requires separate labels. [Results for all three layouts](../bench/review_source_pin_results.json)

Use the same `group-routing-work` directory prepared above and the project's `review` extra. This check runs locally and uses temporary directories for the alternate manifests and releases.

```sh
python bench/bench_review_source_pin.py group-routing-work --report source-pin-replay.json
```

### Reconcile reviewer verdicts

Give each reviewer the exact assignment line and the pinned snapshot digest. Record the hex SHA-256 of the full JSONL line, including its newline. A decision carries the snapshot, ordinal, assignment digest and one of `same_problem`, `same_template`, `different` or `unsure`. Keep reviewer identities and notes in the review system.

```sh
curation-lab reconcile-review --release review-release --snapshot-sha256 "$SNAPSHOT" \
  --decisions submitted-verdicts.jsonl > reconciled.json
```

The command verifies the whole pinned queue before producing the report. Repeated deliveries of the same verdict collapse to one. A conflicting verdict, foreign snapshot or changed assignment aborts the command. The report lists every ordinal in queue order. A missing verdict remains pending and an explicit `unsure` stays visible. Any training exclusion policy can consume this report after the review team resolves disagreements.

The replay consumed six existing 319-assignment releases. Each run reconstructed 160 simulated verdicts from 200 out-of-order deliveries, with 159 still pending. Across the runs, all 18 injected invalid submissions were rejected. Local reconciliation, including reading and verifying the release, took 4.8–5.7 ms per run. These simulated verdicts test delivery and reconciliation. [Per-release receipts](../bench/review_reconcile_results.json)

```sh
python bench/bench_reconcile_review.py delivery-work --report review-reconcile.json
```
