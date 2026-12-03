"""Compare repeated ID lookups with one verified scan per release snapshot."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from curation_lab.release import ReleaseWriter, trace_release_sample, trace_release_samples


def run(input_path, output, repeats):
    raw = input_path.read_bytes()
    cases = [json.loads(line) for line in raw.splitlines()]
    if any(case["source"]["split"] != "train" for case in cases):
        raise ValueError("use the STEM Data Lab training split audit")
    rows = {
        case["id"]: {"id": case["id"], "source": case["source"], "text": case["question"] + "\n" + case["answer"]}
        for case in cases
    }
    ids = list(rows)[:: max(1, len(rows) // 31)][:31] + ["absent-sample"]
    pins = []
    for revision in ("raw", "reviewed"):
        with ReleaseWriter(output, 1024, {"revision": revision}) as writer:
            for sample_id, row in rows.items():
                if revision == "reviewed" and sample_id == ids[0]:
                    row = {**row, "review": "reviewed"}
                writer.write(json.dumps(row, ensure_ascii=False) + "\n")
        pins.append(hashlib.sha256((output / "manifest.json").read_bytes()).hexdigest())

    timings = {}
    for size in (1, 8, 32):
        selected = ids[-size:]

        def sequential():
            return [trace_release_sample(output, sample_id, snapshots=pins) for sample_id in selected]

        def batched():
            return trace_release_samples(output, selected, snapshots=pins)

        expected = sequential()
        measurements = {"single": [], "batch": []}
        methods = (("single", sequential), ("batch", batched))
        for index in range(repeats):
            for name, method in methods if index % 2 == 0 else reversed(methods):
                start = time.perf_counter()
                actual = method()
                measurements[name].append(round(time.perf_counter() - start, 6))
                if actual != expected:
                    raise AssertionError("result differs from repeated single-ID lookup")
        medians = {mode: statistics.median(values) for mode, values in measurements.items()}
        timings[size] = {
            "seconds": measurements,
            "median_seconds": medians,
            "speedup": round(medians["single"] / medians["batch"], 2),
        }

    return {
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "input_records": len(cases),
        "published_rows_per_snapshot": len(rows),
        "snapshots": pins,
        "repeats": repeats,
        "timings": timings,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("release", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    print(json.dumps(run(args.audit, args.release, args.repeats), indent=2))
