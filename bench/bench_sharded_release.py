"""Replay a rooted GSM8K training release and an interrupted publication."""

import argparse
import hashlib
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict

import psutil

from curation_lab.cli import main as curate
from curation_lab.pipeline import PipelineConfig
from curation_lab.release import ReleaseWriter, verify_release


REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
RAW_SHA = {
    "train": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
SHARD_ROWS = 256
CLI = [sys.executable, "-m", "curation_lab.cli"]
BENCH = [sys.executable, "-m", "bench.bench_sharded_release"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(cache, work):
    parts = {}
    cache.mkdir(parents=True, exist_ok=True)
    for name, checksum in RAW_SHA.items():
        path = cache / f"{name}.jsonl"
        if not path.exists():
            url = f"https://raw.githubusercontent.com/openai/grade-school-math/{REVISION}/grade_school_math/data/{name}.jsonl"
            with urllib.request.urlopen(url, timeout=90) as response:
                path.write_bytes(response.read())
        data = path.read_bytes()
        if sha(data) != checksum:
            raise ValueError(f"source checksum mismatch for {name}")
        parts[name] = [
            {"id": f"{name}-{i}", "text": row["question"] + "\n" + row["answer"]}
            for i, row in enumerate(map(json.loads, data.splitlines()))
        ]
    training = parts["train"] + parts["train"][:64] + parts["test"][:64]
    for name, rows in (("input", training), ("eval", parts["test"])):
        with (work / f"{name}.jsonl").open("wb") as stream:
            for row in rows:
                stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
    return len(training)


def command(work, destination):
    return [
        "run",
        "--input",
        str(work / "input.jsonl"),
        "--eval",
        str(work / "eval.jsonl"),
        "--no-near-dedup",
        "--output",
        str(destination),
    ]


def fixture_provenance(work):
    # The prepared fixtures are canonical UTF-8/LF, including the final newline.
    provenance = {"config": asdict(PipelineConfig(near_dedup=False)), "limit": None}
    for name, key in (("input", "consumed_input_utf8_sha256"), ("eval", "eval_utf8_sha256")):
        digest = hashlib.sha256()
        with (work / f"{name}.jsonl").open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        provenance[key] = digest.hexdigest()
    return provenance


def baseline(work, destination):
    mono = destination.with_suffix(".jsonl")
    curate(command(work, mono))
    provenance = fixture_provenance(work)
    with mono.open(encoding="utf-8") as stream, ReleaseWriter(destination, SHARD_ROWS, provenance) as shards:
        for line in stream:
            shards.write(line)


def timed(cmd, log, expected=0):
    started = time.perf_counter()
    peak = 0
    with log.open("wb") as out, subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT) as process:
        observed = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                rss = 0
                for member in [observed, *observed.children(recursive=True)]:
                    try:
                        rss += member.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak = max(peak, rss)
            except psutil.NoSuchProcess:
                break
            time.sleep(0.005)
        rc = process.wait()
    seconds = time.perf_counter() - started
    if rc != expected:
        raise RuntimeError(f"exit {rc}: {log.read_text(encoding='utf-8', errors='replace')[-1000:]}")
    return {"seconds": seconds, "sampled_peak_rss_bytes": peak}


def benchmark(args):
    work = args.output.resolve()
    work.mkdir(parents=True)
    total = prepare(args.cache.resolve(), work)
    provenance = fixture_provenance(work)
    trials = []
    gold_rows = gold_receipt = gold_counts = None
    for pair in range(args.pairs):
        order = ["two_pass", "direct"] if pair % 2 == 0 else ["direct", "two_pass"]
        trial = {"pair": pair + 1, "order": order}
        for method in order:
            root = work / f"pair-{pair}-{method}"
            log = root.with_suffix(".log")
            cmd = [*BENCH, "_baseline" if method == "two_pass" else "_direct", str(work), str(root)]
            trial[method] = timed(cmd, log)
            check = verify_release(root)
            receipt = json.loads((root / "manifest.json").read_bytes())
            stats = json.loads(log.read_bytes())
            counts = {
                k: stats[k]
                for k in ("input", "output", "filtered", "near_duplicates", "exact_duplicates", "contaminated")
            }
            if method == "two_pass":
                # Independently check the legacy writer's full records and original order.
                logical = root.with_suffix(".jsonl").read_text(encoding="utf-8").encode("utf-8")
                assert sha(logical) == check["sha256"]
                if gold_rows is None:
                    gold_rows = logical
                else:
                    assert gold_rows == logical
            if gold_receipt is None:
                gold_receipt, gold_counts = receipt, counts
            assert receipt == gold_receipt and counts == gold_counts
            assert receipt["provenance"] == provenance
        trials.append(trial)
    kept_ids = [json.loads(line)["id"] for line in gold_rows.splitlines()]
    assert len(kept_ids) == len(set(kept_ids)) and all(i.startswith("train-") for i in kept_ids)
    assert gold_counts["exact_duplicates"] > 0 and gold_counts["contaminated"] > 0
    recovery = work / "recovery"
    args_ = [*command(work, recovery), "--shard-rows", str(SHARD_ROWS)]
    timed([*CLI, *args_, "--limit", "512"], work / "seed.log")
    old = (recovery / "manifest.json").read_bytes()
    timed([*BENCH, "_interrupt", *args_], work / "interrupted.log", expected=73)
    assert (recovery / "manifest.json").read_bytes() == old
    old_check = verify_release(recovery)
    recovery_timing = timed([*CLI, *args_], work / "retry.log")
    assert json.loads((recovery / "manifest.json").read_bytes()) == gold_receipt
    verified = verify_release(recovery)
    summary = {}
    for method in ("two_pass", "direct"):
        seconds = statistics.median(t[method]["seconds"] for t in trials)
        summary[method] = {
            "seconds": seconds,
            "rows_per_second": total / seconds,
            "median_sampled_peak_rss_bytes": statistics.median(t[method]["sampled_peak_rss_bytes"] for t in trials),
        }
    report = {
        "source_revision": REVISION,
        "source_sha256": RAW_SHA,
        "source_records": total,
        "controls": {"duplicate_train": 64, "copied_test": 64},
        "counters": gold_counts,
        "release": verified,
        "avoided_intermediate_bytes_on_disk": (work / "pair-0-two_pass.jsonl").stat().st_size,
        "interruption": {"forced_exit": 73, "previous_release_rows": old_check["rows"], "retry": recovery_timing},
        "summary": summary,
        "trials": trials,
        "python": platform.python_version(),
        "os": platform.system(),
    }
    (work / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["_baseline"]:
        baseline(*map(pathlib.Path, sys.argv[2:]))
    elif sys.argv[1:2] == ["_direct"]:
        curate([*command(*map(pathlib.Path, sys.argv[2:])), "--shard-rows", str(SHARD_ROWS)])
    elif sys.argv[1:2] == ["_interrupt"]:
        # Simulate abrupt worker loss after three completed shards, before manifest replacement.
        finish = ReleaseWriter._finish_shard

        def interrupt(self):
            finish(self)
            if len(self.shards) == 3:
                os._exit(73)

        ReleaseWriter._finish_shard = interrupt
        curate(sys.argv[2:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--cache", type=pathlib.Path, required=True)
        parser.add_argument("--output", type=pathlib.Path, required=True)
        parser.add_argument("--pairs", type=int, default=4)
        options = parser.parse_args()
        if options.pairs < 1:
            parser.error("--pairs must be positive")
        benchmark(options)
