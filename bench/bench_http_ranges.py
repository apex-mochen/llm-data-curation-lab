"""Compare full-object HTTP reads with verified byte ranges on a pinned release."""

import argparse
import functools
import hashlib
import io
import json
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from statistics import median

from bench.bench_http_shards import MeteredHandler, ShardServer, measure
from curation_lab.range_index import RangeIndex, build_range_index
from curation_lab.release import ReleaseReader
from curation_lab.shard_source import HttpShardSource


class RangeHandler(MeteredHandler):
    def send_head(self):
        value = self.headers.get("Range")
        if value is None:
            return super().send_head()
        bounds = re.fullmatch(r"bytes=(\d+)-(\d+)", value)
        if not bounds:
            self.send_error(416)
            return None
        start, end = map(int, bounds.groups())
        with open(self.translate_path(self.path), "rb") as stream:
            total = stream.seek(0, 2)
            if not 0 <= start <= end < total:
                self.send_error(416)
                return None
            stream.seek(start)
            body = stream.read(end + 1 - start)
        return self.partial_response(body, start, end, total)

    def partial_response(self, body, start, end, total):
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        return io.BytesIO(body)


def benchmark(args):
    origin = args.origin.resolve()
    args.output.mkdir()
    local = args.output / "manifest"
    local.mkdir()
    shutil.copyfile(origin / "manifest.json", local / "manifest.json")
    digest = hashlib.sha256((local / "manifest.json").read_bytes()).hexdigest()
    sidecar = args.output / "ranges.json"
    build = build_range_index(origin, sidecar, snapshot_sha256=digest, chunk_rows=args.chunk_rows)

    def read(directory, rank, source=None, index=None, cursor=None):
        return ReleaseReader(
            directory,
            rank=rank,
            world_size=args.ranks,
            partition="rows",
            snapshot_sha256=digest,
            checkpoint=cursor,
            shard_source=source,
            range_index=index,
        )

    with ShardServer(("127.0.0.1", 0), functools.partial(RangeHandler, directory=str(origin))) as server:
        server.metrics = threading.Condition()
        server.requests = server.transferred = server.active = 0
        server.delay = args.delay_ms / 1000
        server.bytes_per_second = args.mib_per_second * (1 << 20)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        url = f"http://127.0.0.1:{server.server_port}/"
        result = {"manifest_sha256": digest, "sidecar": build, "scenarios": {}}
        try:
            single_rank = [args.ranks // 2]
            all_ranks = list(range(args.ranks))
            for workload, ranks, fraction in [
                ("one_rank_fresh", single_rank, 0),
                ("one_rank_resume", single_rank, 0.75),
                ("all_ranks_fresh", all_ranks, 0),
                ("all_ranks_resume", all_ranks, 0.75),
            ]:
                cursors, gold = {}, []
                rows = 0
                for rank in ranks:
                    with read(origin, rank) as reader:
                        for _ in range(int(reader.num_rows * fraction)):
                            next(reader)
                        cursors[rank] = reader.state_dict()
                        data = b"".join(reader)
                        gold.append(data)
                        rows += data.count(b"\n")
                expected = b"".join(gold)

                def execute(mode, round_number):
                    source = HttpShardSource(
                        url, args.output / f"{workload}-{round_number}" if mode == "cold_cache" else None
                    )
                    index = (
                        RangeIndex(local, sidecar, snapshot_sha256=digest, index_sha256=build["sha256"])
                        if mode == "ranges"
                        else None
                    )

                    def consume(rank):
                        with read(local, rank, source, index, cursors[rank]) as reader:
                            data = b"".join(reader)
                            if reader.state_dict()["next_row"] != reader.num_rows:
                                raise ValueError("checkpoint did not reach the end of the partition")
                            return data

                    with ThreadPoolExecutor(max_workers=args.workers) as pool:
                        return list(pool.map(consume, ranks))

                modes = ("direct", "cold_cache", "ranges")
                trials = {mode: [] for mode in modes}
                for trial in range(args.repeats):
                    offset = trial % len(modes)
                    for mode in modes[offset:] + modes[:offset]:
                        m = measure(server, lambda: execute(mode, trial), expected)
                        m["rows_per_second"] = rows / m["seconds"]
                        trials[mode].append(m)
                result["scenarios"][workload] = {
                    "output_rows": rows,
                    "output_bytes": len(expected),
                    "modes": {
                        mode: {
                            "median_seconds": median(t["seconds"] for t in times),
                            "median_rows_per_second": median(t["rows_per_second"] for t in times),
                            "trials": times,
                        }
                        for mode, times in trials.items()
                    },
                }
        finally:
            server.shutdown()
            worker.join()
    return result


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origin", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--chunk-rows", type=int, default=32)
    parser.add_argument("--ranks", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--delay-ms", type=float, default=5)
    parser.add_argument("--mib-per-second", type=float, default=12)
    args = parser.parse_args()
    if min(args.chunk_rows, args.ranks, args.workers, args.repeats) < 1 or min(args.delay_ms, args.mib_per_second) < 0:
        parser.error("invalid chunk, worker, trial or link settings")
    result = {"settings": vars(args) | {"origin": None, "output": None}, **benchmark(args)}
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    for name, scenario in result["scenarios"].items():
        print(name, scenario["output_rows"])
        for mode, data in scenario["modes"].items():
            one = data["trials"][0]
            print(f"  {mode}: {data['median_seconds']:.4f}s, {one['gets']} GETs, {one['response_bytes']:,} bytes")


if __name__ == "__main__":
    main()
