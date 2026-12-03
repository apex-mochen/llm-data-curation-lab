"""Measure a ranked training read through a loopback HTTP object endpoint."""

import argparse
import functools
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
from pathlib import Path
from time import perf_counter

from curation_lab.release import ReleaseReader, ReleaseWriter
from curation_lab.shard_source import HttpShardSource


class ShardServer(ThreadingHTTPServer):
    request_queue_size = 64


class MeteredHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        with self.server.metrics:
            self.server.requests += 1
            self.server.active += 1
        try:
            if self.server.delay:
                time.sleep(self.server.delay)
            super().do_GET()
        finally:
            with self.server.metrics:
                self.server.active -= 1
                self.server.metrics.notify_all()

    def copyfile(self, source, output):
        written = 0
        for block in iter(lambda: source.read(64 << 10), b""):
            if self.server.bytes_per_second:
                time.sleep(len(block) / self.server.bytes_per_second)
            output.write(block)
            written += len(block)
        with self.server.metrics:
            self.server.transferred += written

    def log_message(self, *_):
        pass


def read_epoch(manifest_root, digest, source, workers, ranks, cursors=None, prefix=False):
    def read_rank(rank):
        with ReleaseReader(
            manifest_root,
            snapshot_sha256=digest,
            shard_source=source,
            rank=rank,
            world_size=ranks,
            partition="rows",
            checkpoint=cursors[rank] if cursors else None,
        ) as reader:
            lines = islice(reader, reader.num_rows // 2) if prefix else reader
            return b"".join(lines), reader.state_dict()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        outputs, states = zip(*pool.map(read_rank, range(ranks)), strict=True)
    return outputs, states


def measure(server, operation, expected):
    with server.metrics:
        before = server.requests, server.transferred
    started = perf_counter()
    result = operation()
    elapsed = perf_counter() - started
    if b"".join(result) != expected:
        raise ValueError("ranked outputs differ from the ordered release")
    with server.metrics:
        if not server.metrics.wait_for(lambda: server.active == 0, timeout=10):
            raise RuntimeError("HTTP handler failed to finish")
        gets, transferred = server.requests - before[0], server.transferred - before[1]
    return {
        "seconds": elapsed,
        "gets": gets,
        "response_bytes": transferred,
        "output_sha256": hashlib.sha256(expected).hexdigest(),
    }


def measure_layout(origin, root, args, expected):
    root.mkdir()
    local = root / "manifest"
    local.mkdir()
    manifest = (origin / "manifest.json").read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    (local / "manifest.json").write_bytes(manifest)
    with ShardServer(("127.0.0.1", 0), functools.partial(MeteredHandler, directory=str(origin))) as server:
        server.metrics = threading.Condition()
        server.requests = server.transferred = server.active = 0
        server.delay = args.delay_ms / 1000
        server.bytes_per_second = args.mib_per_second * (1 << 20)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/"
            trials = []
            for repeat in range(args.repeats):
                cached = HttpShardSource(url, root / f"cache-{repeat}")
                direct = HttpShardSource(url)
                choices = [("direct", direct), ("cold_cache", cached)]
                if repeat % 2:
                    choices.reverse()
                for label, source in choices:
                    sample = measure(
                        server,
                        lambda: read_epoch(local, digest, source, args.workers, args.ranks)[0],
                        expected,
                    )
                    trials.append({"round": repeat, "mode": label, **sample})

                def resume_epoch(source):
                    prefix, cursors = read_epoch(local, digest, source, args.workers, args.ranks, prefix=True)
                    # Recreate the source and reader objects, as with a new worker set.
                    fresh = HttpShardSource(url, source.cache)
                    suffix, _ = read_epoch(local, digest, fresh, args.workers, args.ranks, cursors=cursors)
                    return [a + b for a, b in zip(prefix, suffix, strict=True)]

                resume_modes = [("direct_resume", direct), ("warm_resume", cached)]
                if repeat % 2:
                    resume_modes.reverse()
                for label, source in resume_modes:
                    sample = measure(server, lambda: resume_epoch(source), expected)
                    trials.append({"round": repeat, "mode": label, **sample})
            return {"manifest_sha256": digest, "trials": trials}
        finally:
            server.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="existing local release with a verified manifest")
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--ranks", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--delay-ms", type=float, default=5)
    parser.add_argument("--mib-per-second", type=float, default=0, help="bandwidth cap per response, 0 is unlimited")
    args = parser.parse_args()
    if min(args.ranks, args.workers, args.repeats) < 1 or min(args.delay_ms, args.mib_per_second) < 0:
        parser.error("ranks, workers and repeats must be positive; delay and bandwidth must be nonnegative")

    args.output.mkdir()
    with ReleaseReader(args.release) as reader:
        lines = list(reader)
        provenance = reader.provenance
    shared = args.output / "shared"
    with ReleaseWriter(shared, len(lines), provenance) as writer:
        for line in lines:
            writer.write(line.decode("utf8"))
    expected = b"".join(lines)
    result = {
        "rows": len(lines),
        "source_bytes": len(expected),
        "workers": args.workers,
        "ranks": args.ranks,
        "delay_ms": args.delay_ms,
        "mib_per_second_per_response": args.mib_per_second,
        "small_shards": measure_layout(args.release, args.output / "small-run", args, expected),
        "shared_shard": measure_layout(shared, args.output / "shared-run", args, expected),
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
