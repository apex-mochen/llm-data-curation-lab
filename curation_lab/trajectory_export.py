"""Copy a self-contained, verified pair of evaluation snapshots and its review queue."""

import os
import re
import shutil
import tempfile
from pathlib import Path

from .release import _load_manifest, _publication_lock, _read_manifest_bytes
from .trajectory_review import verify_trajectory_repair


def _copy_snapshot(source, target, pin, *, current):
    manifest, selected = _load_manifest(source, pin)
    data, _ = _read_manifest_bytes(source, selected)
    target.mkdir(parents=True, exist_ok=True)
    for shard in manifest["shards"]:
        output = target / shard["path"]
        if not output.exists():
            shutil.copyfile(source / shard["path"], output)
    manifest_path = target / "manifest.json" if current else target / "snapshots" / f"{selected}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes(data)


def export_trajectory_repair(source, destination, *, repaired_sha256):
    """Publish a new portable directory only after verifying the copied release."""
    source, destination = Path(source), Path(destination)
    original_scores = source / "scores"
    if not repaired_sha256:
        raise ValueError("a repaired manifest digest is required")
    repair, _ = _load_manifest(original_scores, repaired_sha256)
    provenance = repair.get("provenance") or {}
    baseline = provenance.get("baseline_sha256")
    queue = provenance.get("queue_sha256")
    ledger = provenance.get("decisions_sha256")
    if any(not isinstance(pin, str) or not re.fullmatch(r"[0-9a-f]{64}", pin) for pin in (baseline, queue, ledger)):
        raise ValueError("expected a repaired evaluation snapshot with a pinned decision ledger")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".repair-export-") as scratch:
        package = Path(scratch) / "package"
        scores = package / "scores"
        _copy_snapshot(original_scores, scores, baseline, current=False)
        _copy_snapshot(original_scores, scores, repaired_sha256, current=True)
        original_review, portable_review = source / "review", package / "review"
        _copy_snapshot(original_review, portable_review, queue, current=True)
        review_manifest, _ = _load_manifest(original_review, queue)
        assignment = review_manifest.get("provenance", {}).get("assignment_sha256")
        if assignment is not None:
            _copy_snapshot(original_review, portable_review, assignment, current=False)
        ledger_path = Path("decisions") / f"{ledger}.json"
        (scores / ledger_path.parent).mkdir()
        shutil.copyfile(original_scores / ledger_path, scores / ledger_path)
        result = verify_trajectory_repair(
            scores,
            queue=package / "review",
            queue_sha256=queue,
            baseline_sha256=baseline,
            repaired_sha256=repaired_sha256,
        )
        with _publication_lock(destination.parent):
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(destination)
            os.rename(package, destination)
    return {**result, "baseline_sha256": baseline, "queue_sha256": queue, "decisions_sha256": ledger}
