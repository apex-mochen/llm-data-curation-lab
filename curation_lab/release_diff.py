"""Compare selected review cases across two pinned training releases."""

from collections import Counter

from .release import trace_release_samples


def compare_release_samples(directory, sample_ids, *, before_sha256, after_sha256, id_key="id"):
    """Return per-ID content and position changes in the caller's order."""
    if not before_sha256 or not after_sha256:
        raise ValueError("both snapshot digests are required")
    traces = trace_release_samples(directory, sample_ids, id_key=id_key, snapshots=(before_sha256, after_sha256))
    changes = []
    for trace in traces:
        before, after = (item["match"] for item in trace["history"])
        moved = before is not None and after is not None and before["row"] != after["row"]
        if before is None:
            status = "added" if after is not None else "absent"
        elif after is None:
            status = "removed"
        elif before["row_sha256"] != after["row_sha256"]:
            status = "modified"
        else:
            status = "unchanged"
        changes.append({"id": trace["sample_id"], "status": status, "moved": moved, "before": before, "after": after})

    provenance = [item["provenance"] for item in traces[0]["history"]]
    return {
        "id_key": id_key,
        "before": {"manifest_sha256": before_sha256, "provenance": provenance[0]},
        "after": {"manifest_sha256": after_sha256, "provenance": provenance[1]},
        "counts": dict(Counter(change["status"] for change in changes)),
        "moved": sum(change["moved"] for change in changes),
        "changes": changes,
    }
