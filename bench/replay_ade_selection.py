"""Rebuild the compact audit from the immutable Curation Lab snapshots."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from curation_lab.ade_selection import stage, trace
from curation_lab.release import verify_release


def check(bundle, output, *, bundle_sha256):
    first = stage(bundle, output / "first", bundle_sha256=bundle_sha256)
    second = stage(bundle, output / "second", bundle_sha256=bundle_sha256)
    if first != second:
        raise ValueError("independent stages produced different snapshots")

    selection = json.loads((bundle / "matched.json").read_bytes())
    seeds = {}
    for comparison in first["seeds"]:
        seed = comparison["id"]
        case = selection["seeds"][seed]
        ids = list(dict.fromkeys(case["baseline"] + case["matched"]))
        report = trace(output / "first", snapshot_sha256=first["snapshot_sha256"], seed=seed, sample_ids=ids)
        expected = {
            "removed": len(comparison["removed"]),
            "added": len(comparison["added"]),
            "unchanged": len(case["baseline"]) - len(comparison["removed"]),
        }
        if report["counts"] != expected or report["moved"]:
            raise ValueError(f"unexpected membership or row changes for seed {seed}")
        change_by_id = {change["id"]: change for change in report["changes"]}
        for arm in ("baseline", "matched"):
            side = "before" if arm == "baseline" else "after"
            for index, candidate in enumerate(case[arm]):
                bound = change_by_id[candidate][side]
                if bound["row"] != index or bound["record"]["id"] != candidate:
                    raise ValueError(f"release order differs for {seed} {arm} {candidate}")
            digest = comparison["arms"][arm]["manifest_sha256"]
            verify_release(output / "second" / "packs", snapshot_sha256=digest)
        examples = [change_by_id[key] for key in (comparison["removed"][0], comparison["added"][0])]
        seeds[seed] = {
            "counts": report["counts"],
            "moved": report["moved"],
            "checked_ordered_records": len(case["baseline"]) + len(case["matched"]),
            "arms": comparison["arms"],
            "example_exchange": examples,
        }
    return {
        "bundle_sha256": bundle_sha256,
        "snapshot_sha256": first["snapshot_sha256"],
        "independent_publications_identical": True,
        "seeds": seeds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bundle-sha256", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = check(args.bundle, args.output, bundle_sha256=args.bundle_sha256)
    data = (json.dumps(receipt, indent=2) + "\n").encode()
    (args.output / "receipt.json").write_bytes(data)
    print(json.dumps({"snapshot_sha256": receipt["snapshot_sha256"], "report_sha256": sha256(data).hexdigest()}))
