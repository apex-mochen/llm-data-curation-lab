"""Replay staggered and overlapping feedback packet returns on frozen trials."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from curation_lab.feedback_packet import export_packet
from curation_lab.feedback_review import stage_calculator_feedback
from curation_lab.release import ReleaseReader
from curation_lab.trajectory_review import verify_trajectory_repair


TRIALS_SHA256 = "54185b69007c9c023b5d06915c4180daec064c1f99ea52987d137271747eebfd"
CHANGED_ORDINALS = [0, 5, 7, 17, 19, 24, 29, 33]
RULES = ({0: "helpful", 5: "unhelpful", 7: "uncertain"},
         {17: "helpful", 19: "unhelpful", 24: "helpful"},
         {5: "unhelpful", 29: "uncertain", 33: "helpful"})


def stage(trials, output):
    return stage_calculator_feedback(
        trials, output, trials_sha256=TRIALS_SHA256, reviewer="independent-review-pending"
    )


def cli(release, queue, *packets, extends=None):
    cmd = [sys.executable, "-m", "curation_lab.feedback_packet", str(release), "--snapshot", queue, "apply",
           *map(str, packets)]
    return cmd if extends is None else [*cmd, "--extend", extends]


def checked(*args, **kwargs):
    completed = subprocess.run(cli(*args, **kwargs), check=True, capture_output=True, encoding="utf-8")
    return json.loads(completed.stdout)


def write_packets(blank, root):
    paths = []
    for i, verdicts in enumerate(RULES):
        packet = copy.deepcopy(blank)
        for ordinal, verdict in verdicts.items():
            packet["items"][ordinal]["verdict"] = verdict
        path = root / f"packet-{i}.json"
        path.write_text(json.dumps(packet, ensure_ascii=False), encoding="utf-8")
        paths.append(path)
    return paths


def verify(trials_release, info, repaired):
    scores = trials_release / "scores"
    audit = verify_trajectory_repair(
        scores, queue=trials_release / "review", queue_sha256=info["queue_sha256"],
        baseline_sha256=info["baseline_sha256"], repaired_sha256=repaired,
    )
    with ReleaseReader(scores, snapshot_sha256=info["baseline_sha256"]) as before:
        with ReleaseReader(scores, snapshot_sha256=repaired) as after:
            changed = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    assert audit["verified_rows"] == 34
    return changed


def staggered(trials, output, packets, info, order, expected):
    assert stage(trials, output) == info
    queue = info["queue_sha256"]
    first = checked(output, queue, packets[0], extends=info["baseline_sha256"])
    first_digest = first["repaired_sha256"]
    assert verify(output, info, first_digest) == [0, 5, 7]
    commands = [cli(output, queue, packets[i], extends=first_digest) for i in order]
    children = [subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8")
                for command in commands]
    observations = [(*proc.communicate(timeout=30), proc.returncode) for proc in children]
    winners = [i for i, (_, _, code) in enumerate(observations) if code == 0]
    (winner,) = winners
    loser = 1 - winner
    assert "current release changed" in observations[loser][1]
    after_race = json.loads(observations[winner][0])
    current = (output / "scores" / "manifest.json").read_bytes()
    assert hashlib.sha256(current).hexdigest() == after_race["repaired_sha256"]
    final = checked(output, queue, packets[order[loser]], extends=after_race["repaired_sha256"])
    assert final == expected
    assert checked(output, queue, packets[0], extends=final["repaired_sha256"]) == expected
    assert verify(output, info, final["repaired_sha256"]) == CHANGED_ORDINALS
    assert verify(output, info, first_digest) == [0, 5, 7]
    return {"start_order": order, "accepted_packet": order[winner], "retried_packet": order[loser],
            "first_repair_sha256": first_digest, "intermediate_sha256": after_race["repaired_sha256"],
            "final_sha256": final["repaired_sha256"], "stale_publication_rejected": True}


def run(trials, root):
    root.mkdir(parents=True, exist_ok=False)
    comparison = root / "comparison"
    info = stage(trials, comparison)
    queue = info["queue_sha256"]
    blank = export_packet(comparison / "review", snapshot_sha256=queue)
    packets = write_packets(blank, root)
    checked(comparison, queue, packets[0])
    replacement = checked(comparison, queue, packets[1])
    assert verify(comparison, info, replacement["repaired_sha256"]) == [17, 19, 24]
    expected = checked(comparison, queue, *packets)
    rounds = [staggered(trials, root / f"staggered-{i}", packets, info, order, expected)
              for i, order in enumerate(((1, 2), (2, 1)), 1)]
    return {"trials_sha256": TRIALS_SHA256, "real_trial_rows": 34, "simulated_packets": 3,
            "independent_verdicts": 0, "previous_verdicts_dropped_in_replacement_mode": 3,
            "updated_ordinals": CHANGED_ORDINALS, "rounds": rounds, **expected}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt = run(args.trials, args.output)
    report = json.dumps(receipt, indent=2) + "\n"
    (args.output / "receipt.json").write_text(report, encoding="utf-8", newline="\n")
    print(report, end="")
