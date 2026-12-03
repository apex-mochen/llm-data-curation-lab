import hashlib
import json

from curation_lab.cli import main
from curation_lab.release import ReleaseWriter


def test_trace_diff_distinguishes_edits_moves_and_membership(tmp_path, capsys):
    release = tmp_path / "release"
    pins = []
    for revision, rows in enumerate(
        [
            [("move", "old"), ("edit", "draft"), ("remove", "drop"), ("stable", "keep")],
            [("add", "new"), ("edit", "fixed"), ("move", "old"), ("stable", "keep")],
        ]
    ):
        with ReleaseWriter(release, 2, {"revision": revision}) as writer:
            for key, text in rows:
                writer.write(json.dumps({"id": key, "text": text}) + "\n")
        pins.append(hashlib.sha256((release / "manifest.json").read_bytes()).hexdigest())

    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(["edit", "move", "remove", "add", "absent", "stable"]), encoding="utf8")
    assert (
        main(["trace-diff", "--release", str(release), "--ids-file", str(ids), "--before", pins[0], "--after", pins[1]])
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["before"] == {"provenance": {"revision": 0}, "manifest_sha256": pins[0]}
    assert report["after"] == {"provenance": {"revision": 1}, "manifest_sha256": pins[1]}
    assert report["counts"] == {"modified": 1, "unchanged": 2, "removed": 1, "added": 1, "absent": 1}
    assert report["moved"] == 1
    edit, move, _, _, absent, _ = report["changes"]
    assert edit["before"]["record"]["text"] == "draft" and edit["after"]["record"]["text"] == "fixed"
    assert move["moved"] and move["before"]["row_sha256"] == move["after"]["row_sha256"]
    assert absent["before"] is None and absent["after"] is None
