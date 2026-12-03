import json
from pathlib import Path

from bench.render_trajectory_dashboard import render


def test_dashboard_keeps_script_like_source_inside_json():
    source = {"question": "</script><script>alert(1)</script>"}
    html = render(source)
    data = html.split('id="audit-data" type="application/json">', 1)[1].split("</script>", 1)[0]
    assert json.loads(data) == source
    assert source["question"] not in html


def test_recorded_dashboard_matches_verified_snapshot_counts():
    root = Path(__file__).resolve().parents[1] / "results"
    html = (root / "trajectory-audit-dashboard.html").read_text(encoding="utf8")
    embedded = html.split('id="audit-data" type="application/json">', 1)[1].split("</script>", 1)[0]
    data = json.loads(embedded)
    assert render(data) == html
    reproduction = json.loads((root / "portable-trajectory-repair.json").read_bytes())
    assert len(data["cases"]) == reproduction["source_rollouts"]
    assert data["source_verification"]["rollouts_sha256"] == reproduction["source_rollouts_sha256"]
    assert sum(case["result"] == "Correct" for case in data["cases"]) == 2
    for snapshot, recorded in zip(data["snapshots"], reproduction["packages"].values(), strict=True):
        assert snapshot["pin"] == recorded["snapshot_sha256"]
        assert len(snapshot["steps"]) == recorded["verified_rows"]
        pending = sum(step["review"] is None for step in snapshot["steps"].values())
        assert pending == recorded["review_counts"]["pending"]
        assert snapshot["reviewer"]["kind"] == "ai"
