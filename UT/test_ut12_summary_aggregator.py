"""UT-12: Rally & Event Summary Aggregator.

Pass criteria (ECE411 Logbook):
- Aggregate per-frame records:
  (frame_idx, timestamp_s, player_id, court_xy, elbow_deg, overhead_event)
- Exports complete records across the video into a summary table and JSON/CSV log file.
- No data-type errors.
- Summarizes overhead/hit counts and active court zones per player.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import pytest


def classify_court_zone(court_xy: tuple) -> str:
    """Classify BWF court position (x: 0-6.1m, y: 0-13.4m) into front/mid/rear zone."""
    _, y_m = court_xy
    if y_m < 4.5:
        return "rear_far"
    if y_m < 6.7:
        return "front_far"
    if y_m < 9.0:
        return "front_near"
    return "rear_near"


def aggregate_rally_records(records: list) -> dict:
    """Aggregate frame-level tracking records into per-player summary dict."""
    summary = {}
    zones_by_player = defaultdict(set)

    for rec in records:
        frame_idx = int(rec["frame_idx"])
        ts = float(rec["timestamp_s"])
        pid = int(rec["player_id"])
        cx, cy = float(rec["court_xy"][0]), float(rec["court_xy"][1])
        elbow_deg = float(rec["elbow_deg"])
        overhead = bool(rec["overhead_event"])

        assert frame_idx >= 0 and ts >= 0.0
        assert 0.0 <= elbow_deg <= 180.0

        if pid not in summary:
            summary[pid] = {
                "player_id": pid,
                "frames": 0,
                "overhead_count": 0,
                "elbow_sum_deg": 0.0,
                "active_zones": [],
            }

        entry = summary[pid]
        entry["frames"] += 1
        entry["overhead_count"] += int(overhead)
        entry["elbow_sum_deg"] += elbow_deg
        zones_by_player[pid].add(classify_court_zone((cx, cy)))

    for pid, entry in summary.items():
        entry["mean_elbow_deg"] = round(entry.pop("elbow_sum_deg") / entry["frames"], 2)
        entry["active_zones"] = sorted(zones_by_player[pid])

    return summary


def export_summary_json_and_csv(summary: dict, out_dir: Path) -> tuple:
    json_path = out_dir / "rally_summary.json"
    csv_path = out_dir / "rally_summary.csv"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(list(summary.values()), f, indent=2)

    fieldnames = ["player_id", "frames", "overhead_count", "mean_elbow_deg", "active_zones"]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary.values():
            writer.writerow(
                {
                    **row,
                    "active_zones": "|".join(row["active_zones"]),
                }
            )

    return json_path, csv_path


def test_ut12_aggregator_and_export(tmp_path: Path):
    records = [
        {
            "frame_idx": 0,
            "timestamp_s": 0.00,
            "player_id": 1,
            "court_xy": (2.1, 10.2),
            "elbow_deg": 110.5,
            "overhead_event": False,
        },
        {
            "frame_idx": 1,
            "timestamp_s": 0.03,
            "player_id": 1,
            "court_xy": (2.3, 8.2),
            "elbow_deg": 168.0,
            "overhead_event": True,
        },
        {
            "frame_idx": 0,
            "timestamp_s": 0.00,
            "player_id": 2,
            "court_xy": (4.5, 3.2),
            "elbow_deg": 120.0,
            "overhead_event": False,
        },
        {
            "frame_idx": 1,
            "timestamp_s": 0.03,
            "player_id": 2,
            "court_xy": (4.4, 5.1),
            "elbow_deg": 162.5,
            "overhead_event": True,
        },
    ]

    summary = aggregate_rally_records(records)
    assert set(summary.keys()) == {1, 2}
    assert summary[1]["overhead_count"] == 1
    assert summary[1]["active_zones"] == ["front_near", "rear_near"]
    assert summary[2]["overhead_count"] == 1
    assert summary[2]["active_zones"] == ["front_far", "rear_far"]

    json_path, csv_path = export_summary_json_and_csv(summary, tmp_path)
    assert json_path.exists() and csv_path.exists()

    loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(loaded_json) == 2

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert all(r["active_zones"] for r in rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
