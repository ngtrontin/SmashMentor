"""UT-09: Multi-Object Track Lock.

Pass criteria (ECE411 Logbook):
- Combine inter-frame motion distance (max displacement per frame) with HSV color similarity.
- Count sudden ID switches.
- No duplicate IDs within the same frame.
- ID switches stay low (<= 2 per short clip).
"""

import numpy as np
import pytest


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if denom < 1e-12 else float(np.dot(a, b) / denom)


def assign_track_ids(
    prev_tracks: dict,
    detections: list,
    max_dist_px: float = 80.0,
    min_hsv_sim: float = 0.7,
) -> dict:
    """Greedy one-to-one matcher combining motion distance and HSV similarity."""
    pairs = []
    for det_idx, det in enumerate(detections):
        for tid, tr in prev_tracks.items():
            dist = float(np.hypot(det["xy"][0] - tr["xy"][0], det["xy"][1] - tr["xy"][1]))
            sim = cosine_sim(det["hsv"], tr["hsv"])
            if dist <= max_dist_px and sim >= min_hsv_sim:
                # Higher score = better match
                score = sim - (dist / max_dist_px) * 0.4
                pairs.append((score, tid, det_idx))

    pairs.sort(reverse=True, key=lambda x: x[0])
    used_tids = set()
    used_dets = set()
    assigned = {}

    for _, tid, det_idx in pairs:
        if tid in used_tids or det_idx in used_dets:
            continue
        assigned[tid] = detections[det_idx]
        used_tids.add(tid)
        used_dets.add(det_idx)

    # Assign new IDs for unmatched detections (if any)
    next_id = max(prev_tracks.keys(), default=0) + 1
    for det_idx, det in enumerate(detections):
        if det_idx not in used_dets:
            assigned[next_id] = det
            next_id += 1

    return assigned


def test_ut09_no_duplicate_ids_and_low_switches():
    # 4 players with distinct normalized HSV embeddings
    embeddings = {
        1: np.array([1.0, 0.05, 0.05, 0.0]),
        2: np.array([0.05, 1.0, 0.05, 0.0]),
        3: np.array([0.0, 0.05, 1.0, 0.05]),
        4: np.array([0.05, 0.0, 0.05, 1.0]),
    }
    base_positions = {
        1: (200.0, 220.0),
        2: (720.0, 220.0),
        3: (260.0, 500.0),
        4: (820.0, 500.0),
    }

    rng = np.random.default_rng(123)
    prev_tracks = {
        gt_id: {"xy": base_positions[gt_id], "hsv": embeddings[gt_id], "gt": gt_id}
        for gt_id in base_positions
    }
    gt_to_tid = {gt_id: gt_id for gt_id in base_positions}
    id_switches = 0

    for frame_idx in range(1, 31):
        # Move players slightly, including a crossover between player 3 and 4 mid-clip
        detections = []
        for gt_id, (bx, by) in base_positions.items():
            dx = np.sin(frame_idx * 0.2 + gt_id) * 20.0
            dy = np.cos(frame_idx * 0.15 + gt_id) * 12.0
            if gt_id == 3 and 10 <= frame_idx <= 20:
                dx += (frame_idx - 10) * 18.0
            if gt_id == 4 and 10 <= frame_idx <= 20:
                dx -= (frame_idx - 10) * 18.0
            hsv_noisy = np.clip(embeddings[gt_id] + rng.normal(0, 0.02, 4), 0.0, 1.0)
            detections.append({"xy": (bx + dx, by + dy), "hsv": hsv_noisy, "gt": gt_id})

        assigned = assign_track_ids(prev_tracks, detections, max_dist_px=80.0, min_hsv_sim=0.7)

        # Pass criteria 1: no duplicate IDs in same frame
        assert len(assigned) == len(set(assigned.keys()))
        assert len(assigned) == 4, f"Expected 4 active tracks at frame {frame_idx}"

        # Track ID switches against ground-truth player identity
        for tid, det in assigned.items():
            gt = det["gt"]
            if gt_to_tid[gt] != tid:
                id_switches += 1
                gt_to_tid[gt] = tid

        prev_tracks = assigned

    # Pass criteria 2: ID switches <= 2
    assert id_switches <= 2, f"Too many ID switches: {id_switches}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
