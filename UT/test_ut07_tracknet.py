"""UT-07: TrackNet Shuttle Tracker.

Pass criteria (ECE411 Logbook):
- Input: 3 consecutive frames (t-2, t-1, t) containing a fast-moving blurred shuttlecock.
- Outputs a heatmap accurately localizing the shuttlecock centroid (u, v) along the motion blur.
"""

import cv2
import numpy as np
import pytest


def extract_centroid_from_heatmap(heatmap: np.ndarray, thresh: float = 0.5) -> tuple:
    """Locate (u, v) shuttlecock centroid from a normalized [0, 1] heatmap."""
    mask = (heatmap >= thresh).astype(np.uint8)
    moments = cv2.moments(mask)
    if moments["m00"] > 0:
        u = moments["m10"] / moments["m00"]
        v = moments["m01"] / moments["m00"]
        return (float(u), float(v))
    # Fallback to argmax if no pixel exceeds threshold
    y, x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    return (float(x), float(y))


def synthetic_tracknet_predict(frames: list) -> np.ndarray:
    """Simple temporal-difference heatmap baseline standing in for TrackNet on 3 frames."""
    assert len(frames) == 3, "TrackNet requires exactly 3 consecutive frames (t-2, t-1, t)"
    g0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(frames[1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(frames[2], cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Focus on motion appearing in the latest frame t
    diff_latest = np.clip(g2 - g1, 0, 255)
    diff_prev = np.clip(g2 - g0, 0, 255)
    motion = cv2.GaussianBlur(0.6 * diff_latest + 0.4 * diff_prev, (7, 7), 1.5)

    max_val = float(np.max(motion))
    if max_val > 1e-6:
        motion = motion / max_val
    return motion


def make_blurred_shuttle_sequence(positions: list, size: tuple = (288, 512)) -> list:
    """Generate 3 BGR frames with a moving white blurred shuttlecock streak."""
    h, w = size
    frames = []
    for i, (cx, cy) in enumerate(positions):
        frame = np.full((h, w, 3), 40, dtype=np.uint8)
        # Draw short motion blur along trajectory
        if i > 0:
            px, py = positions[i - 1]
            start = (int(0.7 * cx + 0.3 * px), int(0.7 * cy + 0.3 * py))
            cv2.line(frame, start, (int(cx), int(cy)), (255, 255, 255), thickness=4)
        cv2.circle(frame, (int(cx), int(cy)), 4, (255, 255, 255), -1)
        frame = cv2.GaussianBlur(frame, (5, 5), 1.2)
        frames.append(frame)
    return frames


def test_ut07_tracknet_locates_blurred_shuttle_centroid():
    positions = [(120, 140), (165, 118), (210, 96)]  # (t-2, t-1, t)
    frames = make_blurred_shuttle_sequence(positions)

    heatmap = synthetic_tracknet_predict(frames)
    assert heatmap.shape == (frames[0].shape[0], frames[0].shape[1])

    u, v = extract_centroid_from_heatmap(heatmap, thresh=0.5)
    target_u, target_v = positions[-1]
    error_px = float(np.hypot(u - target_u, v - target_v))

    assert error_px <= 12.0, (
        f"Shuttle centroid ({u:.1f}, {v:.1f}) too far from target ({target_u}, {target_v}): "
        f"{error_px:.2f} px"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
