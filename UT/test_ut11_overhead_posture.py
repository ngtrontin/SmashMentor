"""UT-11: Overhead / Smash Posture & Joint Angle.

Pass criteria (ECE411 Logbook):
- Compute shoulder-elbow-wrist joint angle (elbow angle) from 17 COCO pose keypoints.
- Detect overhead reach/smash posture (wrist_y < shoulder_y or extended elbow_angle).
- Produces valid joint angles (0°-180°) without NaN.
- Detects at least one overhead/hit posture in the video sequence.
"""

import numpy as np
import pytest

# COCO-17 right arm indices
R_SHOULDER = 6
R_ELBOW = 8
R_WRIST = 10


def compute_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    bc = np.asarray(c, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-12:
        return float("nan")
    cos_val = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def evaluate_overhead_frame(keypoints_17: np.ndarray, ext_threshold_deg: float = 150.0) -> dict:
    """Return elbow angle and whether frame is an overhead/smash posture."""
    assert keypoints_17.shape[0] == 17 and keypoints_17.shape[1] >= 2
    shoulder = keypoints_17[R_SHOULDER, :2]
    elbow = keypoints_17[R_ELBOW, :2]
    wrist = keypoints_17[R_WRIST, :2]

    elbow_deg = compute_angle_deg(shoulder, elbow, wrist)
    # In image coords, smaller y means higher on screen
    is_overhead = bool(wrist[1] < shoulder[1] or elbow_deg >= ext_threshold_deg)
    return {"elbow_deg": elbow_deg, "overhead_event": is_overhead}


def test_ut11_overhead_smash_posture_detection():
    # Simulated 5-frame sequence: ready -> raise -> overhead smash -> follow-through -> recover
    arm_poses = [
        # (shoulder, elbow, wrist) in pixel coords (y down)
        ((300, 260), (320, 320), (340, 360)),  # ready (bent, low)
        ((300, 260), (315, 220), (330, 170)),  # raising
        ((300, 260), (305, 195), (310, 125)),  # overhead smash (wrist_y < shoulder_y, nearly straight)
        ((300, 260), (330, 280), (370, 320)),  # follow-through
        ((300, 260), (318, 315), (335, 355)),  # recover
    ]

    overhead_count = 0
    for shoulder, elbow, wrist in arm_poses:
        kps = np.zeros((17, 3), dtype=np.float64)
        kps[R_SHOULDER, :2] = shoulder
        kps[R_ELBOW, :2] = elbow
        kps[R_WRIST, :2] = wrist
        kps[:, 2] = 0.9

        result = evaluate_overhead_frame(kps)
        angle = result["elbow_deg"]
        assert np.isfinite(angle), "Elbow angle must not be NaN"
        assert 0.0 <= angle <= 180.0, f"Invalid elbow angle: {angle}"
        if result["overhead_event"]:
            overhead_count += 1

    assert overhead_count >= 1, "Expected at least one overhead/hit posture in sequence"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
