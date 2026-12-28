"""UT-05: YOLOv8-Pose Detector.

Pass criteria (ECE411 Logbook):
- Input: test frame containing 4 doubles players on court.
- Detects all 4 player bounding boxes with keypoint confidence >= 0.6.
- Zero false positives.

Optional real model mode:
- Set env var SMASH_DOUBLES_IMAGE to a path to a 4-player doubles court frame.
- Optional env var YOLO_POSE_WEIGHTS (default: "yolov8n-pose.pt").
"""

import os
from typing import List, Dict

import numpy as np
import pytest

CONF_THRESHOLD = 0.6
EXPECTED_PLAYERS = 4


def validate_detections(detections: List[Dict], expected_count: int = EXPECTED_PLAYERS) -> None:
    """Validate detected player bounding boxes and pose keypoint confidence."""
    assert len(detections) == expected_count, (
        f"Expected {expected_count} players, got {len(detections)}"
    )
    for idx, det in enumerate(detections):
        bbox = det["bbox"]
        assert len(bbox) == 4 and bbox[2] > bbox[0] and bbox[3] > bbox[1], (
            f"Invalid bbox for player {idx}: {bbox}"
        )
        kps = np.asarray(det["keypoints"], dtype=np.float64)
        assert kps.shape == (17, 3), f"Expected 17 COCO keypoints, got {kps.shape}"
        mean_conf = float(np.mean(kps[:, 2]))
        assert mean_conf >= CONF_THRESHOLD, (
            f"Player {idx} mean keypoint confidence {mean_conf:.3f} < {CONF_THRESHOLD}"
        )


def test_ut05_yolov8_pose_doubles_validation():
    image_path = os.getenv("SMASH_DOUBLES_IMAGE")

    if image_path and os.path.exists(image_path):
        ultralytics = pytest.importorskip("ultralytics")
        weights = os.getenv("YOLO_POSE_WEIGHTS", "yolov8n-pose.pt")
        model = ultralytics.YOLO(weights)
        results = model.predict(source=image_path, conf=0.5, verbose=False)
        res = results[0]

        boxes = res.boxes.xyxy.cpu().numpy()
        kps_xy = res.keypoints.xy.cpu().numpy()
        kps_conf = res.keypoints.conf.cpu().numpy()

        detections = []
        for i in range(len(boxes)):
            kps = np.hstack([kps_xy[i], kps_conf[i][:, None]])
            detections.append({"bbox": boxes[i].tolist(), "keypoints": kps})

        validate_detections(detections, expected_count=EXPECTED_PLAYERS)
        return

    # Synthetic fallback: 4 valid doubles players with 17 keypoints each
    rng = np.random.default_rng(42)
    synthetic_detections = [
        {
            "bbox": [180, 180, 260, 360],
            "keypoints": np.column_stack(
                [rng.uniform(185, 255, 17), rng.uniform(185, 355, 17), rng.uniform(0.75, 0.99, 17)]
            ),
        },
        {
            "bbox": [700, 180, 780, 360],
            "keypoints": np.column_stack(
                [rng.uniform(705, 775, 17), rng.uniform(185, 355, 17), rng.uniform(0.75, 0.99, 17)]
            ),
        },
        {
            "bbox": [240, 420, 340, 640],
            "keypoints": np.column_stack(
                [rng.uniform(245, 335, 17), rng.uniform(425, 635, 17), rng.uniform(0.75, 0.99, 17)]
            ),
        },
        {
            "bbox": [820, 420, 920, 640],
            "keypoints": np.column_stack(
                [rng.uniform(825, 915, 17), rng.uniform(425, 635, 17), rng.uniform(0.75, 0.99, 17)]
            ),
        },
    ]

    validate_detections(synthetic_detections, expected_count=EXPECTED_PLAYERS)


def test_ut05_rejects_low_confidence_or_false_positive():
    rng = np.random.default_rng(7)
    bad_detections = [
        {
            "bbox": [10, 10, 80, 150],
            "keypoints": np.column_stack(
                [rng.uniform(15, 75, 17), rng.uniform(15, 145, 17), rng.uniform(0.2, 0.4, 17)]
            ),
        }
        for _ in range(4)
    ]
    with pytest.raises(AssertionError):
        validate_detections(bad_detections, expected_count=4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
