import json
import csv
import math
import shutil
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from fastapi.staticfiles import StaticFiles

import cv2
import numpy as np
import torch
import torch.nn as nn
import tensorflow as tf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from ultralytics import YOLO
import uvicorn

# ============================================================
# CONFIG - EDIT MODEL PATHS FOR YOUR WINDOWS COMPUTER
# ============================================================
ROOT = Path(r"C:\Users\ASUS\Documents\CODE\badmintonlab\SmashMentor")
POSE_MODEL_PATH = ROOT / "yolov8n-pose.pt"
HIT_MODEL_PATH = ROOT  / "hit_detector" / "best_hit_detector.pt"
CLASSIFIER_DIR = ROOT  / "bfmd_pose_21_5class_no_drop_bigru_v3"
CLASSIFIER_PATH = CLASSIFIER_DIR / "best_model_pose_only_v3.keras"
CONFIG_PATH = CLASSIFIER_DIR / "config_pose_only_v3.json"

HOST = "0.0.0.0"
PORT = 8000
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
YOLO_CONF = 0.35
YOLO_IMGSZ = 640
POSE_FRAMES = 21
POSE_FEATURES = 51
MIN_HIT_PROB = 0.60
CONFIRM_FRAMES = 3
MIN_HIT_GAP = 15
MIN_VALID_RATIO = 0.60
MIN_KP_CONF = 0.25
JPEG_QUALITY = 85
UPLOAD_DIR = Path(__file__).parent / "uploaded_videos"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# GOLDEN-ANGLE SCORING CONFIG
# ============================================================
# Point this to the folder created by the BFMD golden-angle preparation script.
# It must contain golden_angle_reference.csv.
GOLDEN_DIR = Path(
    r"C:\\Users\\LENOVO\\Desktop\\SmashVision\\dataset\\bfmd_pose_21_5class_no_drop\\analysis\\golden_angles_pose_only_v3"
)
GOLDEN_REFERENCE_PATH = GOLDEN_DIR / "golden_angle_reference.csv"

# Results are grouped by match/session, then by predicted shot class.
RESULTS_DIR = Path(__file__).parent / "match_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ANGLE_PHASES = {
    "before_hit": range(0, 10),  # frames -10 ... -1
    "hit": [10],                 # frame 0
    "after_hit": range(11, 21),  # frames +1 ... +10
}
ANGLE_MIN_CONF = 0.25
ANGLE_MIN_VALID_POINTS = 3

# ============================================================
# APP + SHARED STATE
# ============================================================
app = FastAPI(title="SmashVision Offline Video Analysis Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

state_lock = threading.RLock()
selection_condition = threading.Condition(state_lock)
state = {
    "phase": "idle",
    "event": "Server ready. Start the Raspberry Pi camera client, then press START.",
    "session_id": None,
    "recording_requested": False,
    "pi_last_seen": 0.0,
    "video_name": None,
    "video_path": None,
    "video_fps": 0.0,
    "video_frames": 0,
    "processed_frames": 0,
    "progress": 0.0,
    "target_id": None,
    "selection_required": False,
    "selection_reason": None,
    "detections": [],
    "jpeg": None,
    "last_hit": None,
    "error": None,
}

# Model globals are populated by load_models().
pose_model = None
hit_model = None
classifier = None
hit_window = 30
hit_threshold = 0.60
MEAN_X = STD_X = MEAN_Y = STD_Y = 0.0
CLASS_NAMES = ["smash", "drive", "net_shot", "lift", "block"]
processing_thread = None
GOLDEN_REFERENCE = {}
GOLDEN_REFERENCE_LOADED = False


class HitDetector(nn.Module):
    def __init__(self, input_size=51, hidden_size=96, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.dropout(self.norm(out[:, -1, :])))


def load_models():
    global pose_model, hit_model, classifier, hit_window, hit_threshold
    global MEAN_X, STD_X, MEAN_Y, STD_Y, CLASS_NAMES

    for path in [POSE_MODEL_PATH, HIT_MODEL_PATH, CLASSIFIER_PATH, CONFIG_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing model file: {path}")

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    expected = ["smash", "drive", "net_shot", "lift", "block"]
    if cfg.get("class_names") != expected or cfg.get("input_features") != "pose_only":
        raise ValueError("Classifier config does not match V8 pose-only 5-class model.")

    stats = cfg["pose_normalization"]
    MEAN_X, STD_X = float(stats["mean_x"]), float(stats["std_x"])
    MEAN_Y, STD_Y = float(stats["mean_y"]), float(stats["std_y"])
    CLASS_NAMES = cfg["class_names"]

    classifier = tf.keras.models.load_model(CLASSIFIER_PATH, compile=False)
    if tuple(classifier.input_shape[1:]) != (POSE_FRAMES, POSE_FEATURES):
        raise ValueError(f"Classifier input shape mismatch: {classifier.input_shape}")

    try:
        ckpt = torch.load(HIT_MODEL_PATH, map_location=DEVICE, weights_only=False)
    except TypeError:
        ckpt = torch.load(HIT_MODEL_PATH, map_location=DEVICE)

    hit_window = int(ckpt.get("window", 30))
    hit_model = HitDetector(
        input_size=int(ckpt.get("input_size", 51)),
        hidden_size=int(ckpt.get("hidden_size", 96)),
        num_layers=int(ckpt.get("num_layers", 2)),
    ).to(DEVICE)
    weights = ckpt.get("model_state", ckpt.get("state_dict"))
    if weights is None:
        raise KeyError("Hit detector checkpoint has no model_state/state_dict")
    hit_model.load_state_dict(weights, strict=True)
    hit_model.eval()
    hit_threshold = max(float(ckpt.get("threshold", 0.5)), MIN_HIT_PROB)
    pose_model = YOLO(str(POSE_MODEL_PATH))
    print(f"Models loaded. Device={DEVICE}; hit_window={hit_window}; threshold={hit_threshold:.3f}")


def pose_hit_features(kp, box):
    x1, y1, x2, y2 = box
    points = kp.copy().astype(np.float32)
    points[:, 0] = (points[:, 0] - x1) / max(x2 - x1, 1)
    points[:, 1] = (points[:, 1] - y1) / max(y2 - y1, 1)
    return points.reshape(POSE_FEATURES)


def pose_global_features(kp, width, height):
    points = kp.copy().astype(np.float32)
    points[:, 0] /= max(width, 1)
    points[:, 1] /= max(height, 1)
    return points.reshape(POSE_FEATURES)


def normalize_classifier(sequence):
    points = sequence.copy().astype(np.float32).reshape(POSE_FRAMES, 17, 3)
    x, y, confidence = points[..., 0], points[..., 1], points[..., 2]
    visible = (confidence > 0) & np.isfinite(x) & np.isfinite(y)
    x = (x - MEAN_X) / max(STD_X, 1e-8)
    y = (y - MEAN_Y) / max(STD_Y, 1e-8)
    x[~visible] = 0
    y[~visible] = 0
    points[..., 0], points[..., 1], points[..., 2] = x, y, confidence
    return points.reshape(POSE_FRAMES, POSE_FEATURES).astype(np.float32)


def classify(sequence):
    sequence = sequence[-POSE_FRAMES:]
    if len(sequence) < POSE_FRAMES:
        sequence = np.concatenate(
            [np.repeat(sequence[:1], POSE_FRAMES - len(sequence), axis=0), sequence], axis=0
        )
    probabilities = classifier.predict(normalize_classifier(sequence)[None, ...], verbose=0)[0]
    top = np.argsort(probabilities)[::-1][:3]
    return [
        {"class": CLASS_NAMES[int(i)], "confidence": float(probabilities[i])}
        for i in top
    ]


# ============================================================
# GOLDEN-ANGLE SCORING
# ============================================================
# COCO-17 keypoint order used by YOLOv8-Pose and the BFMD pose dataset:
# 5 L-shoulder, 6 R-shoulder, 7 L-elbow, 8 R-elbow,
# 9 L-wrist, 10 R-wrist, 11 L-hip, 12 R-hip,
# 13 L-knee, 14 R-knee, 15 L-ankle, 16 R-ankle.

ANGLE_TRIPLETS = {
    "left_elbow": (5, 7, 9),
    "right_elbow": (6, 8, 10),
    "left_shoulder": (7, 5, 11),
    "right_shoulder": (8, 6, 12),
    "left_hip": (5, 11, 13),
    "right_hip": (6, 12, 14),
    "left_knee": (11, 13, 15),
    "right_knee": (12, 14, 16),
}


def _angle_3points(a, b, c):
    """Return the 2D included angle ABC in degrees."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-8:
        return None
    cosine = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def calculate_frame_angles(pose_flat, image_width, image_height):
    """
    pose_flat: 51 features = 17 COCO keypoints * (x_norm, y_norm, confidence).
    Convert normalized coordinates back to image-pixel proportions before
    computing angles, so x/y aspect ratio is respected.
    """
    points = np.asarray(pose_flat, dtype=np.float32).reshape(17, 3)
    xy = points[:, :2].copy()
    conf = points[:, 2]
    xy[:, 0] *= float(image_width)
    xy[:, 1] *= float(image_height)

    result = {}
    for name, (ia, ib, ic) in ANGLE_TRIPLETS.items():
        if min(conf[ia], conf[ib], conf[ic]) < ANGLE_MIN_CONF:
            result[name] = None
        else:
            result[name] = _angle_3points(xy[ia], xy[ib], xy[ic])

    # Trunk lean: angle between hip-midpoint -> shoulder-midpoint and vertical.
    required = [5, 6, 11, 12]
    if min(conf[required]) >= ANGLE_MIN_CONF:
        shoulder_mid = (xy[5] + xy[6]) / 2.0
        hip_mid = (xy[11] + xy[12]) / 2.0
        trunk = shoulder_mid - hip_mid
        norm = np.linalg.norm(trunk)
        if norm > 1e-8:
            # Image vertical axis; absolute angle from upright.
            vertical = np.array([0.0, -1.0])
            result["trunk_lean"] = float(
                np.degrees(np.arccos(np.clip(np.dot(trunk, vertical) / norm, -1.0, 1.0)))
            )
        else:
            result["trunk_lean"] = None
    else:
        result["trunk_lean"] = None

    return result


def load_golden_reference():
    """
    Load the reference table once. Expected columns:
    class_name, phase, joint, sample_count, mean_deg, std_deg,
    median_deg, q25_deg, q75_deg, ...
    """
    global GOLDEN_REFERENCE, GOLDEN_REFERENCE_LOADED

    if not GOLDEN_REFERENCE_PATH.exists():
        raise FileNotFoundError(
            "Cannot find golden-angle reference CSV: "
            f"{GOLDEN_REFERENCE_PATH}. Update GOLDEN_DIR in host_server.py."
        )

    import pandas as pd
    df = pd.read_csv(GOLDEN_REFERENCE_PATH)

    required = {
        "class_name", "phase", "joint", "median_deg",
        "std_deg", "q25_deg", "q75_deg"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            "golden_angle_reference.csv is missing columns: "
            + ", ".join(sorted(missing))
        )

    ref = {}
    for row in df.to_dict("records"):
        key = (str(row["class_name"]), str(row["phase"]), str(row["joint"]))
        ref[key] = {
            "median": float(row["median_deg"]) if pd.notna(row["median_deg"]) else np.nan,
            "std": float(row["std_deg"]) if pd.notna(row["std_deg"]) else np.nan,
            "q25": float(row["q25_deg"]) if pd.notna(row["q25_deg"]) else np.nan,
            "q75": float(row["q75_deg"]) if pd.notna(row["q75_deg"]) else np.nan,
            "sample_count": (
                int(row["sample_count"])
                if "sample_count" in row and pd.notna(row["sample_count"])
                else 0
            ),
        }

    if not ref:
        raise ValueError("Golden-angle reference CSV contains no usable rows.")

    GOLDEN_REFERENCE = ref
    GOLDEN_REFERENCE_LOADED = True
    print(f"Loaded {len(ref)} golden-angle reference entries from {GOLDEN_REFERENCE_PATH}")


def _phase_angle_medians(sequence, width, height):
    """Calculate one median angle per joint for each of the 3 stroke phases."""
    per_frame = [
        calculate_frame_angles(frame, width, height)
        for frame in sequence
    ]
    phase_values = {}
    for phase, indices in ANGLE_PHASES.items():
        phase_values[phase] = {}
        for joint in list(ANGLE_TRIPLETS.keys()) + ["trunk_lean"]:
            vals = [
                per_frame[i].get(joint)
                for i in indices
                if i < len(per_frame) and per_frame[i].get(joint) is not None
            ]
            phase_values[phase][joint] = (
                float(np.median(vals)) if len(vals) >= ANGLE_MIN_VALID_POINTS else None
            )
    return phase_values


def score_against_golden_angles(sequence, predicted_class, width, height):
    """
    Compare each phase/joint median with the BFMD reference for the predicted class.
    Per-joint score = 100 * exp(-0.5 * z^2), where z is robust deviation from
    reference median. This measures similarity to BFMD examples, not an
    absolute or medically validated ideal-technique score.
    """
    if not GOLDEN_REFERENCE_LOADED:
        load_golden_reference()

    phase_angles = _phase_angle_medians(sequence, width, height)
    details = []
    phase_scores = {}

    for phase, joints in phase_angles.items():
        this_phase = []
        for joint, actual in joints.items():
            if actual is None:
                continue

            ref = GOLDEN_REFERENCE.get((predicted_class, phase, joint))
            if ref is None or not np.isfinite(ref["median"]):
                continue

            # Prefer IQR-derived robust sigma; fall back to standard deviation.
            iqr_sigma = (ref["q75"] - ref["q25"]) / 1.349
            sigma = iqr_sigma if np.isfinite(iqr_sigma) and iqr_sigma > 1e-6 else ref["std"]
            if not np.isfinite(sigma) or sigma < 1e-6:
                sigma = 8.0  # conservative 8-degree floor for near-constant references

            deviation = float(actual - ref["median"])
            z = abs(deviation) / max(float(sigma), 5.0)
            joint_score = float(100.0 * math.exp(-0.5 * z * z))
            this_phase.append(joint_score)

            details.append({
                "phase": phase,
                "joint": joint,
                "actual_angle_deg": round(float(actual), 2),
                "reference_median_deg": round(float(ref["median"]), 2),
                "reference_q25_deg": round(float(ref["q25"]), 2) if np.isfinite(ref["q25"]) else None,
                "reference_q75_deg": round(float(ref["q75"]), 2) if np.isfinite(ref["q75"]) else None,
                "deviation_deg": round(deviation, 2),
                "score": round(joint_score, 2),
                "reference_sample_count": ref["sample_count"],
            })

        phase_scores[phase] = round(float(np.mean(this_phase)), 2) if this_phase else None

    all_scores = [x["score"] for x in details]
    overall = round(float(np.mean(all_scores)), 2) if all_scores else None

    return {
        "scoring_method": "BFMD reference similarity; robust z-score with Gaussian score",
        "predicted_class": predicted_class,
        "overall_score": overall,
        "phase_scores": phase_scores,
        "joint_details": details,
        "angles_by_phase": {
            phase: {
                joint: round(value, 2) if value is not None else None
                for joint, value in joints.items()
            }
            for phase, joints in phase_angles.items()
        },
        "score_interpretation": (
            "Similarity score against BFMD reference-angle distributions; "
            "not a universal optimal-technique or injury-risk score."
        ),
    }


def create_match_result_folder(video_path, session_id):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(video_path).stem)[:50]
    folder = RESULTS_DIR / f"{timestamp}_{safe_stem}_{session_id[:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    for class_name in CLASS_NAMES:
        (folder / class_name).mkdir(exist_ok=True)
    return folder


def save_hit_result(match_folder, hit_event):
    """Save each detected stroke under its predicted-class folder."""
    class_name = hit_event["predictions"][0]["class"]
    class_folder = match_folder / class_name
    class_folder.mkdir(parents=True, exist_ok=True)

    hit_no = int(hit_event["hit_number"])
    filename = f"hit_{hit_no:03d}_frame_{hit_event['frame']:06d}"
    json_path = class_folder / f"{filename}.json"
    json_path.write_text(
        json.dumps(hit_event, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    score = hit_event.get("score", {})
    flat_row = {
        "hit_number": hit_no,
        "frame": hit_event["frame"],
        "timestamp_seconds": hit_event.get("timestamp_seconds"),
        "target_id": hit_event.get("target_id"),
        "predicted_class": class_name,
        "prediction_confidence": hit_event["predictions"][0]["confidence"],
        "overall_score": score.get("overall_score"),
        "before_hit_score": score.get("phase_scores", {}).get("before_hit"),
        "hit_score": score.get("phase_scores", {}).get("hit"),
        "after_hit_score": score.get("phase_scores", {}).get("after_hit"),
        "json_file": json_path.name,
    }
    csv_path = class_folder / "scores.csv"
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(flat_row)

    return str(json_path)


def clear_temporal_state(history, candidate_state):
    history.clear()
    candidate_state["streak"] = 0


def make_detections(result):
    detections, tracked = [], {}
    if (
        result.boxes is None or result.boxes.id is None or result.keypoints is None
    ):
        return detections, tracked
    ids = result.boxes.id.int().cpu().tolist()
    boxes = result.boxes.xyxy.cpu().numpy()
    keypoints = result.keypoints.data.cpu().numpy()
    for i, track_id in enumerate(ids):
        if i >= len(boxes) or i >= len(keypoints):
            continue
        box = boxes[i].astype(int).tolist()
        track_id = int(track_id)
        detections.append({"track_id": track_id, "box": box})
        tracked[track_id] = (keypoints[i], box)
    return detections, tracked


def encode_annotated_frame(frame, detections, target_id=None):
    output = frame.copy()
    for item in detections:
        x1, y1, x2, y2 = item["box"]
        is_target = target_id is not None and item["track_id"] == target_id
        color = (0, 220, 0) if is_target else (255, 170, 0)
        label = f"TARGET ID {target_id}" if is_target else f"ID {item['track_id']}"
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(output, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    ok, encoded = cv2.imencode(".jpg", output, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return encoded.tobytes() if ok else None


def publish_selection_frame(frame, detections, reason):
    jpeg = encode_annotated_frame(frame, detections)
    with selection_condition:
        state["phase"] = "waiting_selection"
        state["selection_required"] = True
        state["selection_reason"] = reason
        state["target_id"] = None
        state["detections"] = detections
        state["jpeg"] = jpeg
        state["event"] = reason
        selection_condition.notify_all()
        # Wait here: the video reader does not advance until a player is selected.
        while state["phase"] == "waiting_selection" and state["target_id"] is None:
            selection_condition.wait(timeout=0.5)
        if state["phase"] == "stopping":
            return None
        # -1 is the explicit "advance one frame" signal from the web UI.
        if state["target_id"] is None:
            return -1
        return state["target_id"]


def process_video(video_path: Path, session_id: str):
    history = deque(maxlen=max(hit_window, POSE_FRAMES))
    # Keep raw pose windows separately so the 21-frame scoring window can be
    # centered on the detected hit (same alignment as BFMD training windows).
    pose_buffer = deque(maxlen=120)
    pending_hit = None
    match_folder = create_match_result_folder(video_path, session_id)
    hit_counter = 0
    candidate_state = {"streak": 0}
    last_hit_frame = -10**9
    frame_no = 0
    current_target_id = None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open uploaded video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    with state_lock:
        state["video_frames"] = total_frames
        state["video_fps"] = fps
        state["processed_frames"] = 0
        state["progress"] = 0.0
        state["phase"] = "processing"
        state["event"] = "Video uploaded. Starting frame-by-frame AI analysis..."

    # New video: start a clean ByteTrack session.
    try:
        predictor = getattr(pose_model, "predictor", None)
        trackers = getattr(predictor, "trackers", None)
        if trackers:
            for tracker in trackers:
                if hasattr(tracker, "reset"):
                    tracker.reset()
    except Exception:
        pass

    while True:
        with state_lock:
            if state["session_id"] != session_id or state["phase"] == "stopping":
                break
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        height, width = frame.shape[:2]

        result = pose_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=YOLO_CONF,
            imgsz=YOLO_IMGSZ,
            verbose=False,
            device=DEVICE,
        )[0]
        detections, tracked = make_detections(result)

        with state_lock:
            state["processed_frames"] = frame_no
            state["progress"] = round((frame_no / total_frames) * 100, 2) if total_frames else 0.0
            state["detections"] = detections

        # Initial selection or re-selection after target loss.
        if current_target_id is None:
            reason = "SELECT A PLAYER TO START ANALYSIS" if frame_no == 1 else "TARGET LOST - SELECT A PLAYER TO CONTINUE"
            selected = publish_selection_frame(frame, detections, reason)
            if selected is None:
                break
            if selected == -1:
                continue
            current_target_id = selected
            clear_temporal_state(history, candidate_state)
            last_hit_frame = -10**9

        target_item = tracked.get(current_target_id)
        if target_item is None:
            # Pause at this exact frame. Do not advance or silently switch to the opponent.
            clear_temporal_state(history, candidate_state)
            current_target_id = None
            selected = publish_selection_frame(
                frame, detections, "TARGET LOST - SELECT A PLAYER TO CONTINUE"
            )
            if selected is None:
                break
            if selected == -1:
                continue
            current_target_id = selected
            clear_temporal_state(history, candidate_state)
            last_hit_frame = -10**9
            target_item = tracked.get(current_target_id)
            if target_item is None:
                # Should not happen because the API only accepts visible IDs; safely retry
                # selection on the same frame if the tracker changed between requests.
                current_target_id = None
                continue

        kp, box = target_item
        valid_pose = (
            kp.shape == (17, 3)
            and np.isfinite(kp).all()
            and np.mean(kp[:, 2] >= MIN_KP_CONF) >= MIN_VALID_RATIO
        )
        if not valid_pose:
            clear_temporal_state(history, candidate_state)
        else:
            global_pose = pose_global_features(kp, width, height)
            pose_buffer.append({"frame": frame_no, "global": global_pose})
            history.append({
                "hit": pose_hit_features(kp, box),
                "global": global_pose,
                "id": current_target_id,
                "frame": frame_no,
            })
            hit_probability = None
            if len(history) >= hit_window:
                recent_hit = list(history)[-hit_window:]
                contiguous = all(
                    recent_hit[j]["frame"] + 1 == recent_hit[j + 1]["frame"]
                    for j in range(len(recent_hit) - 1)
                )
                same_target = all(x["id"] == current_target_id for x in recent_hit)
                if contiguous and same_target:
                    model_input = torch.from_numpy(
                        np.asarray([x["hit"] for x in recent_hit], dtype=np.float32)
                    )[None].to(DEVICE)
                    with torch.no_grad():
                        hit_probability = float(torch.sigmoid(hit_model(model_input)).item())

            if (
                hit_probability is not None
                and hit_probability >= hit_threshold
                and frame_no - last_hit_frame >= MIN_HIT_GAP
                and pending_hit is None
            ):
                if candidate_state["streak"] == 0:
                    candidate_state["first_probability"] = hit_probability
                candidate_state["streak"] += 1
            else:
                candidate_state["streak"] = 0

            # The first positive frame is treated as the hit center. Wait for
            # 10 post-hit frames before classifying/scoring the centered window.
            if (
                candidate_state["streak"] >= CONFIRM_FRAMES
                and len(history) >= POSE_FRAMES
                and pending_hit is None
            ):
                event_frame = frame_no - CONFIRM_FRAMES + 1
                pending_hit = {
                    "frame": event_frame,
                    "hit_probability": float(candidate_state.get("first_probability", hit_probability)),
                    "target_id": current_target_id,
                }
                last_hit_frame = event_frame
                candidate_state["streak"] = 0
                history.clear()

        # Process a confirmed hit only after the full centered 21-frame window
        # (10 before + hit frame + 10 after) has been collected.
        if pending_hit is not None and frame_no >= pending_hit["frame"] + 10:
            first_frame = pending_hit["frame"] - 10
            last_frame = pending_hit["frame"] + 10
            frame_lookup = {item["frame"]: item["global"] for item in pose_buffer}
            expected_frames = list(range(first_frame, last_frame + 1))

            if all(f in frame_lookup for f in expected_frames):
                pose_sequence = np.asarray(
                    [frame_lookup[f] for f in expected_frames], dtype=np.float32
                )
                predictions = classify(pose_sequence)
                predicted_class = predictions[0]["class"]
                score_result = score_against_golden_angles(
                    pose_sequence, predicted_class, width, height
                )
                hit_counter += 1
                hit_event = {
                    "hit_number": hit_counter,
                    "frame": pending_hit["frame"],
                    "timestamp_seconds": (
                        round(pending_hit["frame"] / fps, 3) if fps > 0 else None
                    ),
                    "target_id": pending_hit["target_id"],
                    "hit_probability": pending_hit["hit_probability"],
                    "predictions": predictions,
                    "score": score_result,
                    "pose_window_frames": [first_frame, last_frame],
                }
                saved_json = save_hit_result(match_folder, hit_event)
                hit_event["saved_result_json"] = saved_json
                with state_lock:
                    state["last_hit"] = hit_event
                    state["event"] = (
                        f"Hit detected: {predicted_class} | "
                        f"Golden-angle score: {score_result['overall_score']}"
                    )
                print("[HIT]", json.dumps(hit_event, ensure_ascii=False))
            else:
                missing = [f for f in expected_frames if f not in frame_lookup]
                print(
                    f"[HIT WINDOW SKIPPED] center={pending_hit['frame']}; "
                    f"missing pose frames={missing[:10]}"
                )
                with state_lock:
                    state["event"] = (
                        f"Hit at frame {pending_hit['frame']} detected, "
                        "but pose window was incomplete; score not generated."
                    )
            pending_hit = None

        # During normal inference, the web UI shows a processing screen, not live video.
        with state_lock:
            state["phase"] = "processing"
            state["selection_required"] = False
            state["selection_reason"] = None
            state["target_id"] = current_target_id
            state["detections"] = detections

    cap.release()
    match_summary = {
        "session_id": session_id,
        "video_name": Path(video_path).name,
        "total_detected_hits": hit_counter,
        "result_folder": str(match_folder),
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "class_folders": CLASS_NAMES,
    }
    (match_folder / "match_summary.json").write_text(
        json.dumps(match_summary, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    with state_lock:
        if state["session_id"] == session_id and state["phase"] != "stopping":
            state["phase"] = "completed"
            state["selection_required"] = False
            state["event"] = "Video analysis completed."
            state["progress"] = 100.0
            state["target_id"] = current_target_id


def processing_entry(video_path: Path, session_id: str):
    try:
        process_video(video_path, session_id)
    except Exception as exc:
        print("PROCESSING ERROR:", repr(exc))
        with state_lock:
            state["phase"] = "error"
            state["error"] = str(exc)
            state["event"] = f"Processing error: {exc}"
            state["selection_required"] = False


@app.get("/")
def home():
   return HTMLResponse((Path(__file__).parent / "web" / "index.html").read_text(encoding="utf-8"))

@app.get("/api/status")
def get_status():
    with state_lock:
        pi_online = (time.time() - state["pi_last_seen"]) < 5.0
        return {
            "phase": state["phase"],
            "event": state["event"],
            "session_id": state["session_id"],
            "pi_connected": pi_online,
            "video_name": state["video_name"],
            "video_fps": state["video_fps"],
            "video_frames": state["video_frames"],
            "processed_frames": state["processed_frames"],
            "progress": state["progress"],
            "target_id": state["target_id"],
            "selection_required": state["selection_required"],
            "selection_reason": state["selection_reason"],
            "detections": state["detections"],
            "last_hit": state["last_hit"],
            "error": state["error"],
        }


@app.get("/api/pi/command")
def pi_command():
    with state_lock:
        state["pi_last_seen"] = time.time()
        if state["recording_requested"] and state["phase"] == "recording_starting":
            state["phase"] = "recording"
            state["event"] = "Raspberry Pi is recording the complete video locally."
        return {
            "record": state["recording_requested"],
            "session_id": state["session_id"],
        }


@app.post("/api/start")
def start_recording():
    with state_lock:
        if state["phase"] in {"recording_starting", "recording", "waiting_upload", "uploading", "processing", "waiting_selection"}:
            raise HTTPException(status_code=409, detail="A session is already running.")
        state.update({
            "phase": "recording_starting",
            "event": "Waiting for Raspberry Pi to start recording...",
            "session_id": uuid.uuid4().hex,
            "recording_requested": True,
            "video_name": None,
            "video_path": None,
            "video_fps": 0.0,
            "video_frames": 0,
            "processed_frames": 0,
            "progress": 0.0,
            "target_id": None,
            "selection_required": False,
            "selection_reason": None,
            "detections": [],
            "jpeg": None,
            "last_hit": None,
            "error": None,
        })
        sid = state["session_id"]
    return {"ok": True, "session_id": sid, "message": "Recording requested on Raspberry Pi."}


@app.post("/api/stop")
def stop_recording():
    with state_lock:
        if state["phase"] not in {"recording_starting", "recording"}:
            raise HTTPException(status_code=409, detail="There is no active recording to stop.")
        state["recording_requested"] = False
        state["phase"] = "waiting_upload"
        state["event"] = "Stop requested. Waiting for Raspberry Pi to close and upload the video..."
    return {"ok": True, "message": "Stop requested. Raspberry Pi will upload the completed video."}


@app.post("/api/upload")
async def upload_video(session_id: str = Form(...), file: UploadFile = File(...)):
    with state_lock:
        if session_id != state["session_id"]:
            raise HTTPException(status_code=409, detail="Upload session does not match current session.")
        if state["recording_requested"]:
            raise HTTPException(status_code=409, detail="Stop recording before uploading.")
        if state["phase"] not in {"waiting_upload", "uploading"}:
            raise HTTPException(status_code=409, detail=f"Cannot upload while phase={state['phase']}")
        state["phase"] = "uploading"
        state["event"] = "Receiving video from Raspberry Pi..."

    safe_name = Path(file.filename or "recording.mp4").name
    destination = UPLOAD_DIR / f"{session_id}_{safe_name}"
    try:
        with destination.open("wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    with state_lock:
        state["video_name"] = safe_name
        state["video_path"] = str(destination)
        state["phase"] = "processing"
        state["event"] = "Video uploaded. Preparing AI analysis..."
        sid = state["session_id"]

    global processing_thread
    processing_thread = threading.Thread(target=processing_entry, args=(destination, sid), daemon=True)
    processing_thread.start()
    return {"ok": True, "message": "Video uploaded. AI processing started."}


@app.post("/api/target/{track_id}")
def select_target(track_id: int):
    with selection_condition:
        if state["phase"] != "waiting_selection" or not state["selection_required"]:
            raise HTTPException(status_code=409, detail="The server is not waiting for target selection.")
        visible_ids = {int(x["track_id"]) for x in state["detections"]}
        if track_id not in visible_ids:
            raise HTTPException(status_code=404, detail="Selected player is not visible in the paused frame.")
        state["target_id"] = track_id
        state["selection_required"] = False
        state["selection_reason"] = None
        state["phase"] = "processing"
        state["event"] = f"Target ID {track_id} selected. Resuming video analysis..."
        selection_condition.notify_all()
    return {"ok": True, "target_id": track_id}


@app.post("/api/skip-frame")
def skip_paused_frame():
    # Use only when the paused frame contains no visible player to select.
    with selection_condition:
        if state["phase"] != "waiting_selection":
            raise HTTPException(status_code=409, detail="Server is not paused for selection.")
        state["event"] = "Skipping this frame to search for visible players..."
        state["phase"] = "processing"
        state["selection_required"] = False
        state["target_id"] = None
        selection_condition.notify_all()
    return {"ok": True}


@app.get("/api/selection-frame.jpg")
def selection_frame():
    with state_lock:
        data = state["jpeg"] if state["selection_required"] else None
    if data is None:
        return Response(status_code=204)
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

WEB_DIR = Path(__file__).parent / "web"
UPLOAD_DIR = Path(__file__).parent / "uploaded_videos"
UPLOAD_DIR.mkdir(exist_ok=True)

@app.get("/api/videos")
def list_uploaded_videos():
    items = []
    for f in sorted(UPLOAD_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True):
        stat = f.stat()
        items.append({
            "filename": f.name,
            "size_mb": round(stat.st_size / (1024 * 1024), 2),
            "url": f"/uploaded_videos/{f.name}",
        })
    return {"videos": items}
import re
import shutil
from datetime import datetime

@app.post("/api/upload-video")
async def upload_web_video(
    file: UploadFile = File(...),
    title: str = Form(""),
):
    safe_base = re.sub(r"[^a-zA-Z0-9_-]+", "_", title.strip())[:40] or "web_upload"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{safe_base}_{stamp}.mp4"
    save_path = UPLOAD_DIR / filename

    with save_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    with state_lock:
        if state["phase"] in {"recording_starting", "recording", "waiting_upload", "uploading", "processing", "waiting_selection"}:
            save_path.unlink(missing_ok=True)
            raise HTTPException(status_code=409, detail="A session is already running.")
        sid = uuid.uuid4().hex
        state.update({
            "phase": "processing",
            "event": "Video uploaded from web. Starting AI analysis...",
            "session_id": sid,
            "recording_requested": False,
            "video_name": filename,
            "video_path": str(save_path),
            "video_fps": 0.0,
            "video_frames": 0,
            "processed_frames": 0,
            "progress": 0.0,
            "target_id": None,
            "selection_required": False,
            "selection_reason": None,
            "detections": [],
            "jpeg": None,
            "last_hit": None,
            "error": None,
        })

    global processing_thread
    processing_thread = threading.Thread(
        target=processing_entry, args=(save_path, sid), daemon=True
    )
    processing_thread.start()

    return {
        "ok": True,
        "session_id": sid,
        "filename": filename,
        "url": f"/uploaded_videos/{filename}",
        "message": "Video uploaded. AI analysis started.",
    }

app.mount("/uploaded_videos", StaticFiles(directory=UPLOAD_DIR), name="uploaded_videos")
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")

if __name__ == "__main__":
    load_models()
    load_golden_reference()
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
