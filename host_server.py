# fix preview
import csv
import hashlib
import json
import math
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
import torch
import torch.nn as nn
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
POSE_MODEL_PATH = ROOT / "yolov8n-pose.pt"
HIT_MODEL_PATH = ROOT / "hit_detector" / "best_hit_detector.pt"
CLASSIFIER_DIR = ROOT / "bfmd_pose_21_5class_no_drop_bigru_v3"
CLASSIFIER_PATH = CLASSIFIER_DIR / "best_model_pose_only_v3.keras"
CONFIG_PATH = CLASSIFIER_DIR / "config_pose_only_v3.json"

WEB_DIR = ROOT / "web"
WEB_DIR.mkdir(parents=True, exist_ok=True)

UPLOAD_DIR = ROOT / "uploaded_videos"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR = ROOT / "match_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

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

def _load_local_env_file():
    """Load simple KEY=VALUE entries from .env without requiring python-dotenv."""
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError as exc:
        print(f"[GEMINI] Cannot read .env: {exc}")


_load_local_env_file()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_TIMEOUT_SEC = float(os.environ.get("GEMINI_TIMEOUT_SEC", "20.0"))

JOINT_VI = {
    "left_elbow": "khuỷu tay trái",
    "right_elbow": "khuỷu tay phải",
    "left_shoulder": "vai trái",
    "right_shoulder": "vai phải",
    "left_hip": "hông trái",
    "right_hip": "hông phải",
    "left_knee": "gối trái",
    "right_knee": "gối phải",
    "trunk_lean": "độ nghiêng thân",
}

PHASE_VI = {
    "before_hit": "trước đánh",
    "hit": "lúc chạm cầu (keyframe)",
    "after_hit": "sau đánh",
}

STROKE_VI = {
    "smash": "Smash (Đập cầu)",
    "drive": "Drive (Tạt cầu)",
    "net_shot": "Net Shot (Bỏ nhỏ)",
    "lift": "Lift (Phông / Lốp)",
    "block": "Block (Chặn cầu)",
}


def find_golden_reference_path() -> Path:
    candidates = [
        ROOT / "golden_angle_reference.csv",
        ROOT / "golden_angles_pose_only_v3" / "golden_angle_reference.csv",
        CLASSIFIER_DIR / "golden_angle_reference.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    found = next(ROOT.rglob("golden_angle_reference.csv"), None)
    return found if found is not None else candidates[0]


GOLDEN_REFERENCE_PATH = find_golden_reference_path()

ANGLE_PHASES = {
    "before_hit": range(0, 10),
    "hit": [10],
    "after_hit": range(11, 21),
}
ANGLE_MIN_CONF = 0.25
ANGLE_MIN_VALID_POINTS = 3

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
    "preview_jpeg": None,
    "last_hit": None,
    "error": None,
    "skip_frames": 0,
    "skip_ignored_ids": set(),
}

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
_advice_cache = {}
_advice_cache_lock = threading.Lock()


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


class CoachAdviceRequest(BaseModel):
    stroke: str = "smash"
    overall_score: float | None = None
    phase_scores: dict | None = None
    angles_by_phase: dict | None = None
    joint_details: list | None = None
    hit_number: int | None = None
    frame: int | None = None
    timestamp_seconds: float | None = None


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

    print(
        f"Models loaded. Device={DEVICE}; "
        f"hit_window={hit_window}; threshold={hit_threshold:.3f}"
    )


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
            [
                np.repeat(
                    sequence[:1],
                    POSE_FRAMES - len(sequence),
                    axis=0,
                ),
                sequence,
            ],
            axis=0,
        )

    probabilities = classifier.predict(
        normalize_classifier(sequence)[None, ...],
        verbose=0,
    )[0]

    top = np.argsort(probabilities)[::-1][:3]

    return [
        {
            "class": CLASS_NAMES[int(i)],
            "confidence": float(probabilities[i]),
        }
        for i in top
    ]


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

    required = [5, 6, 11, 12]

    if min(conf[required]) >= ANGLE_MIN_CONF:
        shoulder_mid = (xy[5] + xy[6]) / 2.0
        hip_mid = (xy[11] + xy[12]) / 2.0
        trunk = shoulder_mid - hip_mid
        norm = np.linalg.norm(trunk)

        if norm > 1e-8:
            vertical = np.array([0.0, -1.0])
            result["trunk_lean"] = float(
                np.degrees(
                    np.arccos(
                        np.clip(
                            np.dot(trunk, vertical) / norm,
                            -1.0,
                            1.0,
                        )
                    )
                )
            )
        else:
            result["trunk_lean"] = None
    else:
        result["trunk_lean"] = None

    return result


def _parse_float(value):
    try:
        if value is None or str(value).strip() == "":
            return float("nan")
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def load_golden_reference(required_strict: bool = False):
    global GOLDEN_REFERENCE, GOLDEN_REFERENCE_LOADED, GOLDEN_REFERENCE_PATH

    GOLDEN_REFERENCE_PATH = find_golden_reference_path()

    if not GOLDEN_REFERENCE_PATH.exists():
        msg = (
            f"[WARNING] Golden-angle CSV not found at {GOLDEN_REFERENCE_PATH}. "
            "Server will still run, but golden-angle scoring will be skipped until "
            "you place golden_angle_reference.csv inside the SmashMentor folder."
        )

        if required_strict:
            raise FileNotFoundError(msg)

        print(msg)
        GOLDEN_REFERENCE = {}
        GOLDEN_REFERENCE_LOADED = False
        return False

    required_cols = {
        "class_name",
        "phase",
        "joint",
        "median_deg",
        "std_deg",
        "q25_deg",
        "q75_deg",
    }

    ref = {}

    with GOLDEN_REFERENCE_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        missing = required_cols - fieldnames

        if missing:
            raise ValueError(
                "golden_angle_reference.csv is missing columns: "
                + ", ".join(sorted(missing))
            )

        for row in reader:
            key = (
                str(row["class_name"]),
                str(row["phase"]),
                str(row["joint"]),
            )

            sample_val = _parse_float(row.get("sample_count"))

            ref[key] = {
                "median": _parse_float(row.get("median_deg")),
                "std": _parse_float(row.get("std_deg")),
                "q25": _parse_float(row.get("q25_deg")),
                "q75": _parse_float(row.get("q75_deg")),
                "sample_count": (
                    int(sample_val) if np.isfinite(sample_val) else 0
                ),
            }

    if not ref:
        print("[WARNING] Golden-angle reference CSV contains no usable rows.")
        GOLDEN_REFERENCE = {}
        GOLDEN_REFERENCE_LOADED = False
        return False

    GOLDEN_REFERENCE = ref
    GOLDEN_REFERENCE_LOADED = True

    print(
        f"Loaded {len(ref)} golden-angle reference entries "
        f"from {GOLDEN_REFERENCE_PATH}"
    )

    return True


def _phase_angle_medians(sequence, width, height):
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
                if i < len(per_frame)
                and per_frame[i].get(joint) is not None
                and np.isfinite(per_frame[i].get(joint))
            ]

            # "hit" is a single keyframe (index 10), so it can only
            # contribute one measurement. Before/after phases use 10 frames.
            min_points = 1 if phase == "hit" else ANGLE_MIN_VALID_POINTS

            phase_values[phase][joint] = (
                float(np.median(vals))
                if len(vals) >= min_points
                else None
            )

    return phase_values


def score_against_golden_angles(sequence, predicted_class, width, height):
    phase_angles = _phase_angle_medians(sequence, width, height)

    formatted_angles = {
        phase: {
            joint: round(value, 2) if value is not None else None
            for joint, value in joints.items()
        }
        for phase, joints in phase_angles.items()
    }

    if not GOLDEN_REFERENCE_LOADED:
        load_golden_reference(required_strict=False)

    if not GOLDEN_REFERENCE_LOADED:
        return {
            "scoring_method": "golden_angle_reference.csv not loaded",
            "predicted_class": predicted_class,
            "overall_score": None,
            "phase_scores": {
                "before_hit": None,
                "hit": None,
                "after_hit": None,
            },
            "joint_details": [],
            "angles_by_phase": formatted_angles,
            "score_interpretation": (
                "Joint angles were extracted, but golden_angle_reference.csv "
                "was not found."
            ),
        }

    details = []
    phase_scores = {}

    for phase, joints in phase_angles.items():
        this_phase = []

        for joint, actual in joints.items():
            if actual is None:
                continue

            ref = GOLDEN_REFERENCE.get(
                (predicted_class, phase, joint)
            )

            if ref is None or not np.isfinite(ref["median"]):
                continue

            iqr_sigma = (ref["q75"] - ref["q25"]) / 1.349

            sigma = (
                iqr_sigma
                if np.isfinite(iqr_sigma) and iqr_sigma > 1e-6
                else ref["std"]
            )

            if not np.isfinite(sigma) or sigma < 1e-6:
                sigma = 8.0

            deviation = float(actual - ref["median"])
            z = abs(deviation) / max(float(sigma), 5.0)
            joint_score = float(100.0 * math.exp(-0.5 * z * z))

            this_phase.append(joint_score)

            details.append({
                "phase": phase,
                "joint": joint,
                "actual_angle_deg": round(float(actual), 2),
                "reference_median_deg": round(float(ref["median"]), 2),
                "reference_q25_deg": (
                    round(float(ref["q25"]), 2)
                    if np.isfinite(ref["q25"])
                    else None
                ),
                "reference_q75_deg": (
                    round(float(ref["q75"]), 2)
                    if np.isfinite(ref["q75"])
                    else None
                ),
                "deviation_deg": round(deviation, 2),
                "score": round(joint_score, 2),
                "reference_sample_count": ref["sample_count"],
            })

        phase_scores[phase] = (
            round(float(np.mean(this_phase)), 2)
            if this_phase
            else None
        )

    all_scores = [x["score"] for x in details]
    overall = (
        round(float(np.mean(all_scores)), 2)
        if all_scores
        else None
    )

    return {
        "scoring_method": (
            "BFMD reference similarity; robust z-score with Gaussian score"
        ),
        "predicted_class": predicted_class,
        "overall_score": overall,
        "phase_scores": phase_scores,
        "joint_details": details,
        "angles_by_phase": formatted_angles,
        "score_interpretation": (
            "Similarity score against BFMD reference-angle distributions; "
            "not a universal optimal-technique or injury-risk score."
        ),
    }


def _build_enriched_comparisons(req: CoachAdviceRequest):
    stroke = (req.stroke or "smash").strip().lower()
    rows = []

    if isinstance(req.joint_details, list) and req.joint_details:
        for item in req.joint_details:
            if not isinstance(item, dict):
                continue
            joint = str(item.get("joint") or "")
            phase = str(item.get("phase") or "hit")
            actual = _parse_float(item.get("actual_angle_deg"))
            ref_med = _parse_float(item.get("reference_median_deg"))
            q25 = _parse_float(item.get("reference_q25_deg"))
            q75 = _parse_float(item.get("reference_q75_deg"))
            dev = _parse_float(item.get("deviation_deg"))
            score = _parse_float(item.get("score"))

            if not np.isfinite(ref_med) and GOLDEN_REFERENCE_LOADED:
                ref = GOLDEN_REFERENCE.get((stroke, phase, joint))
                if ref:
                    ref_med = ref["median"]
                    q25 = ref["q25"]
                    q75 = ref["q75"]

            if not np.isfinite(dev) and np.isfinite(actual) and np.isfinite(ref_med):
                dev = float(actual - ref_med)

            if np.isfinite(actual) and np.isfinite(ref_med):
                rows.append({
                    "joint": joint,
                    "joint_vi": JOINT_VI.get(joint, joint),
                    "phase": phase,
                    "phase_vi": PHASE_VI.get(phase, phase),
                    "actual_deg": round(float(actual), 1),
                    "reference_median_deg": round(float(ref_med), 1),
                    "reference_q25_deg": round(float(q25), 1) if np.isfinite(q25) else None,
                    "reference_q75_deg": round(float(q75), 1) if np.isfinite(q75) else None,
                    "deviation_deg": round(float(dev), 1) if np.isfinite(dev) else None,
                    "score": round(float(score), 1) if np.isfinite(score) else None,
                })

    if not rows and isinstance(req.angles_by_phase, dict):
        for phase, joints_map in req.angles_by_phase.items():
            if not isinstance(joints_map, dict):
                continue
            for joint, raw_val in joints_map.items():
                actual = _parse_float(raw_val)
                if not np.isfinite(actual):
                    continue
                ref = GOLDEN_REFERENCE.get((stroke, str(phase), str(joint))) if GOLDEN_REFERENCE_LOADED else None
                ref_med = ref["median"] if ref else float("nan")
                q25 = ref["q25"] if ref else float("nan")
                q75 = ref["q75"] if ref else float("nan")
                dev = float(actual - ref_med) if np.isfinite(ref_med) else float("nan")
                rows.append({
                    "joint": str(joint),
                    "joint_vi": JOINT_VI.get(str(joint), str(joint)),
                    "phase": str(phase),
                    "phase_vi": PHASE_VI.get(str(phase), str(phase)),
                    "actual_deg": round(float(actual), 1),
                    "reference_median_deg": round(float(ref_med), 1) if np.isfinite(ref_med) else None,
                    "reference_q25_deg": round(float(q25), 1) if np.isfinite(q25) else None,
                    "reference_q75_deg": round(float(q75), 1) if np.isfinite(q75) else None,
                    "deviation_deg": round(float(dev), 1) if np.isfinite(dev) else None,
                    "score": None,
                })

    rows.sort(
        key=lambda r: (
            0 if r["phase"] == "hit" else 1,
            r["score"] if r["score"] is not None else 50.0,
            -(abs(r["deviation_deg"]) if r["deviation_deg"] is not None else 0.0),
        )
    )
    return rows


def _plain_joint_guidance(joint: str, deviation: float) -> str:
    """Turn numeric angle differences into simple badminton coaching cues."""
    increase = float(deviation) < 0
    guidance = {
        "left_elbow": "duỗi cánh tay trái thoải mái hơn khi vung vợt, tránh co tay quá sớm" if increase else "co khuỷu tay trái tự nhiên hơn, tránh duỗi cứng tay",
        "right_elbow": "duỗi cánh tay phải thoải mái hơn khi vung vợt, tránh co tay quá sớm" if increase else "co khuỷu tay phải tự nhiên hơn, tránh duỗi cứng tay",
        "left_shoulder": "mở vai trái và nâng cánh tay lên cao hơn để tạo biên độ vung vợt tốt" if increase else "thả lỏng vai trái và thu cánh tay gần thân hơn, tránh gồng vai",
        "right_shoulder": "mở vai phải và nâng cánh tay lên cao hơn để tạo biên độ vung vợt tốt" if increase else "thả lỏng vai phải và thu cánh tay gần thân hơn, tránh gồng vai",
        "left_hip": "mở hông trái linh hoạt hơn khi xoay người" if increase else "giữ hông trái gọn và ổn định hơn khi xoay người",
        "right_hip": "mở hông phải linh hoạt hơn khi xoay người" if increase else "giữ hông phải gọn và ổn định hơn khi xoay người",
        "left_knee": "duỗi chân trái chủ động hơn khi đạp chân hoặc tiếp đất" if increase else "chùng gối trái mềm hơn để giữ thăng bằng và tránh tiếp đất cứng",
        "right_knee": "duỗi chân phải chủ động hơn khi đạp chân hoặc tiếp đất" if increase else "chùng gối phải mềm hơn để giữ thăng bằng và tránh tiếp đất cứng",
        "trunk_lean": "đưa thân người nghiêng về trước nhiều hơn một cách có kiểm soát" if increase else "giữ thân người thẳng và cân bằng hơn, tránh chúi người về trước",
    }
    return guidance.get(joint, "mở rộng chuyển động tự nhiên hơn" if increase else "thu gọn chuyển động và giữ tư thế ổn định hơn")


def _rule_based_advice(stroke: str, overall_score, rows: list) -> str:
    """Fallback coaching text that varies by stroke and the actual joints detected."""
    stroke_label = STROKE_VI.get(stroke, stroke)
    deviant = [
        r for r in rows
        if r.get("deviation_deg") is not None and abs(float(r["deviation_deg"])) >= 5.0
    ]

    if not deviant:
        if not rows:
            if not GOLDEN_REFERENCE_LOADED:
                return (
                    f"Chưa có dữ liệu mẫu để góp ý chính xác cho {stroke_label}. "
                    "Hãy kiểm tra file góc tham chiếu trước khi đánh giá kỹ thuật."
                )
            return (
                f"Video chưa cho thấy rõ các khớp cần thiết trong cú {stroke_label}. "
                "Bạn hãy quay ngang hoặc chéo phía trước, để toàn thân và vợt nằm trọn trong khung hình."
            )
        if overall_score is not None and float(overall_score) >= 80:
            return (
                f"Cú {stroke_label} này đã khá gần với mẫu tham chiếu. "
                "Hãy giữ nhịp di chuyển ổn định và chú ý đưa cơ thể trở về tư thế sẵn sàng ngay sau khi đánh."
            )
        return (
            f"Với cú {stroke_label}, dữ liệu hiện tại chưa chỉ ra một lỗi khớp nổi bật. "
            "Bạn nên tập trung vào sự phối hợp giữa chân, thân người và tay thay vì cố dùng sức ở riêng cánh tay."
        )

    phase_labels = {
        "before_hit": "Ở nhịp chuẩn bị",
        "hit": "Ngay khi tiếp xúc cầu",
        "after_hit": "Trong nhịp kết thúc",
    }
    stroke_cues = {
        "smash": "Ưu tiên tạo điểm tiếp xúc cao, xoay thân và thả lỏng cánh tay để vung vợt liền mạch.",
        "block": "Ưu tiên giữ mặt vợt ổn định, động tác gọn và nhanh chóng trở về tư thế phòng thủ.",
        "drive": "Ưu tiên giữ vợt trước người, dùng biên độ ngắn và đưa cầu đi nhanh, chắc.",
        "net_shot": "Ưu tiên hạ trọng tâm, bước chân nhẹ và điều khiển mặt vợt thật mềm ở gần lưới.",
        "lift": "Ưu tiên hạ trọng tâm, dùng lực từ chân và đưa mặt vợt hướng cầu lên cao, sâu về cuối sân.",
    }
    tips = []
    for row in deviant[:2]:
        phase = phase_labels.get(row.get("phase"), "Trong động tác")
        correction = _plain_joint_guidance(row.get("joint", ""), row["deviation_deg"])
        tips.append(f"{phase}, chú ý {correction}")

    cue = stroke_cues.get(stroke, "Giữ cơ thể cân bằng và phối hợp động tác nhịp nhàng.")
    return f"Với cú {stroke_label}, {'. '.join(tips)}. {cue}"


def _call_gemini_advice(req: CoachAdviceRequest, rows: list) -> str | None:
    if not GEMINI_API_KEY:
        return None

    stroke = (req.stroke or "smash").strip().lower()
    stroke_label = STROKE_VI.get(stroke, stroke)
    # Keep the input focused on the most important, measurable differences.
    useful_rows = [r for r in rows if r.get("deviation_deg") is not None]
    useful_rows.sort(key=lambda r: (
        0 if r.get("phase") == "hit" else 1,
        -abs(float(r.get("deviation_deg") or 0)),
    ))
    payload_summary = {
        "stroke": stroke,
        "stroke_label": stroke_label,
        "hit_number": req.hit_number,
        "frame": req.frame,
        "timestamp_seconds": req.timestamp_seconds,
        "overall_score": req.overall_score,
        "phase_scores": req.phase_scores,
        "joint_differences_for_coaching": useful_rows[:4],
    }

    # Include hit identity so two separate hits with similar measurements are not
    # forced to reuse exactly the same cached wording.
    cache_key = hashlib.sha256(json.dumps(
        {"model": GEMINI_MODEL, "data": payload_summary},
        sort_keys=True, ensure_ascii=False,
    ).encode("utf-8")).hexdigest()
    with _advice_cache_lock:
        if cache_key in _advice_cache:
            return _advice_cache[cache_key]

    style_options = [
        "Nói như huấn luyện viên đang góp ý trực tiếp sau một pha cầu.",
        "Mở đầu bằng lỗi quan trọng nhất, sau đó đưa ra một cách sửa dễ tập.",
        "Dùng lời nhắc ngắn gọn, thân thiện, tập trung vào cảm giác cơ thể khi thực hiện động tác.",
        "Giải thích ngắn vì sao cần sửa, rồi chỉ dẫn người chơi nên làm gì ở lần đánh tiếp theo.",
    ]
    style_index = ((req.hit_number or 1) + (req.frame or 0)) % len(style_options)
    system_instruction = (
        "Bạn là huấn luyện viên cầu lông có kinh nghiệm. Hãy tư vấn bằng tiếng Việt tự nhiên, "
        "dễ hiểu cho người chơi phong trào. Chỉ dựa vào dữ liệu được cung cấp; không tự suy đoán "
        "những lỗi không có trong dữ liệu. Không nhắc đến thuật toán, keyframe, góc tham chiếu, "
        "độ lệch, số đo, số độ hoặc ký hiệu độ. Không biến lời khuyên thành báo cáo kỹ thuật. "
        "Mỗi cú đánh phải được nhận xét riêng theo loại cú đánh và khớp/pha thực sự có vấn đề. "
        "Tránh câu chung chung như 'tập chậm trước rồi tăng tốc' nếu không cần thiết. "
        "Không lặp lại cùng một câu mở đầu hoặc cùng một khuôn câu cho mọi cú đánh. "
        "Chỉ đưa ra 2-3 câu ngắn, không dùng gạch đầu dòng, không chào hỏi."
    )
    prompt = (
        f"Hãy viết lời góp ý cho riêng cú đánh số {req.hit_number or 'không rõ'} này. "
        f"Loại cú đánh: {stroke_label}. {style_options[style_index]} "
        "Hãy ưu tiên lỗi ở thời điểm tiếp xúc cầu nếu có; nếu không, chọn lỗi quan trọng nhất "
        "ở pha chuẩn bị hoặc kết thúc. Nêu rõ bộ phận cơ thể và hành động người chơi nên thử "
        "ở lần đánh tiếp theo. Nếu dữ liệu không đủ để kết luận, hãy nói rõ điều đó thay vì bịa.\n"
        f"Dữ liệu phân tích: {json.dumps(payload_summary, ensure_ascii=False)}"
    )

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    )
    body = json.dumps({
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.75,
            "topP": 0.92,
            "maxOutputTokens": 220,
        },
    }).encode("utf-8")

    request = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=GEMINI_TIMEOUT_SEC) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        candidates = raw.get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        generated = " ".join(
            part.get("text", "").strip()
            for part in parts
            if isinstance(part, dict) and part.get("text")
        ).strip()
        generated = re.sub(r"\s+", " ", generated)
        # Reject technical angle reports even if the model ignores the instruction.
        if not generated or re.search(
            r"(?:\d+(?:[.,]\d+)?\s*°|tăng góc|giảm góc|keyframe|theo góc tham chiếu)",
            generated, re.IGNORECASE,
        ):
            print("[GEMINI] Empty or technical answer; using specific fallback.")
            return None

        with _advice_cache_lock:
            if len(_advice_cache) >= 512:
                _advice_cache.clear()
            _advice_cache[cache_key] = generated
        print(f"[GEMINI] Advice generated successfully for {stroke}, hit={req.hit_number}.")
        return generated
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1000]
        print(f"[GEMINI HTTP {exc.code}] {detail}")
        return None
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"[GEMINI ERROR] {exc}")
        return None


@app.post("/api/coach-advice")
def generate_coach_advice(req: CoachAdviceRequest):
    stroke = (req.stroke or "smash").strip().lower()
    rows = _build_enriched_comparisons(req)
    gemini_text = _call_gemini_advice(req, rows)

    if gemini_text:
        return {"advice": gemini_text, "source": f"gemini:{GEMINI_MODEL}"}

    return {
        "advice": _rule_based_advice(stroke, req.overall_score, rows),
        "source": "rule_fallback",
        "reason": "missing_api_key_or_gemini_request_failed",
    }


def create_match_result_folder(video_path, session_id):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_stem = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        Path(video_path).stem,
    )[:50]

    folder = RESULTS_DIR / (
        f"{timestamp}_{safe_stem}_{session_id[:8]}"
    )

    folder.mkdir(parents=True, exist_ok=True)

    for class_name in CLASS_NAMES:
        (folder / class_name).mkdir(exist_ok=True)

    return folder


def save_hit_result(match_folder, hit_event):
    class_name = hit_event["predictions"][0]["class"]
    class_folder = match_folder / class_name
    class_folder.mkdir(parents=True, exist_ok=True)

    hit_no = int(hit_event["hit_number"])
    filename = f"hit_{hit_no:03d}_frame_{hit_event['frame']:06d}"

    json_path = class_folder / f"{filename}.json"

    json_path.write_text(
        json.dumps(hit_event, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    score = hit_event.get("score", {})

    flat_row = {
        "hit_number": hit_no,
        "frame": hit_event["frame"],
        "timestamp_seconds": hit_event.get("timestamp_seconds"),
        "target_id": hit_event.get("target_id"),
        "predicted_class": class_name,
        "prediction_confidence": (
            hit_event["predictions"][0]["confidence"]
        ),
        "overall_score": score.get("overall_score"),
        "before_hit_score": score.get("phase_scores", {}).get("before_hit"),
        "hit_score": score.get("phase_scores", {}).get("hit"),
        "after_hit_score": score.get("phase_scores", {}).get("after_hit"),
        "json_file": json_path.name,
    }

    csv_path = class_folder / "scores.csv"
    write_header = not csv_path.exists()

    with csv_path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(flat_row.keys()),
        )

        if write_header:
            writer.writeheader()

        writer.writerow(flat_row)

    return str(json_path)


def find_match_result_folders(video_filename: str):
    safe_name = Path(video_filename).name
    safe_stem = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        Path(safe_name).stem,
    )[:50]

    matched = []

    if not RESULTS_DIR.exists():
        return matched

    for folder in sorted(
        RESULTS_DIR.iterdir(),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ):
        if not folder.is_dir():
            continue

        summary_file = folder / "match_summary.json"

        if summary_file.exists():
            try:
                summary = json.loads(
                    summary_file.read_text(encoding="utf-8")
                )

                if summary.get("video_name") == safe_name:
                    matched.append(folder)
                    continue
            except Exception:
                pass

        if safe_stem and f"_{safe_stem}_" in folder.name:
            matched.append(folder)

    return matched


def read_video_analysis_details(video_filename: str):
    safe_name = Path(video_filename).name
    folders = find_match_result_folders(safe_name)

    if not folders:
        return {
            "found": False,
            "video_name": safe_name,
            "total_hits": 0,
            "stroke_counts": {c: 0 for c in CLASS_NAMES},
            "avg_overall_score": None,
            "phase_averages": {
                "before_hit": None,
                "hit": None,
                "after_hit": None,
            },
            "hits": [],
        }

    latest_folder = folders[0]
    hits = []

    for class_name in CLASS_NAMES:
        class_dir = latest_folder / class_name

        if not class_dir.is_dir():
            continue

        for jf in sorted(class_dir.glob("hit_*.json")):
            try:
                data = json.loads(
                    jf.read_text(encoding="utf-8")
                )
                hits.append(data)
            except Exception:
                continue

    hits.sort(
        key=lambda item: (
            item.get("hit_number", 0),
            item.get("frame", 0),
        )
    )

    stroke_counts = {c: 0 for c in CLASS_NAMES}
    overall_scores = []
    phase_buckets = {
        "before_hit": [],
        "hit": [],
        "after_hit": [],
    }
    compact_hits = []

    for h in hits:
        stroke = (
            h.get("stroke")
            or (h.get("predictions") or [{}])[0].get("class")
            or "smash"
        )

        if stroke in stroke_counts:
            stroke_counts[stroke] += 1

        conf = h.get("confidence")

        if conf is None:
            conf = (
                h.get("predictions") or [{}]
            )[0].get("confidence", 0.0)

        score_obj = h.get("score") or {}
        overall = score_obj.get(
            "overall_score",
            h.get("overall_score"),
        )

        if overall is not None:
            overall_scores.append(float(overall))

        p_scores = score_obj.get("phase_scores") or {}

        for phase_key in phase_buckets:
            val = p_scores.get(phase_key)

            if val is not None:
                phase_buckets[phase_key].append(float(val))

        joint_details = score_obj.get("joint_details") or []

        worst_joints = sorted(
            [
                j for j in joint_details
                if j.get("score") is not None
            ],
            key=lambda j: j.get("score", 100.0),
        )[:3]

        compact_hits.append({
            "hit_number": h.get("hit_number"),
            "frame": h.get("frame"),
            "timestamp_seconds": h.get("timestamp_seconds"),
            "stroke": stroke,
            "confidence": round(float(conf), 4),
            "overall_score": (
                round(float(overall), 2)
                if overall is not None
                else None
            ),
            "phase_scores": p_scores,
            "angles_by_phase": score_obj.get("angles_by_phase"),
            "joint_details": joint_details,
            "worst_joints": worst_joints,
        })

    return {
        "found": True,
        "video_name": safe_name,
        "result_folder": latest_folder.name,
        "total_hits": len(compact_hits),
        "stroke_counts": stroke_counts,
        "avg_overall_score": (
            round(float(np.mean(overall_scores)), 2)
            if overall_scores
            else None
        ),
        "phase_averages": {
            k: round(float(np.mean(v)), 2) if v else None
            for k, v in phase_buckets.items()
        },
        "hits": compact_hits,
    }


def clear_temporal_state(history, candidate_state):
    history.clear()
    candidate_state["streak"] = 0


def should_skip_until_id_change(tracked: dict, ignored_ids: set) -> bool:
    if not ignored_ids:
        return False

    current_ids = set(tracked.keys())

    if not current_ids:
        return True

    return current_ids.issubset(ignored_ids)


def make_detections(result):
    detections, tracked = [], {}

    if (
        result.boxes is None
        or result.boxes.id is None
        or result.keypoints is None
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

        detections.append({
            "track_id": track_id,
            "box": box,
        })

        tracked[track_id] = (keypoints[i], box)

    return detections, tracked


def encode_annotated_frame(frame, detections, target_id=None, ignored_ids=None):
    ignored_ids = ignored_ids or set()
    output = frame.copy()

    for item in detections:
        x1, y1, x2, y2 = item["box"]
        tid = item["track_id"]

        is_target = target_id is not None and tid == target_id

        if is_target:
            color = (0, 220, 0)
            label = f"TARGET ID {target_id}"
        elif tid in ignored_ids:
            color = (160, 160, 160)
            label = f"ID {tid} (skipped)"
        else:
            color = (255, 170, 0)
            label = f"ID {tid}"

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            2,
        )

        cv2.putText(
            output,
            label,
            (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
        )

    ok, encoded = cv2.imencode(
        ".jpg",
        output,
        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
    )

    return encoded.tobytes() if ok else None


def publish_selection_frame(frame, detections, reason):
    with state_lock:
        ignored_ids = set(state.get("skip_ignored_ids", set()))

    jpeg = encode_annotated_frame(
        frame,
        detections,
        ignored_ids=ignored_ids,
    )

    with selection_condition:
        state["phase"] = "waiting_selection"
        state["selection_required"] = True
        state["selection_reason"] = reason
        state["target_id"] = None
        state["detections"] = detections
        state["jpeg"] = jpeg
        state["event"] = reason

        selection_condition.notify_all()

        while (
            state["phase"] == "waiting_selection"
            and state["target_id"] is None
        ):
            selection_condition.wait(timeout=0.5)

        if state["phase"] == "stopping":
            return None

        if state["target_id"] is None:
            return -1

        return state["target_id"]


def process_video(video_path: Path, session_id: str):
    history = deque(maxlen=max(hit_window, POSE_FRAMES))
    pose_buffer = deque(maxlen=120)
    pending_hit = None
    match_folder = create_match_result_folder(video_path, session_id)
    hit_counter = 0
    candidate_state = {"streak": 0}
    last_hit_frame = -10**9
    frame_no = 0
    current_target_id = None
    has_selected_once = False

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
        state["skip_frames"] = 0
        state["skip_ignored_ids"] = set()
        state["event"] = (
            "Video uploaded. Starting frame-by-frame AI analysis..."
        )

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
            if (
                state["session_id"] != session_id
                or state["phase"] == "stopping"
            ):
                break

        ok, frame = cap.read()

        if not ok:
            break

        frame_no += 1

        with state_lock:
            skip_now = state["skip_frames"] > 0

            if skip_now:
                state["skip_frames"] -= 1
                state["processed_frames"] = frame_no
                state["progress"] = (
                    round((frame_no / total_frames) * 100, 2)
                    if total_frames
                    else 0.0
                )
                state["event"] = (
                    f"Skipping frames... ({frame_no}/{total_frames})"
                )

        if skip_now:
            continue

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
            state["progress"] = (
                round((frame_no / total_frames) * 100, 2)
                if total_frames
                else 0.0
            )
            state["detections"] = detections
            ignored_ids = set(state["skip_ignored_ids"])

        if current_target_id is None:
            if not detections:
                with state_lock:
                    state["phase"] = "processing"
                    state["selection_required"] = False
                    state["target_id"] = None
                    state["event"] = (
                        f"Frame {frame_no}: No player detected, auto-skipping..."
                    )
                continue

            if should_skip_until_id_change(tracked, ignored_ids):
                with state_lock:
                    state["phase"] = "processing"
                    state["selection_required"] = False
                    state["target_id"] = None
                    state["event"] = (
                        f"Frame {frame_no}: Auto-skipping unchanged IDs "
                        f"{sorted(tracked.keys())} (waiting for new ID)..."
                    )
                continue

            reason = (
                "SELECT A PLAYER TO START ANALYSIS"
                if not has_selected_once
                else "ID CHANGED - SELECT A PLAYER OR SKIP"
                if ignored_ids
                else "TARGET LOST - SELECT A PLAYER OR SKIP"
            )

            selected = publish_selection_frame(
                frame,
                detections,
                reason,
            )

            if selected is None:
                break

            if selected == -1:
                continue

            current_target_id = selected
            has_selected_once = True

            with state_lock:
                state["skip_ignored_ids"] = set()

            clear_temporal_state(history, candidate_state)
            last_hit_frame = -10**9

        target_item = tracked.get(current_target_id)

        if target_item is None:
            clear_temporal_state(history, candidate_state)
            pending_hit = None
            current_target_id = None

            if not detections:
                with state_lock:
                    state["phase"] = "processing"
                    state["selection_required"] = False
                    state["target_id"] = None
                    state["event"] = (
                        f"Frame {frame_no}: No player detected, auto-skipping..."
                    )
                continue

            selected = publish_selection_frame(
                frame,
                detections,
                "TARGET LOST - SELECT A PLAYER OR SKIP",
            )

            if selected is None:
                break

            if selected == -1:
                continue

            current_target_id = selected
            has_selected_once = True

            with state_lock:
                state["skip_ignored_ids"] = set()

            clear_temporal_state(history, candidate_state)
            last_hit_frame = -10**9

            target_item = tracked.get(current_target_id)

            if target_item is None:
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

            pose_buffer.append({
                "frame": frame_no,
                "global": global_pose,
            })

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
                    recent_hit[j]["frame"] + 1
                    == recent_hit[j + 1]["frame"]
                    for j in range(len(recent_hit) - 1)
                )

                same_target = all(
                    x["id"] == current_target_id
                    for x in recent_hit
                )

                if contiguous and same_target:
                    model_input = torch.from_numpy(
                        np.asarray(
                            [x["hit"] for x in recent_hit],
                            dtype=np.float32,
                        )
                    )[None].to(DEVICE)

                    with torch.no_grad():
                        hit_probability = float(
                            torch.sigmoid(
                                hit_model(model_input)
                            ).item()
                        )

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

            if (
                candidate_state["streak"] >= CONFIRM_FRAMES
                and len(history) >= POSE_FRAMES
                and pending_hit is None
            ):
                event_frame = frame_no - CONFIRM_FRAMES + 1

                pending_hit = {
                    "frame": event_frame,
                    "hit_probability": float(
                        candidate_state.get(
                            "first_probability",
                            hit_probability,
                        )
                    ),
                    "target_id": current_target_id,
                }

                last_hit_frame = event_frame
                candidate_state["streak"] = 0
                history.clear()

        if (
            pending_hit is not None
            and frame_no >= pending_hit["frame"] + 10
        ):
            first_frame = pending_hit["frame"] - 10
            last_frame = pending_hit["frame"] + 10

            frame_lookup = {
                item["frame"]: item["global"]
                for item in pose_buffer
            }

            expected_frames = list(
                range(first_frame, last_frame + 1)
            )

            if all(f in frame_lookup for f in expected_frames):
                pose_sequence = np.asarray(
                    [frame_lookup[f] for f in expected_frames],
                    dtype=np.float32,
                )

                predictions = classify(pose_sequence)
                predicted_class = predictions[0]["class"]
                predicted_conf = float(
                    predictions[0]["confidence"]
                )

                score_result = score_against_golden_angles(
                    pose_sequence,
                    predicted_class,
                    width,
                    height,
                )

                hit_counter += 1

                hit_event = {
                    "hit_number": hit_counter,
                    "frame": pending_hit["frame"],
                    "timestamp_seconds": (
                        round(pending_hit["frame"] / fps, 3)
                        if fps > 0
                        else None
                    ),
                    "target_id": pending_hit["target_id"],
                    "hit_probability": pending_hit["hit_probability"],
                    "stroke": predicted_class,
                    "confidence": predicted_conf,
                    "overall_score": score_result.get("overall_score"),
                    "predictions": predictions,
                    "score": score_result,
                    "pose_window_frames": [
                        first_frame,
                        last_frame,
                    ],
                }

                saved_json = save_hit_result(
                    match_folder,
                    hit_event,
                )

                hit_event["saved_result_json"] = saved_json

                with state_lock:
                    state["last_hit"] = hit_event
                    state["event"] = (
                        f"Hit detected: {predicted_class} "
                        f"({predicted_conf * 100:.1f}%) | "
                        f"Golden-angle score: "
                        f"{score_result['overall_score']}"
                    )

                print(
                    "[HIT]",
                    json.dumps(
                        hit_event,
                        ensure_ascii=False,
                    ),
                )

            else:
                missing = [
                    f for f in expected_frames
                    if f not in frame_lookup
                ]

                print(
                    f"[HIT WINDOW SKIPPED] "
                    f"center={pending_hit['frame']}; "
                    f"missing pose frames={missing[:10]}"
                )

                with state_lock:
                    state["event"] = (
                        f"Hit at frame {pending_hit['frame']} detected, "
                        "but pose window was incomplete; score not generated."
                    )

            pending_hit = None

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
        json.dumps(
            match_summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    with state_lock:
        if (
            state["session_id"] == session_id
            and state["phase"] != "stopping"
        ):
            state["phase"] = "completed"
            state["selection_required"] = False
            state["skip_frames"] = 0
            state["skip_ignored_ids"] = set()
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
            state["skip_frames"] = 0
            state["skip_ignored_ids"] = set()


@app.get("/")
def home():
    web_index = WEB_DIR / "index.html"
    fallback_index = ROOT / "index.html"
    target = web_index if web_index.exists() else fallback_index

    if not target.exists():
        raise HTTPException(
            status_code=404,
            detail="index.html not found.",
        )

    return HTMLResponse(
        target.read_text(encoding="utf-8")
    )


@app.get("/api/status")
def get_status():
    with state_lock:
        pi_online = (
            time.time() - state["pi_last_seen"]
        ) < 5.0

        return {
            "phase": state["phase"],
            "event": state["event"],
            "session_id": state["session_id"],
            "pi_connected": pi_online,
            "preview_available": state["preview_jpeg"] is not None,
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
            "golden_reference_loaded": GOLDEN_REFERENCE_LOADED,
            "skip_ignored_ids": sorted(
                state["skip_ignored_ids"]
            ),
        }


@app.post("/api/pi/preview")
async def receive_pi_preview(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(
                status_code=400,
                detail="Empty preview image.",
            )

        if not image_data.startswith(b"\xff\xd8"):
            raise HTTPException(
                status_code=400,
                detail="Preview is not a valid JPEG image.",
            )

        with state_lock:
            state["preview_jpeg"] = image_data
            state["pi_last_seen"] = time.time()

        return {
            "ok": True,
            "message": "Preview received.",
        }

    finally:
        await file.close()


@app.get("/api/pi/preview.jpg")
def get_pi_preview():
    with state_lock:
        image_data = state.get("preview_jpeg")

    if image_data is None:
        return Response(status_code=204)

    return Response(
        content=image_data,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
        },
    )


@app.get("/api/pi/command")
def pi_command():
    with state_lock:
        state["pi_last_seen"] = time.time()

        if (
            state["recording_requested"]
            and state["phase"] == "recording_starting"
        ):
            state["phase"] = "recording"
            state["event"] = (
                "Raspberry Pi is recording the complete video locally."
            )

        return {
            "record": state["recording_requested"],
            "session_id": state["session_id"],
        }


@app.post("/api/start")
def start_recording():
    with state_lock:
        if state["phase"] in {
            "recording_starting",
            "recording",
            "waiting_upload",
            "uploading",
            "processing",
            "waiting_selection",
        }:
            raise HTTPException(
                status_code=409,
                detail="A session is already running.",
            )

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
            "preview_jpeg": None,
            "last_hit": None,
            "error": None,
            "skip_frames": 0,
            "skip_ignored_ids": set(),
        })

        sid = state["session_id"]

    return {
        "ok": True,
        "session_id": sid,
        "message": "Recording requested on Raspberry Pi.",
    }


@app.post("/api/stop")
def stop_recording():
    with state_lock:
        if state["phase"] not in {
            "recording_starting",
            "recording",
        }:
            raise HTTPException(
                status_code=409,
                detail="There is no active recording to stop.",
            )

        state["recording_requested"] = False
        state["phase"] = "waiting_upload"
        state["event"] = (
            "Stop requested. Waiting for Raspberry Pi "
            "to close and upload the video..."
        )

    return {
        "ok": True,
        "message": (
            "Stop requested. Raspberry Pi will upload "
            "the completed video."
        ),
    }


@app.post("/api/reset")
def reset_session():
    with selection_condition:
        state.update({
            "phase": "idle",
            "event": "Session reset. Ready for new recording or web upload.",
            "session_id": None,
            "recording_requested": False,
            "target_id": None,
            "selection_required": False,
            "selection_reason": None,
            "detections": [],
            "jpeg": None,
            "preview_jpeg": None,
            "error": None,
            "skip_frames": 0,
            "skip_ignored_ids": set(),
        })

        selection_condition.notify_all()

    return {"ok": True}


@app.post("/api/upload")
async def upload_video(
    session_id: str = Form(...),
    file: UploadFile = File(...),
):
    with state_lock:
        if session_id != state["session_id"]:
            raise HTTPException(
                status_code=409,
                detail="Upload session does not match current session.",
            )

        if state["recording_requested"]:
            raise HTTPException(
                status_code=409,
                detail="Stop recording before uploading.",
            )

        if state["phase"] not in {
            "waiting_upload",
            "uploading",
        }:
            raise HTTPException(
                status_code=409,
                detail=f"Cannot upload while phase={state['phase']}",
            )

        state["phase"] = "uploading"
        state["event"] = "Receiving video from Raspberry Pi..."

    safe_name = Path(
        file.filename or "recording.mp4"
    ).name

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
        state["video_name"] = destination.name
        state["video_path"] = str(destination)
        state["phase"] = "processing"
        state["skip_frames"] = 0
        state["skip_ignored_ids"] = set()
        state["event"] = (
            "Video uploaded. Preparing AI analysis..."
        )
        sid = state["session_id"]

    global processing_thread

    processing_thread = threading.Thread(
        target=processing_entry,
        args=(destination, sid),
        daemon=True,
    )

    processing_thread.start()

    return {
        "ok": True,
        "filename": destination.name,
        "message": "Video uploaded. AI processing started.",
    }


@app.post("/api/upload-video")
async def upload_web_video(
    file: UploadFile = File(...),
    title: str = Form(""),
):
    with state_lock:
        if state["phase"] in {
            "recording_starting",
            "recording",
            "uploading",
            "processing",
            "waiting_selection",
        }:
            raise HTTPException(
                status_code=409,
                detail=(
                    "A session is already running "
                    f"(phase={state['phase']})."
                ),
            )

        sid = uuid.uuid4().hex
        state["phase"] = "uploading"
        state["session_id"] = sid
        state["recording_requested"] = False
        state["skip_frames"] = 0
        state["skip_ignored_ids"] = set()
        state["event"] = (
            "Receiving uploaded video from web browser..."
        )

    safe_base = (
        re.sub(r"[^a-zA-Z0-9_-]+", "_", title.strip())[:40]
        or "web_upload"
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = (
        Path(file.filename or "video.mp4").suffix.lower()
        or ".mp4"
    )

    filename = f"{safe_base}_{stamp}{suffix}"
    save_path = UPLOAD_DIR / filename

    try:
        with save_path.open("wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                output.write(chunk)

    except Exception:
        save_path.unlink(missing_ok=True)

        with state_lock:
            state["phase"] = "idle"
            state["event"] = "Web upload failed."

        raise

    finally:
        await file.close()

    with state_lock:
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
            "skip_frames": 0,
            "skip_ignored_ids": set(),
        })

    global processing_thread

    processing_thread = threading.Thread(
        target=processing_entry,
        args=(save_path, sid),
        daemon=True,
    )

    processing_thread.start()

    return {
        "ok": True,
        "session_id": sid,
        "filename": filename,
        "url": f"/uploaded_videos/{filename}",
        "message": "Video uploaded. AI analysis started.",
    }


@app.post("/api/target/{track_id}")
def select_target(track_id: int):
    with selection_condition:
        if (
            state["phase"] != "waiting_selection"
            or not state["selection_required"]
        ):
            raise HTTPException(
                status_code=409,
                detail="The server is not waiting for target selection.",
            )

        visible_ids = {
            int(x["track_id"])
            for x in state["detections"]
        }

        if track_id not in visible_ids:
            raise HTTPException(
                status_code=404,
                detail="Selected player is not visible in the paused frame.",
            )

        state["target_id"] = track_id
        state["selection_required"] = False
        state["selection_reason"] = None
        state["skip_frames"] = 0
        state["skip_ignored_ids"] = set()
        state["phase"] = "processing"
        state["event"] = (
            f"Target ID {track_id} selected. "
            "Resuming video analysis..."
        )

        selection_condition.notify_all()

    return {
        "ok": True,
        "target_id": track_id,
    }


@app.post("/api/skip-frame")
def skip_paused_frame(
    count: int = 1,
    mode: str = "id_change",
):
    with selection_condition:
        if state["phase"] != "waiting_selection":
            raise HTTPException(
                status_code=409,
                detail="Server is not paused for selection.",
            )

        if mode == "id_change" and int(count) <= 1:
            visible_ids = {
                int(x["track_id"])
                for x in state["detections"]
            }

            state["skip_ignored_ids"] = (
                set(state.get("skip_ignored_ids", set()))
                | visible_ids
            )

            state["skip_frames"] = 0
            ignored_list = sorted(state["skip_ignored_ids"])

            state["event"] = (
                f"Skipping frames while only IDs {ignored_list} "
                "are visible (waiting for ID change)..."
            )

        else:
            skip_count = max(
                1,
                min(int(count), 300),
            )

            state["skip_ignored_ids"] = set()
            state["skip_frames"] = skip_count - 1
            state["event"] = (
                f"Skipping {skip_count} frame(s)..."
            )

        state["phase"] = "processing"
        state["selection_required"] = False
        state["target_id"] = None

        selection_condition.notify_all()

        ignored_list = sorted(state["skip_ignored_ids"])

    return {
        "ok": True,
        "ignored_ids": ignored_list,
    }


@app.get("/api/selection-frame.jpg")
def selection_frame():
    with state_lock:
        data = (
            state["jpeg"]
            if state["selection_required"]
            else None
        )

    if data is None:
        return Response(status_code=204)

    return Response(
        data,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/videos")
def list_uploaded_videos():
    items = []

    video_files = sorted(
        [
            p for p in UPLOAD_DIR.iterdir()
            if p.is_file()
            and p.suffix.lower() in {
                ".mp4",
                ".mov",
                ".avi",
                ".mkv",
            }
        ],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    for f in video_files:
        stat = f.stat()

        items.append({
            "filename": f.name,
            "size_mb": round(
                stat.st_size / (1024 * 1024),
                2,
            ),
            "modified": datetime.fromtimestamp(
                stat.st_mtime
            ).strftime("%d/%m/%Y %H:%M"),
            "url": f"/uploaded_videos/{f.name}",
        })

    return {"videos": items}


@app.get("/api/videos/{filename}/details")
def get_video_details(filename: str):
    return read_video_analysis_details(filename)


@app.delete("/api/videos/{filename}")
def delete_video_and_data(filename: str):
    safe_name = Path(filename).name

    with state_lock:
        active_phases = {
            "uploading",
            "processing",
            "waiting_selection",
        }

        if (
            state["video_name"] == safe_name
            and state["phase"] in active_phases
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Video này đang được AI phân tích. "
                    "Hãy chờ hoàn tất hoặc reset trước khi gỡ."
                ),
            )

    deleted_video = False
    video_path = UPLOAD_DIR / safe_name

    if video_path.exists() and video_path.is_file():
        video_path.unlink()
        deleted_video = True

    deleted_folders = []

    for folder in find_match_result_folders(safe_name):
        shutil.rmtree(folder, ignore_errors=True)
        deleted_folders.append(folder.name)

    return {
        "ok": True,
        "filename": safe_name,
        "deleted_video": deleted_video,
        "deleted_result_folders": deleted_folders,
    }


app.mount(
    "/uploaded_videos",
    StaticFiles(directory=UPLOAD_DIR),
    name="uploaded_videos",
)

app.mount(
    "/",
    StaticFiles(directory=WEB_DIR, html=True),
    name="web",
)


if __name__ == "__main__":
    if GEMINI_API_KEY:
        print(f"[GEMINI] API key loaded. Model: {GEMINI_MODEL}")
    else:
        print("[GEMINI WARNING] GEMINI_API_KEY is missing. Coach advice will use rule-based fallback. Add it to .env.")
    load_models()
    load_golden_reference(required_strict=False)

    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        log_level="info",
    )