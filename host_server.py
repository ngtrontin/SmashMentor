# fix preview
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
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
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from ultralytics import YOLO

import database as db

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

db.init_db()

SESSION_COOKIE_NAME = "smash_token"
GUEST_LEAVE_GRACE_SEC = 45.0
GUEST_IDLE_EXPIRE_SEC = 180.0
SELECTION_IDLE_TIMEOUT_SEC = 900.0
PI_ONLINE_TIMEOUT_SEC = 6.0
PI_START_ACK_TIMEOUT_SEC = 10.0
PI_RECORDING_DISCONNECT_SEC = 1800.0
PI_UPLOAD_WAIT_TIMEOUT_SEC = 60000
ACTIVE_SESSION_PHASES = {
    "recording_starting",
    "recording",
    "waiting_upload",
    "uploading",
    "processing",
    "waiting_selection",
}

sessions_registry_lock = threading.RLock()
owner_sessions: dict[str, dict] = {}
pi_lock = threading.RLock()
model_infer_lock = threading.Lock()
guest_lock = threading.Lock()
guest_registry: dict[str, dict[str, float | None]] = {}
_guest_cleanup_started = False

pi_state = {
    "pi_last_seen": 0.0,
    "preview_jpeg": None,
    "recording_requested": False,
    "session_id": None,
    "owner_id": None,
    "last_owner_id": None,
}


def _make_owner_session(owner_id: str) -> dict:
    lock = threading.RLock()
    return {
        "owner_id": owner_id,
        "lock": lock,
        "condition": threading.Condition(lock),
        "phase": "idle",
        "phase_started_at": 0.0,
        "event": "Server ready. Start the Raspberry Pi camera client, then press START.",
        "session_id": None,
        "video_db_id": None,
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
        "skip_frames": 0,
        "skip_ignored_ids": set(),
        "worker_thread": None,
    }


def _get_owner_session(owner_id: str) -> dict:
    with sessions_registry_lock:
        sess = owner_sessions.get(owner_id)
        if sess is None:
            sess = _make_owner_session(owner_id)
            owner_sessions[owner_id] = sess
        return sess


def _cancel_owner_session(sess: dict, *, reset_to_idle: bool = True, join_timeout: float = 1.5) -> None:
    worker = None
    old_video_name = None
    old_video_db_id = None
    with sess["condition"]:
        old_phase = sess["phase"]
        old_video_name = sess["video_name"]
        old_video_db_id = sess["video_db_id"]
        worker = sess.get("worker_thread")
        sess["phase"] = "stopping"
        sess["session_id"] = None
        sess["selection_required"] = False
        sess["selection_reason"] = None
        sess["target_id"] = None
        sess["condition"].notify_all()

    with pi_lock:
        if pi_state["owner_id"] == sess["owner_id"]:
            pi_state["recording_requested"] = False
            pi_state["session_id"] = None
            pi_state["owner_id"] = None

    if worker is not None and worker.is_alive() and worker is not threading.current_thread():
        worker.join(timeout=join_timeout)

    if old_video_db_id is not None and old_video_name and old_phase in {"uploading", "processing", "waiting_selection"}:
        try:
            db.update_video_analysis_status(
                old_video_name,
                status="completed",
                note="Phiên phân tích đã dừng sớm bởi người dùng.",
            )
        except Exception:
            pass

    if reset_to_idle:
        with sess["condition"]:
            sess.update({
                "phase": "idle",
                "phase_started_at": time.time(),
                "event": "Phiên làm việc đã được đặt lại. Sẵn sàng tải video mới hoặc ghi hình.",
                "session_id": None,
                "video_db_id": None,
                "target_id": None,
                "selection_required": False,
                "selection_reason": None,
                "detections": [],
                "jpeg": None,
                "error": None,
                "skip_frames": 0,
                "skip_ignored_ids": set(),
                "worker_thread": None,
            })
            sess["condition"].notify_all()


def _check_and_recover_pi_timeouts(sess: dict) -> None:
    """Tự động thoát khỏi trạng thái treo nếu Raspberry Pi mất kết nối hoặc không phản hồi."""
    now = time.time()
    with pi_lock:
        pi_last_seen = float(pi_state["pi_last_seen"] or 0.0)

    abort_msg = None
    with sess["lock"]:
        phase = sess["phase"]
        started_at = float(sess.get("phase_started_at") or now)

        if phase == "recording_starting":
            if (now - pi_last_seen) >= PI_ONLINE_TIMEOUT_SEC or (now - started_at) >= PI_START_ACK_TIMEOUT_SEC:
                abort_msg = (
                    "Không thể kết nối tới Raspberry Pi để bắt đầu ghi hình. "
                    "Phiên đã tự động hủy."
                )
        elif phase == "recording":
            if (now - pi_last_seen) >= PI_RECORDING_DISCONNECT_SEC:
                abort_msg = (
                    "Mất kết nối với Raspberry Pi trong lúc ghi hình. "
                    "Đã tự động dừng phiên để tránh treo."
                )
        elif phase == "waiting_upload":
            if pi_last_seen <= 0.0 or (now - started_at) >= PI_UPLOAD_WAIT_TIMEOUT_SEC:
                abort_msg = (
                    "Quá thời gian chờ Raspberry Pi tải video lên (mất kết nối hoặc lỗi trên Pi). "
                    "Đã tự động hủy chờ."
                )

        if abort_msg:
            sess.update({
                "phase": "error",
                "phase_started_at": now,
                "error": abort_msg,
                "event": abort_msg,
                "session_id": None,
                "selection_required": False,
            })

    if abort_msg:
        with pi_lock:
            if pi_state["owner_id"] == sess["owner_id"]:
                pi_state["recording_requested"] = False
                pi_state["session_id"] = None
                pi_state["owner_id"] = None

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
    hit_id: int | None = None
    frame: int | None = None
    timestamp_seconds: float | None = None


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str
    height: float = 172.0
    weight: float = 65.0
    hand: str = "Tay phải"
    level: str = "Trung bình - Khá"


class LoginRequest(BaseModel):
    email: str
    password: str


class ProfileUpdateRequest(BaseModel):
    name: str
    height: float
    weight: float
    hand: str
    level: str
    goal: str = ""


def _get_auth_token(request: Request) -> str | None:
    cookie_token = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_token:
        return cookie_token.strip()
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    query_token = request.query_params.get("token")
    if query_token:
        return query_token.strip()
    return None


def _sanitize_guest_id(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if cleaned.startswith("guest:"):
        cleaned = cleaned[6:]
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", cleaned)[:64]
    return cleaned or None


def _get_authenticated_user(request: Request) -> dict | None:
    token = _get_auth_token(request)
    if not token:
        return None
    return db.get_user_by_token(token)


def _resolve_owner_optional(
    request: Request,
    explicit_guest_id: str | None = None,
) -> tuple[str | None, dict | None]:
    user = _get_authenticated_user(request)
    if user is not None:
        return user["owner_id"], user

    raw_guest = (
        explicit_guest_id
        or request.headers.get("X-Guest-Id")
        or request.query_params.get("guest_id")
    )
    if not raw_guest:
        raw_owner = request.query_params.get("owner", "")
        if raw_owner.startswith("guest:"):
            raw_guest = raw_owner
    guest_id = _sanitize_guest_id(raw_guest)
    if guest_id:
        with guest_lock:
            entry = guest_registry.get(guest_id)
            if entry is None:
                guest_registry[guest_id] = {"last_seen": time.time(), "leaving_at": None}
            else:
                entry["last_seen"] = time.time()
        return f"guest:{guest_id}", None
    return None, None


def _resolve_owner_required(
    request: Request,
    explicit_guest_id: str | None = None,
) -> tuple[str, dict | None]:
    owner_id, user = _resolve_owner_optional(request, explicit_guest_id)
    if owner_id is None:
        raise HTTPException(
            status_code=401,
            detail="Vui lòng đăng nhập hoặc khởi tạo phiên làm việc trước.",
        )
    return owner_id, user


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        path="/",
        max_age=db.SESSION_TTL_DAYS * 86400,
    )


def _clear_session_cookie(response: Response) -> None:
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")


def _cleanup_guest_data(guest_id: str) -> int:
    clean_gid = _sanitize_guest_id(guest_id)
    if not clean_gid:
        return 0
    owner_id = f"guest:{clean_gid}"

    with sessions_registry_lock:
        sess = owner_sessions.get(owner_id)
    if sess is not None:
        with sess["lock"]:
            if sess["phase"] in {"recording_starting", "recording", "waiting_upload", "uploading", "processing"}:
                return 0
        _cancel_owner_session(sess, reset_to_idle=True, join_timeout=2.0)
        with sessions_registry_lock:
            owner_sessions.pop(owner_id, None)

    removed_videos = db.list_and_delete_owner_videos(owner_id)
    for item in removed_videos:
        safe_name = Path(item["filename"]).name
        video_path = UPLOAD_DIR / safe_name
        if video_path.exists() and video_path.is_file():
            video_path.unlink(missing_ok=True)
        for folder in find_match_result_folders(safe_name):
            shutil.rmtree(folder, ignore_errors=True)
    return len(removed_videos)


def _guest_cleanup_loop():
    while True:
        time.sleep(15)
        now = time.time()
        expired: list[str] = []
        with guest_lock:
            for gid, info in list(guest_registry.items()):
                leaving_at = info.get("leaving_at")
                last_seen = float(info.get("last_seen") or 0.0)
                if leaving_at is not None and (now - leaving_at) >= GUEST_LEAVE_GRACE_SEC:
                    expired.append(gid)
                elif (now - last_seen) >= GUEST_IDLE_EXPIRE_SEC:
                    expired.append(gid)
            for gid in expired:
                guest_registry.pop(gid, None)
        for gid in expired:
            try:
                _cleanup_guest_data(gid)
            except Exception as exc:
                print(f"[GUEST CLEANUP ERROR] {gid}: {exc}")


def _ensure_guest_cleanup_worker():
    global _guest_cleanup_started
    if not _guest_cleanup_started:
        _guest_cleanup_started = True
        threading.Thread(target=_guest_cleanup_loop, daemon=True).start()


def _video_stream_url(filename: str, owner_id: str | None) -> str:
    base = f"/api/videos/{urllib.parse.quote(filename)}/stream"
    if owner_id and owner_id.startswith("guest:"):
        gid = owner_id.split(":", 1)[1]
        return f"{base}?guest_id={urllib.parse.quote(gid)}"
    return base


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

    normalized_batch = normalize_classifier(sequence)[None, ...]
    with model_infer_lock:
        probabilities = classifier.predict(
            normalized_batch,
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
def generate_coach_advice(req: CoachAdviceRequest, request: Request):
    owner_id, _ = _resolve_owner_optional(request)
    stroke = (req.stroke or "smash").strip().lower()
    rows = _build_enriched_comparisons(req)
    gemini_text = _call_gemini_advice(req, rows)

    if gemini_text:
        if req.hit_id is not None and owner_id:
            db.update_hit_advice(req.hit_id, owner_id, gemini_text)
        return {"advice": gemini_text, "source": f"gemini:{GEMINI_MODEL}"}

    fallback = _rule_based_advice(stroke, req.overall_score, rows)
    if req.hit_id is not None and owner_id:
        db.update_hit_advice(req.hit_id, owner_id, fallback)
    return {
        "advice": fallback,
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


def publish_selection_frame(sess: dict, session_id: str, frame, detections, reason):
    with sess["lock"]:
        ignored_ids = set(sess.get("skip_ignored_ids", set()))

    jpeg = encode_annotated_frame(
        frame,
        detections,
        ignored_ids=ignored_ids,
    )

    deadline = time.monotonic() + SELECTION_IDLE_TIMEOUT_SEC
    with sess["condition"]:
        if sess["session_id"] != session_id or sess["phase"] == "stopping":
            return None

        sess["phase"] = "waiting_selection"
        sess["selection_required"] = True
        sess["selection_reason"] = reason
        sess["target_id"] = None
        sess["detections"] = detections
        sess["jpeg"] = jpeg
        sess["event"] = reason

        sess["condition"].notify_all()

        while (
            sess["session_id"] == session_id
            and sess["phase"] == "waiting_selection"
            and sess["target_id"] is None
        ):
            if time.monotonic() >= deadline:
                sess["phase"] = "stopping"
                sess["event"] = "Phiên chọn người chơi đã hết thời gian chờ."
                return None
            sess["condition"].wait(timeout=0.5)

        if sess["session_id"] != session_id or sess["phase"] == "stopping":
            return None

        if sess["target_id"] is None:
            return -1

        return sess["target_id"]


def process_video(
    sess: dict,
    video_path: Path,
    session_id: str,
    owner_id: str | None = None,
    video_db_id: int | None = None,
):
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
    cancelled = False

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open uploaded video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    with sess["lock"]:
        if sess["session_id"] != session_id or sess["phase"] == "stopping":
            cap.release()
            return
        sess["video_frames"] = total_frames
        sess["video_fps"] = fps
        sess["processed_frames"] = 0
        sess["progress"] = 0.0
        sess["phase"] = "processing"
        sess["skip_frames"] = 0
        sess["skip_ignored_ids"] = set()
        sess["event"] = (
            "Video uploaded. Starting frame-by-frame AI analysis..."
        )

    # Mỗi phiên phân tích dùng một instance YOLO riêng để ByteTrack ID không bị lẫn giữa các tài khoản.
    with model_infer_lock:
        local_pose_model = YOLO(str(POSE_MODEL_PATH))

    try:
        while True:
            with sess["lock"]:
                if (
                    sess["session_id"] != session_id
                    or sess["phase"] == "stopping"
                ):
                    cancelled = True
                    break

            ok, frame = cap.read()

            if not ok:
                break

            frame_no += 1

            with sess["lock"]:
                skip_now = sess["skip_frames"] > 0

                if skip_now:
                    sess["skip_frames"] -= 1
                    sess["processed_frames"] = frame_no
                    sess["progress"] = (
                        round((frame_no / total_frames) * 100, 2)
                        if total_frames
                        else 0.0
                    )
                    sess["event"] = (
                        f"Skipping frames... ({frame_no}/{total_frames})"
                    )

            if skip_now:
                continue

            height, width = frame.shape[:2]

            with model_infer_lock:
                result = local_pose_model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=YOLO_CONF,
                    imgsz=YOLO_IMGSZ,
                    verbose=False,
                    device=DEVICE,
                )[0]

            detections, tracked = make_detections(result)

            with sess["lock"]:
                sess["processed_frames"] = frame_no
                sess["progress"] = (
                    round((frame_no / total_frames) * 100, 2)
                    if total_frames
                    else 0.0
                )
                sess["detections"] = detections
                ignored_ids = set(sess["skip_ignored_ids"])

            if current_target_id is None:
                if not detections:
                    with sess["lock"]:
                        if sess["session_id"] == session_id and sess["phase"] != "stopping":
                            sess["phase"] = "processing"
                            sess["selection_required"] = False
                            sess["target_id"] = None
                            sess["event"] = (
                                f"Frame {frame_no}: No player detected, auto-skipping..."
                            )
                    continue

                if should_skip_until_id_change(tracked, ignored_ids):
                    with sess["lock"]:
                        if sess["session_id"] == session_id and sess["phase"] != "stopping":
                            sess["phase"] = "processing"
                            sess["selection_required"] = False
                            sess["target_id"] = None
                            sess["event"] = (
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
                    sess,
                    session_id,
                    frame,
                    detections,
                    reason,
                )

                if selected is None:
                    cancelled = True
                    break

                if selected == -1:
                    continue

                current_target_id = selected
                has_selected_once = True

                with sess["lock"]:
                    sess["skip_ignored_ids"] = set()

                clear_temporal_state(history, candidate_state)
                last_hit_frame = -10**9

            target_item = tracked.get(current_target_id)

            if target_item is None:
                clear_temporal_state(history, candidate_state)
                pending_hit = None
                current_target_id = None

                if not detections:
                    with sess["lock"]:
                        if sess["session_id"] == session_id and sess["phase"] != "stopping":
                            sess["phase"] = "processing"
                            sess["selection_required"] = False
                            sess["target_id"] = None
                            sess["event"] = (
                                f"Frame {frame_no}: No player detected, auto-skipping..."
                            )
                    continue

                selected = publish_selection_frame(
                    sess,
                    session_id,
                    frame,
                    detections,
                    "TARGET LOST - SELECT A PLAYER OR SKIP",
                )

                if selected is None:
                    cancelled = True
                    break

                if selected == -1:
                    continue

                current_target_id = selected
                has_selected_once = True

                with sess["lock"]:
                    sess["skip_ignored_ids"] = set()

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
                        with model_infer_lock, torch.no_grad():
                            model_input = torch.from_numpy(
                                np.asarray(
                                    [x["hit"] for x in recent_hit],
                                    dtype=np.float32,
                                )
                            )[None].to(DEVICE)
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

                    if video_db_id is not None and owner_id:
                        try:
                            hit_db_id = db.insert_hit(
                                video_id=video_db_id,
                                owner_id=owner_id,
                                hit_number=hit_counter,
                                frame=pending_hit["frame"],
                                timestamp_seconds=hit_event["timestamp_seconds"],
                                stroke=predicted_class,
                                confidence=predicted_conf,
                                overall_score=score_result.get("overall_score"),
                                phase_scores=score_result.get("phase_scores"),
                                angles_by_phase=score_result.get("angles_by_phase"),
                                joint_details=score_result.get("joint_details"),
                                advice="",
                            )
                            hit_event["hit_id"] = hit_db_id
                        except Exception as db_exc:
                            print(f"[DB HIT SAVE ERROR] {db_exc}")

                    with sess["lock"]:
                        if sess["session_id"] == session_id:
                            sess["last_hit"] = hit_event
                            sess["event"] = (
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

                    with sess["lock"]:
                        if sess["session_id"] == session_id:
                            sess["event"] = (
                                f"Hit at frame {pending_hit['frame']} detected, "
                                "but pose window was incomplete; score not generated."
                            )

                pending_hit = None

            with sess["lock"]:
                if sess["session_id"] == session_id and sess["phase"] != "stopping":
                    sess["phase"] = "processing"
                    sess["selection_required"] = False
                    sess["selection_reason"] = None
                    sess["target_id"] = current_target_id
                    sess["detections"] = detections
    finally:
        cap.release()

    match_summary = {
        "session_id": session_id,
        "video_name": Path(video_path).name,
        "total_detected_hits": hit_counter,
        "result_folder": str(match_folder),
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "cancelled": cancelled,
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

    if video_db_id is not None:
        if cancelled:
            summary_note = (
                f"Đã dừng sớm ở khung hình {frame_no}/{total_frames} "
                f"(ghi nhận {hit_counter} cú đánh)."
            )
        else:
            summary_note = (
                f"AI nhận diện {hit_counter} cú đánh qua {frame_no} khung hình."
                if hit_counter > 0
                else f"Đã xử lý xong {frame_no} khung hình, chưa ghi nhận cú đánh rõ ràng."
            )
        try:
            db.update_video_analysis_status(
                Path(video_path).name,
                status="completed",
                result_folder=match_folder.name,
                processed_frames=frame_no,
                total_frames=total_frames,
                note=summary_note,
            )
        except Exception as db_exc:
            print(f"[DB VIDEO UPDATE ERROR] {db_exc}")

    with sess["lock"]:
        if (
            sess["session_id"] == session_id
            and sess["phase"] != "stopping"
            and not cancelled
        ):
            sess["phase"] = "completed"
            sess["selection_required"] = False
            sess["skip_frames"] = 0
            sess["skip_ignored_ids"] = set()
            sess["event"] = "Video analysis completed."
            sess["progress"] = 100.0
            sess["target_id"] = current_target_id


def processing_entry(
    sess: dict,
    video_path: Path,
    session_id: str,
    owner_id: str | None = None,
    video_db_id: int | None = None,
):
    try:
        process_video(
            sess,
            video_path,
            session_id,
            owner_id=owner_id,
            video_db_id=video_db_id,
        )

    except Exception as exc:
        print("PROCESSING ERROR:", repr(exc))

        if video_db_id is not None:
            try:
                db.update_video_analysis_status(
                    Path(video_path).name,
                    status="error",
                    note=f"Lỗi phân tích AI: {exc}",
                )
            except Exception:
                pass

        with sess["lock"]:
            if sess["session_id"] == session_id:
                sess["phase"] = "error"
                sess["error"] = str(exc)
                sess["event"] = f"Processing error: {exc}"
                sess["selection_required"] = False
                sess["skip_frames"] = 0
                sess["skip_ignored_ids"] = set()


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


# ============================================================
# Auth, Profile & Guest Lifecycle Endpoints (SQLite)
# ============================================================

@app.post("/api/auth/register")
def auth_register(req: RegisterRequest):
    email = req.email.strip().lower()
    name = req.name.strip()
    if not email or "@" not in email:
        raise HTTPException(status_code=400, detail="Email không hợp lệ.")
    if not name:
        raise HTTPException(status_code=400, detail="Vui lòng nhập họ và tên.")
    if len(req.password) < 6:
        raise HTTPException(status_code=400, detail="Mật khẩu phải có ít nhất 6 ký tự.")

    try:
        user = db.create_user(
            email=email,
            password=req.password,
            name=name,
            height=float(req.height),
            weight=float(req.weight),
            hand=req.hand,
            level=req.level,
        )
    except sqlite3.IntegrityError:
        raise HTTPException(
            status_code=409,
            detail="Email này đã được đăng ký. Vui lòng đăng nhập.",
        )

    token = db.create_session(user["id"])
    resp = JSONResponse({"ok": True, "token": token, "user": user})
    _set_session_cookie(resp, token)
    return resp


@app.post("/api/auth/login")
def auth_login(req: LoginRequest):
    user = db.authenticate_user(req.email, req.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Sai email hoặc mật khẩu.")
    token = db.create_session(user["id"])
    resp = JSONResponse({"ok": True, "token": token, "user": user})
    _set_session_cookie(resp, token)
    return resp


@app.post("/api/auth/demo")
def auth_demo():
    user = db.ensure_demo_user()
    token = db.create_session(user["id"])
    resp = JSONResponse({"ok": True, "token": token, "user": user})
    _set_session_cookie(resp, token)
    return resp


@app.post("/api/auth/logout")
def auth_logout(request: Request):
    user = _get_authenticated_user(request)
    if user is not None:
        with sessions_registry_lock:
            sess = owner_sessions.get(user["owner_id"])
        if sess is not None:
            _cancel_owner_session(sess, reset_to_idle=True, join_timeout=1.5)
    token = _get_auth_token(request)
    if token:
        db.delete_session(token)
    resp = JSONResponse({"ok": True})
    _clear_session_cookie(resp)
    return resp


@app.get("/api/auth/me")
def auth_me(request: Request):
    user = _get_authenticated_user(request)
    return {"authenticated": user is not None, "user": user}


@app.put("/api/profile")
def update_profile(req: ProfileUpdateRequest, request: Request):
    user = _get_authenticated_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Bạn cần đăng nhập để lưu hồ sơ.")
    updated = db.update_user_profile(
        user["id"],
        name=req.name,
        height=float(req.height),
        weight=float(req.weight),
        hand=req.hand,
        level=req.level,
        goal=req.goal,
    )
    return {"ok": True, "user": updated}


@app.post("/api/guest/ping")
def guest_ping(guest_id: str = ""):
    _ensure_guest_cleanup_worker()
    gid = _sanitize_guest_id(guest_id)
    if not gid:
        return {"ok": False}
    with guest_lock:
        guest_registry[gid] = {"last_seen": time.time(), "leaving_at": None}
    return {"ok": True}


@app.post("/api/guest/leaving")
def guest_leaving(guest_id: str = ""):
    _ensure_guest_cleanup_worker()
    gid = _sanitize_guest_id(guest_id)
    if not gid:
        return {"ok": False}
    now = time.time()
    with guest_lock:
        entry = guest_registry.get(gid) or {"last_seen": now, "leaving_at": now}
        entry["leaving_at"] = now
        guest_registry[gid] = entry
    return {"ok": True}


@app.post("/api/guest/cleanup")
def guest_cleanup(guest_id: str = ""):
    gid = _sanitize_guest_id(guest_id)
    if not gid:
        return {"ok": True, "deleted": 0}
    with guest_lock:
        guest_registry.pop(gid, None)
    deleted = _cleanup_guest_data(gid)
    return {"ok": True, "deleted": deleted}


@app.get("/api/status")
def get_status(request: Request):
    owner_id, _ = _resolve_owner_optional(request)
    with pi_lock:
        pi_online = (time.time() - pi_state["pi_last_seen"]) < PI_ONLINE_TIMEOUT_SEC
        preview_available = pi_state["preview_jpeg"] is not None

    if not owner_id:
        return {
            "phase": "idle",
            "event": "Sẵn sàng ghi hình hoặc tải video mới.",
            "session_id": None,
            "pi_connected": pi_online,
            "preview_available": preview_available,
            "video_name": None,
            "video_fps": 0.0,
            "video_frames": 0,
            "processed_frames": 0,
            "progress": 0.0,
            "target_id": None,
            "selection_required": False,
            "selection_reason": None,
            "detections": [],
            "last_hit": None,
            "error": None,
            "golden_reference_loaded": GOLDEN_REFERENCE_LOADED,
            "skip_ignored_ids": [],
        }

    sess = _get_owner_session(owner_id)
    _check_and_recover_pi_timeouts(sess)
    with sess["lock"]:
        return {
            "phase": sess["phase"],
            "event": sess["event"],
            "session_id": sess["session_id"],
            "pi_connected": pi_online,
            "preview_available": preview_available,
            "video_name": sess["video_name"],
            "video_fps": sess["video_fps"],
            "video_frames": sess["video_frames"],
            "processed_frames": sess["processed_frames"],
            "progress": sess["progress"],
            "target_id": sess["target_id"],
            "selection_required": sess["selection_required"],
            "selection_reason": sess["selection_reason"],
            "detections": sess["detections"],
            "last_hit": sess["last_hit"],
            "error": sess["error"],
            "golden_reference_loaded": GOLDEN_REFERENCE_LOADED,
            "skip_ignored_ids": sorted(sess["skip_ignored_ids"]),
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

        with pi_lock:
            pi_state["preview_jpeg"] = image_data
            pi_state["pi_last_seen"] = time.time()

        return {
            "ok": True,
            "message": "Preview received.",
        }

    finally:
        await file.close()


@app.get("/api/pi/preview.jpg")
def get_pi_preview():
    with pi_lock:
        image_data = pi_state.get("preview_jpeg")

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
    rec_owner = None
    rec_sid = None
    rec_req = False
    with pi_lock:
        pi_state["pi_last_seen"] = time.time()
        rec_req = bool(pi_state["recording_requested"])
        rec_sid = pi_state["session_id"]
        rec_owner = pi_state["owner_id"]

    if rec_req and rec_owner:
        sess = _get_owner_session(rec_owner)
        with sess["lock"]:
            if sess["session_id"] == rec_sid and sess["phase"] == "recording_starting":
                sess["phase"] = "recording"
                sess["phase_started_at"] = time.time()
                sess["event"] = "Raspberry Pi is recording the complete video locally."

    return {
        "record": rec_req,
        "session_id": rec_sid,
    }


@app.post("/api/start")
def start_recording(request: Request):
    owner_id, _ = _resolve_owner_required(request)
    sess = _get_owner_session(owner_id)

    now = time.time()
    with pi_lock:
        pi_online = (now - float(pi_state["pi_last_seen"] or 0.0)) < PI_ONLINE_TIMEOUT_SEC
        if not pi_online:
            # Giải phóng trạng thái Pi cũ nếu Pi đã mất kết nối.
            pi_state["recording_requested"] = False
            pi_state["session_id"] = None
            pi_state["owner_id"] = None
            raise HTTPException(
                status_code=503,
                detail=(
                    "Không thể kết nối với Raspberry Pi (đang OFFLINE). "
                    "Hãy chạy pi_camera.py trên Raspberry Pi trước, hoặc vào trang Hồ sơ để tải video từ máy tính."
                ),
            )
        if pi_state["recording_requested"] and pi_state["owner_id"] not in (None, owner_id):
            raise HTTPException(
                status_code=409,
                detail="Camera Raspberry Pi đang được sử dụng bởi một tài khoản khác.",
            )

    _cancel_owner_session(sess, reset_to_idle=False)
    sid = uuid.uuid4().hex

    with pi_lock:
        pi_state["recording_requested"] = True
        pi_state["session_id"] = sid
        pi_state["owner_id"] = owner_id
        pi_state["last_owner_id"] = owner_id
        pi_state["preview_jpeg"] = None

    with sess["lock"]:
        sess.update({
            "phase": "recording_starting",
            "phase_started_at": time.time(),
            "event": "Waiting for Raspberry Pi to start recording...",
            "session_id": sid,
            "video_db_id": None,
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
            "skip_frames": 0,
            "skip_ignored_ids": set(),
            "worker_thread": None,
        })

    return {
        "ok": True,
        "session_id": sid,
        "message": "Recording requested on Raspberry Pi.",
    }


@app.post("/api/stop")
def stop_recording(request: Request):
    owner_id, _ = _resolve_owner_required(request)
    sess = _get_owner_session(owner_id)

    now = time.time()
    with pi_lock:
        if pi_state["owner_id"] and pi_state["owner_id"] != owner_id:
            raise HTTPException(
                status_code=403,
                detail="Bạn không có quyền dừng phiên ghi hình của người dùng khác.",
            )
        pi_online_recently = (now - float(pi_state["pi_last_seen"] or 0.0)) < PI_RECORDING_DISCONNECT_SEC
        if not pi_online_recently:
            pi_state["recording_requested"] = False
            pi_state["session_id"] = None
            pi_state["owner_id"] = None
            msg = "Raspberry Pi đã mất kết nối nên không có video để tải lên. Đã tự động hủy phiên."
            with sess["lock"]:
                sess.update({
                    "phase": "error",
                    "phase_started_at": now,
                    "error": msg,
                    "event": msg,
                    "session_id": None,
                })
            return {"ok": False, "message": msg}

        if not pi_state["recording_requested"]:
            raise HTTPException(
                status_code=409,
                detail="There is no active recording to stop.",
            )
        pi_state["recording_requested"] = False

    with sess["lock"]:
        sess["phase"] = "waiting_upload"
        sess["phase_started_at"] = now
        sess["event"] = (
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
def reset_session(request: Request):
    owner_id, _ = _resolve_owner_required(request)
    sess = _get_owner_session(owner_id)
    _cancel_owner_session(sess, reset_to_idle=True, join_timeout=2.0)
    return {"ok": True}


def _prepare_pi_upload_session(session_id: str) -> tuple[str, dict]:
    now = time.time()
    with pi_lock:
        pi_state["pi_last_seen"] = now
        if pi_state["session_id"] == session_id:
            pi_state["recording_requested"] = False
        owner_id = pi_state.get("owner_id") or pi_state.get("last_owner_id")

    if not owner_id:
        demo_user = db.ensure_demo_user()
        owner_id = f"user:{demo_user['id']}"

    sess = _get_owner_session(owner_id)
    need_cancel = False
    with sess["lock"]:
        if sess["phase"] in {"processing", "waiting_selection"} and sess["session_id"] != session_id:
            need_cancel = True
    if need_cancel:
        _cancel_owner_session(sess, reset_to_idle=False, join_timeout=2.0)

    with sess["lock"]:
        sess["session_id"] = session_id
        sess["phase"] = "uploading"
        sess["phase_started_at"] = now
        sess["error"] = None
        sess["event"] = "Receiving video from Raspberry Pi..."

    return owner_id, sess


def _finalize_pi_uploaded_video(
    destination: Path,
    safe_name: str,
    session_id: str,
    owner_id: str,
    sess: dict,
) -> dict:
    with pi_lock:
        pi_state["pi_last_seen"] = time.time()
        if pi_state["session_id"] == session_id:
            pi_state["recording_requested"] = False
            pi_state["session_id"] = None
            pi_state["owner_id"] = None

    size_mb = round(destination.stat().st_size / (1024 * 1024), 2)
    video_db_id = db.upsert_video(
        owner_id=owner_id,
        filename=destination.name,
        title=Path(safe_name).stem,
        source="pi",
        status="processing",
        size_mb=size_mb,
        note="Đang chờ AI phân tích đường cầu và dáng đánh...",
    )

    worker = threading.Thread(
        target=processing_entry,
        args=(sess, destination, session_id, owner_id, video_db_id),
        daemon=True,
    )

    with sess["lock"]:
        sess["session_id"] = session_id
        sess["video_name"] = destination.name
        sess["video_path"] = str(destination)
        sess["video_db_id"] = video_db_id
        sess["phase"] = "processing"
        sess["phase_started_at"] = time.time()
        sess["skip_frames"] = 0
        sess["skip_ignored_ids"] = set()
        sess["event"] = "Video uploaded. Preparing AI analysis..."
        sess["worker_thread"] = worker

    worker.start()

    return {
        "ok": True,
        "filename": destination.name,
        "size_mb": size_mb,
        "message": "Video uploaded. AI processing started.",
    }


def _unique_upload_destination(prefix_sid: str, safe_name: str) -> tuple[str, Path]:
    candidate = UPLOAD_DIR / f"{prefix_sid}_{safe_name}"
    if not candidate.exists() and db.get_video_by_filename(candidate.name) is None:
        return prefix_sid, candidate
    extra = uuid.uuid4().hex[:8]
    new_sid = f"{prefix_sid[:24]}_{extra}"
    return new_sid, UPLOAD_DIR / f"{new_sid}_{safe_name}"


@app.post("/api/upload-stream")
async def upload_video_stream(
    request: Request,
    session_id: str,
    filename: str = "recording.mp4",
):
    raw_sid = re.sub(r"[^a-zA-Z0-9_-]+", "", session_id)[:64] or uuid.uuid4().hex
    safe_name = Path(filename or "recording.mp4").name
    safe_sid, destination = _unique_upload_destination(raw_sid, safe_name)
    owner_id, sess = _prepare_pi_upload_session(safe_sid)

    received_bytes = 0
    try:
        with destination.open("wb") as output:
            async for chunk in request.stream():
                if not chunk:
                    continue
                output.write(chunk)
                received_bytes += len(chunk)
                with pi_lock:
                    pi_state["pi_last_seen"] = time.time()
        if received_bytes < 1024:
            raise HTTPException(status_code=400, detail="Uploaded video stream is empty or truncated.")
    except Exception:
        destination.unlink(missing_ok=True)
        with sess["lock"]:
            if sess["session_id"] == safe_sid and sess["phase"] == "uploading":
                sess["phase"] = "waiting_upload"
                sess["event"] = "Upload interrupted. Waiting for Raspberry Pi retry..."
        raise

    return _finalize_pi_uploaded_video(destination, safe_name, safe_sid, owner_id, sess)


@app.post("/api/upload")
async def upload_video(
    request: Request,
    session_id: str = Form(""),
    file: UploadFile = File(...),
    title: str = Form(""),
    guest_id: str = Form(""),
    owner: str = Form(""),
):
    if not session_id.strip():
        return await upload_web_video(
            request=request,
            file=file,
            title=title,
            guest_id=guest_id,
            owner=owner,
        )

    raw_sid = re.sub(r"[^a-zA-Z0-9_-]+", "", session_id)[:64] or uuid.uuid4().hex
    safe_name = Path(file.filename or "recording.mp4").name
    safe_sid, destination = _unique_upload_destination(raw_sid, safe_name)
    owner_id, sess = _prepare_pi_upload_session(safe_sid)

    try:
        with destination.open("wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                with pi_lock:
                    pi_state["pi_last_seen"] = time.time()
    except Exception:
        destination.unlink(missing_ok=True)
        with sess["lock"]:
            if sess["session_id"] == safe_sid and sess["phase"] == "uploading":
                sess["phase"] = "waiting_upload"
                sess["event"] = "Upload interrupted. Waiting for Raspberry Pi retry..."
        raise
    finally:
        await file.close()

    return _finalize_pi_uploaded_video(destination, safe_name, safe_sid, owner_id, sess)


@app.post("/api/upload-video")
async def upload_web_video(
    request: Request,
    file: UploadFile = File(...),
    title: str = Form(""),
    guest_id: str = Form(""),
    owner: str = Form(""),
):
    fallback_guest = guest_id or (owner if owner.startswith("guest:") else "")
    owner_id, _ = _resolve_owner_required(request, explicit_guest_id=fallback_guest)
    sess = _get_owner_session(owner_id)
    _check_and_recover_pi_timeouts(sess)

    with pi_lock:
        pi_actively_recording_for_owner = (
            bool(pi_state["recording_requested"])
            and pi_state.get("owner_id") == owner_id
            and (time.time() - float(pi_state["pi_last_seen"] or 0.0)) < PI_ONLINE_TIMEOUT_SEC
        )

    with sess["lock"]:
        if pi_actively_recording_for_owner and sess["phase"] in {"recording_starting", "recording"}:
            raise HTTPException(
                status_code=409,
                detail="Tài khoản của bạn đang ghi hình trực tiếp trên Raspberry Pi. Hãy nhấn STOP hoặc HỦY PHIÊN trước.",
            )

    # Nếu cùng tài khoản này đang có phiên phân tích/chọn người chơi cũ chưa xong, tự động dừng sạch phiên cũ.
    _cancel_owner_session(sess, reset_to_idle=False, join_timeout=6.0)

    sid = uuid.uuid4().hex
    with sess["lock"]:
        sess["phase"] = "uploading"
        sess["phase_started_at"] = time.time()
        sess["session_id"] = sid
        sess["video_db_id"] = None
        sess["error"] = None
        sess["skip_frames"] = 0
        sess["skip_ignored_ids"] = set()
        sess["event"] = "Receiving uploaded video from web browser..."

    raw_label = title.strip() or Path(file.filename or "web_upload").stem
    safe_base = (
        re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_label)[:40].strip("_")
        or "web_upload"
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = (
        Path(file.filename or "video.mp4").suffix.lower()
        or ".mp4"
    )

    filename = f"{safe_base}_{stamp}_{sid[:8]}{suffix}"
    save_path = UPLOAD_DIR / filename
    while save_path.exists() or db.get_video_by_filename(filename) is not None:
        sid = uuid.uuid4().hex
        with sess["lock"]:
            sess["session_id"] = sid
        filename = f"{safe_base}_{stamp}_{sid[:8]}{suffix}"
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

        with sess["lock"]:
            sess["phase"] = "idle"
            sess["session_id"] = None
            sess["event"] = "Web upload failed."

        raise

    finally:
        await file.close()

    size_mb = round(save_path.stat().st_size / (1024 * 1024), 2)
    display_title = title.strip() or Path(file.filename or filename).stem
    video_db_id = db.upsert_video(
        owner_id=owner_id,
        filename=filename,
        title=display_title,
        source="web",
        status="processing",
        size_mb=size_mb,
        note="Đang chờ AI phân tích đường cầu và dáng đánh...",
    )

    worker = threading.Thread(
        target=processing_entry,
        args=(sess, save_path, sid, owner_id, video_db_id),
        daemon=True,
    )

    with sess["lock"]:
        sess.update({
            "phase": "processing",
            "event": "Video uploaded from web. Starting AI analysis...",
            "session_id": sid,
            "video_db_id": video_db_id,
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
            "worker_thread": worker,
        })

    worker.start()

    return {
        "ok": True,
        "session_id": sid,
        "video_id": video_db_id,
        "filename": filename,
        "url": _video_stream_url(filename, owner_id),
        "message": "Video uploaded. AI analysis started.",
    }


@app.post("/api/target/{track_id}")
def select_target(track_id: int, request: Request):
    owner_id, _ = _resolve_owner_required(request)
    sess = _get_owner_session(owner_id)

    with sess["condition"]:
        if (
            sess["phase"] != "waiting_selection"
            or not sess["selection_required"]
        ):
            raise HTTPException(
                status_code=409,
                detail="The server is not waiting for target selection.",
            )

        visible_ids = {
            int(x["track_id"])
            for x in sess["detections"]
        }

        if track_id not in visible_ids:
            raise HTTPException(
                status_code=404,
                detail="Selected player is not visible in the paused frame.",
            )

        sess["target_id"] = track_id
        sess["selection_required"] = False
        sess["selection_reason"] = None
        sess["skip_frames"] = 0
        sess["skip_ignored_ids"] = set()
        sess["phase"] = "processing"
        sess["event"] = (
            f"Target ID {track_id} selected. "
            "Resuming video analysis..."
        )

        sess["condition"].notify_all()

    return {
        "ok": True,
        "target_id": track_id,
    }


@app.post("/api/skip-frame")
def skip_paused_frame(
    request: Request,
    count: int = 1,
    mode: str = "id_change",
):
    owner_id, _ = _resolve_owner_required(request)
    sess = _get_owner_session(owner_id)

    with sess["condition"]:
        if sess["phase"] != "waiting_selection":
            raise HTTPException(
                status_code=409,
                detail="Server is not paused for selection.",
            )

        if mode == "id_change" and int(count) <= 1:
            visible_ids = {
                int(x["track_id"])
                for x in sess["detections"]
            }

            sess["skip_ignored_ids"] = (
                set(sess.get("skip_ignored_ids", set()))
                | visible_ids
            )

            sess["skip_frames"] = 0
            ignored_list = sorted(sess["skip_ignored_ids"])

            sess["event"] = (
                f"Skipping frames while only IDs {ignored_list} "
                "are visible (waiting for ID change)..."
            )

        else:
            skip_count = max(
                1,
                min(int(count), 300),
            )

            sess["skip_ignored_ids"] = set()
            sess["skip_frames"] = skip_count - 1
            sess["event"] = (
                f"Skipping {skip_count} frame(s)..."
            )

        sess["phase"] = "processing"
        sess["selection_required"] = False
        sess["target_id"] = None

        sess["condition"].notify_all()

        ignored_list = sorted(sess["skip_ignored_ids"])

    return {
        "ok": True,
        "ignored_ids": ignored_list,
    }


@app.get("/api/selection-frame.jpg")
def selection_frame(request: Request):
    owner_id, _ = _resolve_owner_optional(request)
    if not owner_id:
        return Response(status_code=204)
    sess = _get_owner_session(owner_id)
    with sess["lock"]:
        data = (
            sess["jpeg"]
            if sess["selection_required"]
            else None
        )

    if data is None:
        return Response(status_code=204)

    return Response(
        data,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/hits")
def list_user_hits(request: Request):
    owner_id, _ = _resolve_owner_optional(request)
    if not owner_id:
        return {"hits": []}
    return {"hits": db.list_hits_for_owner(owner_id)}


@app.get("/api/videos")
def list_uploaded_videos(request: Request):
    owner_id, _ = _resolve_owner_optional(request)
    if not owner_id:
        return {"videos": []}

    rows = db.list_videos_for_owner(owner_id)
    items = []
    for row in rows:
        fname = row["filename"]
        items.append({
            "id": row["id"],
            "title": row["title"],
            "filename": fname,
            "source": row["source"],
            "status": row["status"],
            "size_mb": row["size_mb"],
            "modified": row["modified"],
            "hit_count": row["hit_count"],
            "main_stroke": row["main_stroke"],
            "avg_overall_score": row["avg_overall_score"],
            "note": row["note"],
            "url": _video_stream_url(fname, owner_id),
        })

    return {"videos": items}


@app.get("/api/videos/{filename}/stream")
def stream_video(filename: str, request: Request):
    owner_id, _ = _resolve_owner_required(request)
    safe_name = Path(filename).name
    video_record = db.get_video_by_filename(safe_name)
    if video_record is None or video_record["owner_id"] != owner_id:
        raise HTTPException(
            status_code=404,
            detail="Không tìm thấy video hoặc bạn không có quyền truy cập.",
        )

    video_path = UPLOAD_DIR / safe_name
    if not video_path.exists() or not video_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Tệp video không còn tồn tại trên máy chủ.",
        )

    return FileResponse(path=str(video_path), media_type="video/mp4")


@app.get("/api/videos/{filename}/details")
def get_video_details(filename: str, request: Request):
    owner_id, _ = _resolve_owner_required(request)
    safe_name = Path(filename).name
    details = db.get_video_details_from_db(safe_name, owner_id)
    if details is None:
        raise HTTPException(
            status_code=404,
            detail="Không tìm thấy dữ liệu phân tích cho video thuộc tài khoản này.",
        )
    return details


@app.delete("/api/videos/{filename}")
def delete_video_and_data(filename: str, request: Request):
    owner_id, _ = _resolve_owner_required(request)
    safe_name = Path(filename).name

    video_record = db.get_video_by_filename(safe_name)
    if video_record is None or video_record["owner_id"] != owner_id:
        raise HTTPException(
            status_code=404,
            detail="Không tìm thấy video thuộc tài khoản của bạn.",
        )

    sess = _get_owner_session(owner_id)
    with sess["lock"]:
        is_current_active = (
            sess["video_name"] == safe_name
            and sess["phase"] in {"uploading", "processing", "waiting_selection"}
        )
    if is_current_active:
        _cancel_owner_session(sess, reset_to_idle=True, join_timeout=3.0)

    db.delete_video_record(safe_name, owner_id)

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
    "/",
    StaticFiles(directory=WEB_DIR, html=True),
    name="web",
)


if __name__ == "__main__":
    if GEMINI_API_KEY:
        print(f"[GEMINI] API key loaded. Model: {GEMINI_MODEL}")
    else:
        print("[GEMINI WARNING] GEMINI_API_KEY is missing. Coach advice will use rule-based fallback. Add it to .env.")
    db.init_db()
    _ensure_guest_cleanup_worker()
    load_models()
    load_golden_reference(required_strict=False)

    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        log_level="info",
        timeout_keep_alive=120,
    )