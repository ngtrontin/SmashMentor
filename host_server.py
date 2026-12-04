import json
import shutil
import threading
import time
import uuid
from collections import deque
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
            history.append({
                "hit": pose_hit_features(kp, box),
                "global": pose_global_features(kp, width, height),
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
            ):
                candidate_state["streak"] += 1
            else:
                candidate_state["streak"] = 0

            if candidate_state["streak"] >= CONFIRM_FRAMES and len(history) >= POSE_FRAMES:
                recent_pose = list(history)[-POSE_FRAMES:]
                predictions = classify(np.asarray([x["global"] for x in recent_pose], dtype=np.float32))
                hit_event = {
                    "frame": frame_no,
                    "timestamp_seconds": round(frame_no / fps, 3) if fps > 0 else None,
                    "target_id": current_target_id,
                    "hit_probability": hit_probability,
                    "predictions": predictions,
                }
                with state_lock:
                    state["last_hit"] = hit_event
                    state["event"] = f"Hit detected: {predictions[0]['class']}"
                print("[HIT]", hit_event)
                last_hit_frame = frame_no
                candidate_state["streak"] = 0
                history.clear()

        # During normal inference, the web UI shows a processing screen, not live video.
        with state_lock:
            state["phase"] = "processing"
            state["selection_required"] = False
            state["selection_reason"] = None
            state["target_id"] = current_target_id
            state["detections"] = detections

    cap.release()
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

    # Gọi lại hàm khởi chạy phân tích video của host_server.py tại đây
    # (giống hệt dòng xử lý trong route upload video từ Raspberry Pi)
    return {
        "ok": True,
        "filename": filename,
        "url": f"/uploaded_videos/{filename}",
    }

app.mount("/uploaded_videos", StaticFiles(directory=UPLOAD_DIR), name="uploaded_videos")
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")

if __name__ == "__main__":
    load_models()
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
