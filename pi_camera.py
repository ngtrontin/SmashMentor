"""Raspberry Pi camera client: record locally, then upload the complete MP4 on STOP."""
import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import requests


def main():
    parser = argparse.ArgumentParser(description="SmashVision Raspberry Pi recorder")
    parser.add_argument("--server", required=True, help="Windows server LAN IP, e.g. 192.168.1.20")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--record-fps", type=float, default=30.0)
    parser.add_argument("--save-dir", default="recordings")
    parser.add_argument("--poll-interval", type=float, default=0.4)
    args = parser.parse_args()

    base_url = f"http://{args.server}:8000"
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.record_fps)
    if not cap.isOpened():
        raise RuntimeError("Cannot open USB camera. Check --camera index and USB connection.")

    writer = None
    recording = False
    current_session = None
    video_path = None
    actual_size = None
    last_poll = 0.0
    should_exit = False

    print("Camera ready. Waiting for START from the web dashboard...")
    try:
        while not should_exit:
            now = time.monotonic()
            if now - last_poll >= args.poll_interval:
                last_poll = now
                try:
                    command = requests.get(base_url + "/api/pi/command", timeout=3).json()
                except requests.RequestException as exc:
                    print("Server connection error:", exc)
                    time.sleep(0.5)
                    continue

                requested = bool(command.get("record"))
                requested_session = command.get("session_id")

                if requested and not recording:
                    current_session = requested_session
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    video_path = save_dir / f"smashvision_{stamp}_{current_session[:8]}.mp4"
                    actual_size = None
                    recording = True
                    print("START recording:", video_path)

                elif not requested and recording:
                    if writer is not None:
                        writer.release()
                        writer = None
                    recording = False
                    if video_path is None or not video_path.exists() or video_path.stat().st_size == 0:
                        print("Recording file is empty; nothing to upload.")
                    else:
                        print("Recording stopped. Uploading complete video:", video_path)
                        try:
                            with video_path.open("rb") as video_file:
                                response = requests.post(
                                    base_url + "/api/upload",
                                    data={"session_id": current_session},
                                    files={"file": (video_path.name, video_file, "video/mp4")},
                                    timeout=(10, 60 * 60),
                                )
                            response.raise_for_status()
                            print("Upload complete:", response.json())
                        except requests.RequestException as exc:
                            print("UPLOAD FAILED:", exc)
                            print("Local video is preserved at:", video_path)
                    current_session = None
                    video_path = None
                    actual_size = None

            if recording:
                ok, frame = cap.read()
                if not ok:
                    print("Camera frame read failed; retrying...")
                    time.sleep(0.03)
                    continue
                if writer is None:
                    height, width = frame.shape[:2]
                    actual_size = (width, height)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(video_path), fourcc, args.record_fps, actual_size)
                    if not writer.isOpened():
                        writer.release()
                        writer = None
                        recording = False
                        raise RuntimeError("Could not create MP4 VideoWriter on Raspberry Pi.")
                elif (frame.shape[1], frame.shape[0]) != actual_size:
                    frame = cv2.resize(frame, actual_size)
                writer.write(frame)
            else:
                time.sleep(0.05)

    except KeyboardInterrupt:
        print("Keyboard interrupt received.")
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        print("Camera client stopped. Any completed local MP4 remains in:", save_dir.resolve())


if __name__ == "__main__":
    main()
