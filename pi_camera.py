
"""
SmashVision Raspberry Pi Camera Client

IDLE:
    FFmpeg captures JPEG preview frames.
    Pi uploads JPEG frames to Windows.

START:
    Stop preview process.
    Start local FFmpeg MP4 recording.
    No preview upload during recording.

STOP:
    Stop FFmpeg using SIGINT.
    Validate MP4 using ffprobe.
    Upload complete MP4 to Windows.
    Restart preview.
"""

import argparse
import json
import signal
import subprocess
import threading
import time

from datetime import datetime
from pathlib import Path

import requests


# ============================================================
# 1. CONFIG
# ============================================================

DEFAULT_SERVER = "192.168.10.180"
SERVER_PORT = 8000

UPLOAD_MAX_RETRIES = 8
UPLOAD_RETRY_DELAY = 5

CONNECT_TIMEOUT = 20
UPLOAD_READ_TIMEOUT = 1800
COMMAND_TIMEOUT = 5

PREVIEW_CONNECT_TIMEOUT = 3
PREVIEW_READ_TIMEOUT = 5


# ============================================================
# 2. SERVER URL
# ============================================================

def normalize_server(server):

    server = server.strip().rstrip("/")

    if not (server.startswith("http://") or server.startswith("https://")):
        server = f"http://{server}"

    if server.startswith("http://"):
        host_part = server[len("http://"):].split("/", 1)[0]
        if ":" not in host_part:
            server = f"http://{host_part}:{SERVER_PORT}"

    return server


# ============================================================
# 3. VIDEO VALIDATION
# ============================================================

def validate_video(video_path):

    if not video_path or not video_path.exists():

        print("[VIDEO] File does not exist.")
        return False

    size = video_path.stat().st_size

    if size < 1024:

        print("[VIDEO] File is empty or too small.")
        return False

    print(
        f"[VIDEO] File: {video_path.name} | "
        f"Size: {size / (1024 * 1024):.2f} MB"
    )

    try:

        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries",
                "format=duration,size:stream=codec_name,width,height,avg_frame_rate",
                "-of", "json",
                str(video_path)
            ],
            capture_output=True,
            text=True,
            timeout=30
        )

        if result.returncode != 0:

            print("[VIDEO] ffprobe validation failed:")
            print(result.stderr)

            return False

        data = json.loads(result.stdout)

        streams = data.get("streams", [])

        video_streams = [
            stream for stream in streams
            if stream.get("codec_name")
        ]

        if not video_streams:

            print("[VIDEO] No valid video stream found.")
            print("[VIDEO] ffprobe output:", result.stdout)

            return False

        fmt = data.get("format", {})

        duration = float(fmt.get("duration", 0) or 0)

        if duration <= 0:

            print("[VIDEO] Invalid video duration.")
            return False

        stream = video_streams[0]

        print("[VIDEO] MP4 validation successful.")
        print("[VIDEO] Codec:", stream.get("codec_name"))

        print(
            "[VIDEO] Resolution:",
            stream.get("width"),
            "x",
            stream.get("height")
        )

        print("[VIDEO] FPS:", stream.get("avg_frame_rate"))
        print(f"[VIDEO] Duration: {duration:.2f} seconds")

        return True

    except Exception as exc:

        print("[VIDEO] Validation error:", exc)

        return False


# ============================================================
# 4. UPLOAD VIDEO
# ============================================================

def _pending_queue_file(save_dir):
    return Path(save_dir) / "pending_uploads.json"


def enqueue_pending_upload(save_dir, video_path, session_id):
    import json
    qfile = _pending_queue_file(save_dir)
    items = []
    if qfile.exists():
        try:
            items = json.loads(qfile.read_text(encoding="utf-8"))
        except Exception:
            items = []
    entry = {"session_id": str(session_id), "video_path": str(video_path)}
    if not any(x.get("video_path") == entry["video_path"] for x in items):
        items.append(entry)
        qfile.write_text(json.dumps(items, indent=2), encoding="utf-8")
        print(f"[QUEUE] Saved offline video for auto-retry when Wi-Fi returns: {video_path.name}")


def flush_pending_uploads(base_url, save_dir):
    import json
    qfile = _pending_queue_file(save_dir)
    if not qfile.exists():
        return
    try:
        items = json.loads(qfile.read_text(encoding="utf-8"))
    except Exception:
        return
    if not items:
        return

    remaining = []
    for idx, item in enumerate(items):
        vpath = Path(item.get("video_path", ""))
        sid = item.get("session_id", "")
        if not vpath.exists() or not sid:
            continue
        print(f"[QUEUE] Retrying queued offline video: {vpath.name}")
        if not upload_video(base_url, vpath, sid, max_retries=2):
            remaining.append(item)
            remaining.extend(items[idx + 1:])
            break

    if remaining:
        qfile.write_text(json.dumps(remaining, indent=2), encoding="utf-8")
    else:
        qfile.unlink(missing_ok=True)


def upload_video(base_url, video_path, session_id, max_retries=UPLOAD_MAX_RETRIES):

    if not validate_video(video_path):
        return False

    stream_url = base_url + "/api/upload-stream"
    legacy_url = base_url + "/api/upload"
    file_size = video_path.stat().st_size

    for attempt in range(1, max_retries + 1):

        print("")
        print("=" * 55)
        print(f"[UPLOAD] Attempt {attempt}/{max_retries} (Disk Stream, {file_size / (1024 * 1024):.1f} MB)")
        print("[UPLOAD] Server:", stream_url)
        print("[UPLOAD] Video:", video_path.name)
        print("=" * 55)

        try:

            with video_path.open("rb") as video_file:

                response = requests.post(
                    stream_url,
                    params={
                        "session_id": session_id,
                        "filename": video_path.name,
                    },
                    data=video_file,
                    headers={
                        "Content-Type": "application/octet-stream",
                        "Content-Length": str(file_size),
                    },
                    timeout=(
                        CONNECT_TIMEOUT,
                        UPLOAD_READ_TIMEOUT,
                    ),
                )

            if response.status_code == 404:
                with video_path.open("rb") as video_file:
                    response = requests.post(
                        legacy_url,
                        data={"session_id": session_id},
                        files={"file": (video_path.name, video_file, "video/mp4")},
                        timeout=(CONNECT_TIMEOUT, UPLOAD_READ_TIMEOUT),
                    )

            print("[UPLOAD] HTTP status:", response.status_code)

            response.raise_for_status()

            try:
                result = response.json()
            except ValueError:
                result = response.text

            print("[UPLOAD] SUCCESS!")
            print("[UPLOAD] Server response:", result)
            print("[UPLOAD] Local video preserved:", video_path)

            return True

        except requests.exceptions.HTTPError as exc:

            status = (
                exc.response.status_code
                if exc.response is not None
                else None
            )

            print("[UPLOAD] HTTP ERROR:", exc)

            if status is not None and 400 <= status < 500 and status not in (408, 409, 429):
                return False

        except requests.exceptions.RequestException as exc:

            print("[UPLOAD] CONNECTION ERROR:", exc)

        if attempt < max_retries:
            wait_sec = min(30, UPLOAD_RETRY_DELAY * attempt)
            print(f"[UPLOAD] Waiting {wait_sec} seconds before retry...")
            time.sleep(wait_sec)

    print("[UPLOAD] ALL IMMEDIATE RETRIES FAILED.")
    print("[UPLOAD] Local video preserved:", video_path)

    return False


# ============================================================
# 5. CAMERA INPUT ARGUMENTS
# ============================================================

def camera_input_args(args):

    command = [
        "-f", "v4l2",
    ]

    if args.input_format and args.input_format.lower() != "auto":

        command += [
            "-input_format",
            args.input_format
        ]

    command += [
        "-framerate", str(args.record_fps),
        "-video_size", f"{args.width}x{args.height}",
        "-i", args.camera
    ]

    return command


# ============================================================
# 6. PREVIEW WORKER
# ============================================================

class PreviewWorker:

    def __init__(self, base_url, args, save_dir):

        self.base_url = base_url
        self.args = args
        self.save_dir = save_dir

        self.preview_url = base_url + "/api/pi/preview"

        self.stop_event = threading.Event()

        self.thread = None
        self.process = None
        self.log_file = None

        self.last_upload_error = 0

    def start(self):

        if self.thread is not None and self.thread.is_alive():
            return

        print("")
        print("[PREVIEW] Starting camera preview...")

        log_path = self.save_dir / "preview_ffmpeg.log"

        self.log_file = log_path.open(
            "w",
            encoding="utf-8"
        )

        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "warning",
            "-f", "v4l2",
        ]

        if self.args.input_format.lower() != "auto":

            command += [
                "-input_format",
                self.args.input_format
            ]

        command += [
            "-framerate", str(self.args.record_fps),

            "-video_size",
            f"{self.args.width}x{self.args.height}",

            "-i", self.args.camera,

            "-an",

            "-vf", "fps=2",

            "-q:v", "5",

            "-f", "image2pipe",
            "-vcodec", "mjpeg",

            "pipe:1"
        ]

        try:

            self.process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=self.log_file,
                bufsize=0
            )

        except Exception:

            self.log_file.close()
            self.log_file = None

            raise

        time.sleep(0.5)

        if self.process.poll() is not None:

            self.stop()

            raise RuntimeError(
                "FFmpeg preview failed to start. "
                "Check preview_ffmpeg.log"
            )

        self.stop_event.clear()

        self.thread = threading.Thread(
            target=self._preview_loop,
            daemon=True
        )

        self.thread.start()

        print("[PREVIEW] Preview is running.")
        print("[PREVIEW] Sending JPEG frames to Windows.")

    def _preview_loop(self):

        buffer = bytearray()
        last_error_log = 0

        while not self.stop_event.is_set():

            if self.process is None:
                break

            if self.process.poll() is not None:

                print("[PREVIEW] FFmpeg process stopped.")
                break

            try:

                chunk = self.process.stdout.read(65536)

                if not chunk:

                    time.sleep(0.05)
                    continue

                buffer.extend(chunk)

                while True:

                    start = buffer.find(b"\xff\xd8")

                    if start < 0:

                        if len(buffer) > 2:
                            del buffer[:-2]

                        break

                    end = buffer.find(
                        b"\xff\xd9",
                        start + 2
                    )

                    if end < 0:

                        if start > 0:
                            del buffer[:start]

                        break

                    jpeg = bytes(
                        buffer[start:end + 2]
                    )

                    del buffer[:end + 2]

                    if self.stop_event.is_set():
                        break

                    self._send_preview(jpeg)

            except Exception as exc:

                now = time.monotonic()

                if now - last_error_log > 5:

                    print("[PREVIEW] Error:", exc)
                    last_error_log = now

                time.sleep(0.1)

    def _send_preview(self, jpeg):

        try:

            response = requests.post(
                self.preview_url,

                files={
                    "file": (
                        "preview.jpg",
                        jpeg,
                        "image/jpeg"
                    )
                },

                timeout=(
                    PREVIEW_CONNECT_TIMEOUT,
                    PREVIEW_READ_TIMEOUT
                )
            )

            response.raise_for_status()

        except requests.exceptions.RequestException as exc:

            now = time.monotonic()

            if now - self.last_upload_error > 5:

                print("[PREVIEW] Cannot send preview:", exc)

                self.last_upload_error = now

    def stop(self):

        self.stop_event.set()

        if self.process is not None:

            if self.process.poll() is None:

                self.process.terminate()

                try:

                    self.process.wait(timeout=5)

                except subprocess.TimeoutExpired:

                    self.process.kill()
                    self.process.wait()

            if self.process.stdout is not None:

                try:
                    self.process.stdout.close()
                except Exception:
                    pass

            self.process = None

        if self.thread is not None:

            self.thread.join(timeout=7)
            self.thread = None

        if self.log_file is not None:

            self.log_file.close()
            self.log_file = None

        print("[PREVIEW] Preview stopped.")


# ============================================================
# 7. START FFMPEG RECORDING
#    Uses the known-working recording logic.
# ============================================================

def start_ffmpeg_recording(
    camera,
    width,
    height,
    fps,
    input_format,
    codec,
    video_path,
    log_path
):

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "warning",
        "-y",
        "-f", "v4l2",
    ]

    if input_format and input_format.lower() != "auto":

        command += [
            "-input_format",
            input_format
        ]

    command += [
        "-framerate", str(fps),
        "-video_size", f"{width}x{height}",
        "-i", camera,

        "-an",

        "-c:v", codec,
    ]

    if codec == "libx264":

        command += [
            "-preset", "ultrafast",
            "-tune", "zerolatency",
            "-crf", "25",
        ]

    command += [
        "-pix_fmt", "yuv420p",
        str(video_path),
    ]

    print("")
    print("[FFMPEG] Starting camera recording...")
    print("[FFMPEG] Camera:", camera)
    print(f"[FFMPEG] Resolution: {width}x{height}")
    print("[FFMPEG] FPS:", fps)
    print("[FFMPEG] Input format:", input_format)
    print("[FFMPEG] Codec:", codec)
    print("[FFMPEG] Output:", video_path)

    log_file = log_path.open(
        "w",
        encoding="utf-8"
    )

    try:

        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=log_file
        )

    except Exception:

        log_file.close()
        raise

    time.sleep(1)

    if process.poll() is not None:

        log_file.close()

        try:

            log_text = log_path.read_text(
                encoding="utf-8",
                errors="replace"
            )

        except OSError:

            log_text = ""

        raise RuntimeError(
            "FFmpeg exited immediately.\n"
            + log_text[-3000:]
        )

    print("[FFMPEG] Recording started successfully.")

    return process, log_file


# ============================================================
# 8. STOP FFMPEG RECORDING
#    Preserves the known-working SIGINT behavior.
# ============================================================

def stop_ffmpeg_recording(process, log_file):

    if process is None:
        return False

    print("")
    print("[FFMPEG] Stopping recording...")
    print("[FFMPEG] Finalizing MP4. Please wait...")

    try:

        if process.poll() is None:

            process.send_signal(signal.SIGINT)

        try:

            return_code = process.wait(timeout=120)

        except subprocess.TimeoutExpired:

            print("[FFMPEG] Graceful stop timed out.")
            print("[FFMPEG] Terminating FFmpeg...")

            process.terminate()

            try:

                return_code = process.wait(timeout=10)

            except subprocess.TimeoutExpired:

                print("[FFMPEG] Force killing FFmpeg...")

                process.kill()
                return_code = process.wait()

    finally:

        if log_file is not None:
            log_file.close()

    print("[FFMPEG] Process exit code:", return_code)

    if return_code == 0:

        print("[FFMPEG] FFmpeg exited normally.")
        return True

    if return_code == 255:

        print(
            "[FFMPEG] FFmpeg exited after SIGINT. "
            "Will verify MP4 before upload."
        )

        return True

    print("[FFMPEG] Unexpected exit code.")
    print("[FFMPEG] Check FFmpeg log.")

    return False


# ============================================================
# 9. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="SmashVision FFmpeg Raspberry Pi camera client"
    )

    parser.add_argument(
        "--server",
        default=DEFAULT_SERVER
    )

    parser.add_argument(
        "--camera",
        default="/dev/video0"
    )

    parser.add_argument(
        "--width",
        type=int,
        default=1920
    )

    parser.add_argument(
        "--height",
        type=int,
        default=1080
    )

    parser.add_argument(
        "--record-fps",
        type=int,
        default=30
    )

    parser.add_argument(
        "--input-format",
        default="mjpeg"
    )

    parser.add_argument(
        "--codec",
        default="libx264"
    )

    parser.add_argument(
        "--save-dir",
        default="recordings"
    )

    parser.add_argument(
        "--poll-interval",
        type=float,
        default=0.4
    )

    args = parser.parse_args()

    base_url = normalize_server(args.server)

    save_dir = Path(args.save_dir).expanduser()
    save_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("             SMASHVISION PI CAMERA")
    print("          PREVIEW + FFMPEG RECORDER")
    print("=" * 60)

    print("Server:", base_url)
    print("Camera:", args.camera)
    print(f"Resolution: {args.width}x{args.height}")
    print("FPS:", args.record_fps)
    print("Input format:", args.input_format)
    print("Codec:", args.codec)
    print("Save directory:", save_dir.resolve())

    print("=" * 60)

    # Check FFmpeg and FFprobe.
    for tool in ("ffmpeg", "ffprobe"):

        try:

            subprocess.run(
                [tool, "-version"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True
            )

        except (FileNotFoundError, subprocess.CalledProcessError):

            raise RuntimeError(
                f"{tool} not found. Install using: "
                "sudo apt install ffmpeg"
            )

    preview = PreviewWorker(
        base_url,
        args,
        save_dir
    )

    process = None
    log_file = None

    recording = False

    current_session = None
    video_path = None
    log_path = None

    last_poll = 0.0

    # Start preview immediately.
    preview.start()

    print("")
    print("[CAMERA] Waiting for START from web dashboard...")
    print("[CAMERA] Preview active. Aim the camera now.")

    try:

        while True:

            now = time.monotonic()

            # ============================================
            # POLL SERVER COMMAND
            # ============================================

            if now - last_poll >= args.poll_interval:

                last_poll = now

                try:

                    response = requests.get(
                        base_url + "/api/pi/command",
                        timeout=COMMAND_TIMEOUT
                    )

                    response.raise_for_status()

                    command = response.json()

                except requests.RequestException as exc:

                    print("[COMMAND] Cannot reach server:", exc)

                    time.sleep(0.5)
                    continue

                except ValueError:

                    print("[COMMAND] Invalid server response.")

                    time.sleep(0.5)
                    continue

                requested = bool(command.get("record"))
                requested_session = command.get("session_id")

                if not recording and not requested:
                    flush_pending_uploads(base_url, save_dir)

                # ========================================
                # START
                # ========================================

                if requested and not recording:

                    if not requested_session:

                        print(
                            "[COMMAND] START without session_id. Ignored."
                        )

                    else:

                        current_session = str(requested_session)

                        stamp = datetime.now().strftime(
                            "%Y%m%d_%H%M%S"
                        )

                        video_path = save_dir / (
                            f"smashvision_{stamp}_"
                            f"{current_session[:8]}.mp4"
                        )

                        log_path = save_dir / (
                            f"smashvision_{stamp}_"
                            f"{current_session[:8]}_ffmpeg.log"
                        )

                        print("")
                        print("[COMMAND] START received.")
                        print("[SESSION] ID:", current_session)

                        # Stop preview and release camera.
                        preview.stop()

                        try:

                            process, log_file = start_ffmpeg_recording(
                                camera=args.camera,
                                width=args.width,
                                height=args.height,
                                fps=args.record_fps,
                                input_format=args.input_format,
                                codec=args.codec,
                                video_path=video_path,
                                log_path=log_path
                            )

                            recording = True

                            print("[CAMERA] Local recording mode.")
                            print(
                                "[CAMERA] Preview uploads are disabled."
                            )

                        except Exception as exc:

                            print("[RECORD] Could not start recording:", exc)

                            process = None
                            log_file = None

                            recording = False

                            current_session = None
                            video_path = None
                            log_path = None

                            # Recover preview if recording failed.
                            try:
                                preview.start()
                            except Exception as preview_exc:
                                print(
                                    "[PREVIEW] Restart failed:",
                                    preview_exc
                                )

                # ========================================
                # STOP
                # ========================================

                elif not requested and recording:

                    print("")
                    print("[COMMAND] STOP received.")

                    # Stop with the original working SIGINT logic.
                    stop_ok = stop_ffmpeg_recording(
                        process,
                        log_file
                    )

                    process = None
                    log_file = None
                    recording = False

                    # Validate and upload using original logic.
                    if stop_ok and validate_video(video_path):

                        print("[RECORD] Recording completed.")

                        upload_success = upload_video(
                            base_url,
                            video_path,
                            current_session
                        )

                        if upload_success:

                            print("[SESSION] Upload completed.")

                        else:

                            enqueue_pending_upload(
                                save_dir,
                                video_path,
                                current_session
                            )
                            print(
                                "[SESSION] Upload failed for now. "
                                "Queued for automatic upload when Wi-Fi recovers."
                            )

                    else:

                        print(
                            "[RECORD] Recording was not finalized "
                            "successfully. Local file preserved."
                        )

                        print("[RECORD] FFmpeg log:", log_path)

                    current_session = None
                    video_path = None
                    log_path = None

                    # Restart preview after upload attempt.
                    try:

                        preview.start()

                        print("[CAMERA] Preview active again.")

                    except Exception as exc:

                        print("[PREVIEW] Could not restart:", exc)

                    print("[CAMERA] Waiting for next START...")

            # ============================================
            # CHECK RECORDING PROCESS
            # ============================================

            if recording and process is not None:

                return_code = process.poll()

                if return_code is not None:

                    print(
                        "[FFMPEG] WARNING: Recording process stopped "
                        "unexpectedly. Exit code:",
                        return_code
                    )

                    if log_file is not None:

                        log_file.close()
                        log_file = None

                    process = None
                    recording = False

                    print("[FFMPEG] Log:", log_path)

                    print(
                        "[RECORD] Local video will not be uploaded "
                        "automatically."
                    )

                    current_session = None
                    video_path = None
                    log_path = None

                    # Recover preview after unexpected recording stop.
                    try:

                        preview.start()

                    except Exception as exc:

                        print("[PREVIEW] Restart failed:", exc)

            time.sleep(0.02)

    except KeyboardInterrupt:

        print("")
        print("[SYSTEM] Keyboard interrupt received.")

    finally:

        # Stop preview if running.
        preview.stop()

        # Stop active recording if the user exits the program.
        if process is not None:

            print("[SYSTEM] Stopping FFmpeg before exit...")

            stop_ffmpeg_recording(
                process,
                log_file
            )

            if video_path is not None:

                print("[SYSTEM] Local recording preserved:", video_path)

        print("[SYSTEM] Camera client stopped.")
        print("[SYSTEM] Videos saved in:", save_dir.resolve())


if __name__ == "__main__":
    main()