# Group B Unit Tests (AI / Computer Vision / Backend - Python)

Bộ unit test này bám sát bảng **Test Plan (UT-04 → UT-12)** trong file logbook **ECE411 – SmashMentor (Badminton Pose Estimation & Coaching System)**.

## Danh sách file test

| Test ID | File | Module mục tiêu |
|---|---|---|
| UT-04 | `test_ut04_homography.py` | Court Homography Solver (`det(H) != 0`, reprojection error ≤ 1 px) |
| UT-05 | `test_ut05_yolov8_pose.py` | YOLOv8-Pose Detector (4 người đánh đôi, confidence ≥ 0.6, 0 false positive) |
| UT-06 | `test_ut06_hsv_reid.py` | HSV Re-ID Matcher (cosine similarity ≥ 0.85 cùng người, ≤ 0.50 khác áo) |
| UT-07 | `test_ut07_tracknet.py` | TrackNet Shuttle Tracker (3 frame liên tiếp `t-2, t-1, t`, tìm tâm cầu `(u, v)`) |
| UT-08 | `test_ut08_court_projection.py` | Court Coordinate Projection (chiếu `(foot_x, foot_y)` → BWF `0–6.1m × 0–13.4m`) |
| UT-09 | `test_ut09_track_lock.py` | Multi-Object Track Lock (không trùng ID trong frame, ID switches ≤ 2) |
| UT-10 | `test_ut10_mediapipe_3d_pose.py` | MediaPipe 3D Pose (33 world landmarks `(x, y, z)`, tâm hông làm gốc) |
| UT-11 | `test_ut11_overhead_posture.py` | Overhead / Smash Posture & Joint Angle (góc vai–khuỷu–cổ tay `0–180°`, không `NaN`) |
| UT-12 | `test_ut12_summary_aggregator.py` | Rally & Event Summary Aggregator (tổng hợp record & export JSON/CSV) |

## Cài đặt thư viện

```powershell
pip install pytest numpy opencv-python
```

*(Tùy chọn khi chạy với model thật trên dữ liệu video thực tế: `pip install ultralytics mediapipe torch`)*

## Cách chạy

Chạy toàn bộ các unit test nhóm B:

```powershell
pytest UT -v
```

Chạy riêng từng test case:

```powershell
pytest UT/test_ut04_homography.py -v
pytest UT/test_ut06_hsv_reid.py -v
pytest UT/test_ut12_summary_aggregator.py -v
```

Hoặc chạy bằng Python trực tiếp (từng file đều có block `if __name__ == "__main__":`):

```powershell
python UT/test_ut04_homography.py
```

## Lưu ý về dữ liệu mẫu / model thật

- Mặc định các test **chạy độc lập được ngay** với dữ liệu tổng hợp / mock (synthetic data) để bạn kiểm chứng logic toán học, pipeline và định dạng dữ liệu mà không cần GPU hay video sân thật.
- Các test cần model nặng (`UT-05` YOLOv8-Pose, `UT-07` TrackNet, `UT-10` MediaPipe 3D Pose) đều có **tích hợp tùy chọn chạy model thật** nếu bạn truyền biến môi trường hoặc đặt file ảnh/video/weights vào đúng đường dẫn (xem docstring đầu mỗi file test).
