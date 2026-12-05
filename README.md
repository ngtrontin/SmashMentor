# 🏸 SmashMentor (SmashVision) — Hệ thống AI Phân tích Kỹ thuật & Dáng đánh Cầu lông

**SmashMentor** *(giao diện hiển thị tên **SmashVision**)* là hệ thống ghi hình và phân tích kỹ thuật đánh cầu lông tự động dựa trên Thị giác máy tính (Computer Vision) và Học sâu (Deep Learning). Hệ thống kết hợp **Raspberry Pi** làm thiết bị camera sân tập và **Máy chủ Windows (FastAPI)** chạy chuỗi mô hình AI để phát hiện thời điểm chạm cầu, phân loại 5 động tác cầu lông, chấm điểm tư thế theo bộ góc chuẩn (*Golden Angles*) và đưa ra lời khuyên huấn luyện cá nhân hóa cho từng tài khoản người chơi.

---

## 📑 Mục lục
1. [Tính năng nổi bật](#-1-tính-năng-nổi-bật)
2. [Kiến trúc & Cách dự án hoạt động](#-2-kiến-trúc--cách-dự-án-hoạt-động)
3. [Các kỹ thuật & Mô hình AI sử dụng](#-3-các-kỹ-thuật--mô-hình-ai-sử-dụng)
4. [Yêu cầu hệ thống, Phần mềm & Extension cần cài đặt](#-4-yêu-cầu-hệ-thống-phần-mềm--extension-cần-cài-đặt)
5. [Hướng dẫn cài đặt & Chạy dự án](#-5-hướng-dẫn-cài-đặt--chạy-dự-án)
6. [Cấu trúc thư mục dự án](#-6-cấu-trúc-thư-mục-dự-án)
7. [Xử lý sự cố thường gặp (Troubleshooting)](#-7-xử-lý-sự-cố-thường-gặp-troubleshooting)

---

## ✨ 1. Tính năng nổi bật

- **Hai chế độ thu thập video linh hoạt**:
  - **Ghi hình từ xa qua Raspberry Pi**: Xem khung hình căn chỉnh camera trực tiếp trên web, điều khiển `START` / `STOP` từ trình duyệt, ghi video Full HD cục bộ bằng FFmpeg và tự động tải về máy chủ phân tích.
  - **Tải video trực tiếp trên Web**: Hỗ trợ tải tệp `.mp4` có sẵn từ máy tính ngay tại trang **Hồ sơ & Dáng đánh** mà không cần kết nối Raspberry Pi.
- **Theo dõi & Chọn người chơi tương tác**: Tự động dừng tại khung hình đầu tiên (hoặc khi mất dấu mục tiêu) để người dùng click chọn đúng vận động viên cần phân tích trong sân có nhiều người, kèm tính năng **Bỏ qua** khi người chơi bị che khuất.
- **Nhận diện thời điểm đánh & Phân loại 5 nhóm đường cầu**:
  - `Smash` (Đập cầu) · `Drive` (Tạt cầu) · `Net Shot` (Bỏ nhỏ) · `Lift` (Phông / Lốp) · `Block` (Chặn cầu).
- **Chấm điểm Góc Vàng (Golden Angle Scoring) & Huấn luyện viên AI**:
  - Đo lường 9 góc khớp cơ thể qua 3 giai đoạn (*Trước đánh*, *Lúc chạm cầu*, *Sau đánh*) và chấm điểm thang `100`.
  - Sinh lời khuyên sửa động tác tự nhiên bằng tiếng Việt qua **Google Gemini API** (tự động chuyển sang bộ luật chuyên gia nội bộ nếu chạy offline).
- **Quản lý Tài khoản & Tách biệt dữ liệu độc lập (SQLite)**:
  - Đăng ký, đăng nhập, lưu chỉ số thể chất (chiều cao, cân nặng, BMI, tầm với ước tính, tay thuận, trình độ, mục tiêu).
  - Mỗi tài khoản chỉ nhìn thấy, phát và quản lý video / lịch sử cú đánh của riêng mình; hỗ trợ nhiều tài khoản tải lên và phân tích đồng thời; hỗ trợ chế độ **Khách trải nghiệm** tự động dọn dữ liệu khi rời trang.

---

## 🔄 2. Kiến trúc & Cách dự án hoạt động

### Sơ đồ tổng thể

```mermaid
flowchart LR
    subgraph Pi["📷 Raspberry Pi Camera Client (pi_camera.py)"]
        CAM["USB / CSI Camera (/dev/video0)"] --> FFMPEG_PRE["FFmpeg MJPEG Preview (2 FPS)"]
        CAM --> FFMPEG_REC["FFmpeg H.264 MP4 Recorder"]
        FFMPEG_REC --> FFPROBE["ffprobe Kiểm tra MP4"]
    end

    subgraph Server["🖥️ Máy chủ AI Windows (host_server.py - FastAPI :8000)"]
        API["REST API & Session Manager"]
        DB[("SQLite WAL\nsmashmentor.db")]
        PIPE["Pipeline Phân tích Video AI"]
        YOLO["1. YOLOv8n-Pose + ByteTrack\n(17 khớp xương & Track ID)"]
        HIT["2. BiLSTM Hit Detector\n(Phát hiện frame chạm cầu)"]
        CLS["3. BiGRU V3 Classifier\n(Phân loại 5 động tác)"]
        GOLD["4. Golden Angle Scorer\n(Chấm điểm 9 góc × 3 pha)"]
        COACH["5. Tư vấn kỹ thuật\n(Gemini API / Rule Fallback)"]

        API <--> DB
        API --> PIPE
        PIPE --> YOLO --> HIT --> CLS --> GOLD --> COACH
    end

    subgraph Web["🌐 Giao diện Web (web/)"]
        UI_LOGIN["login.html\n(Đăng nhập / Đăng ký)"]
        UI_DASH["index.html\n(Điều khiển & Chọn người chơi)"]
        UI_PROF["profile.html\n(Hồ sơ, Thống kê & Kho Video)"]
    end

    FFMPEG_PRE -- "POST /api/pi/preview" --> API
    API -- "GET /api/pi/command" --> Pi
    FFPROBE -- "POST /api/upload" --> API
    Web <-->|"HTTP + Cookie / Bearer Token"| API
```

### Quy trình hoạt động chi tiết

1. **Xác thực người dùng**: Người dùng đăng nhập/đăng ký tại `login.html` (hoặc dùng chế độ Khách). Máy chủ xác thực với cơ sở dữ liệu `smashmentor.db` và cấp phiên làm việc riêng (`owner_id`).
2. **Đưa video vào hệ thống**:
   - **Cách A (Qua Raspberry Pi)**: Khi rảnh (`IDLE`), Pi chụp ảnh preview gửi về server để người dùng căn góc máy. Khi nhấn `START RECORDING`, Pi tắt preview và dùng `ffmpeg` ghi tệp `.mp4` trực tiếp vào thẻ nhớ Pi (tránh nghẽn băng thông Wi-Fi và rớt khung hình). Khi nhấn `STOP & UPLOAD`, Pi đóng file an toàn bằng tín hiệu `SIGINT`, kiểm tra tính toàn vẹn bằng `ffprobe` rồi tải trọn vẹn tệp `.mp4` lên máy chủ Windows. *(Nếu Pi đang offline hoặc mất mạng giữa chừng, máy chủ tự động phát hiện timeout và hủy chờ để không làm treo giao diện).*
   - **Cách B (Tải từ máy tính)**: Người dùng vào `profile.html` → nhấn **+ Thêm video** → chọn tệp `.mp4` để gửi thẳng lên `POST /api/upload-video`.
3. **Chọn người chơi mục tiêu (`waiting_selection`)**:
   - Server đọc từng khung hình bằng OpenCV và chạy `YOLOv8n-Pose` + `ByteTrack`. Các khung hình không có người tự động được bỏ qua.
   - Ngay khi phát hiện người trong sân, tiến trình tạm dừng và hiển thị khung hình có vẽ các ô `ID` lên web. Người dùng nhấp chuột vào người chơi muốn phân tích (hoặc nhấn **BỎ QUA** nếu người chơi đang bị khuất sau người khác).
4. **Phát hiện cú đánh, Phân loại & Chấm điểm**:
   - Xuyên suốt video, chuỗi khớp xương của người chơi đã chọn được đưa vào mô hình **BiLSTM Hit Detector** để tìm chính xác khung hình chạm cầu (`event_frame`).
   - Với mỗi cú chạm cầu tìm thấy, hệ thống trích xuất cửa sổ **21 khung hình** (`[event_frame - 10, event_frame + 10]`) đưa vào mô hình **BiGRU V3** để phân loại 1 trong 5 động tác, đồng thời tính toán độ lệch góc khớp so với mẫu tham chiếu và sinh lời khuyên sửa động tác.
5. **Lưu trữ & Thống kê**: Toàn bộ kết quả của từng cú đánh và video được lưu vào SQLite (`smashmentor.db`) gắn với tài khoản chủ sở hữu, đồng thời xuất báo cáo `.json` / `scores.csv` trong thư mục `match_results/`.

---

## 🧠 3. Các kỹ thuật & Mô hình AI sử dụng

### 3.1. Ước lượng tư thế & Theo dõi đa đối tượng (`YOLOv8n-Pose` + `ByteTrack`)
- Sử dụng mô hình **YOLOv8 Nano Pose** (`yolov8n-pose.pt`) trích xuất **17 điểm khớp chuẩn COCO** cho mỗi người trong khung hình, mỗi khớp gồm $(x, y, \text{confidence})$ → vector `51` chiều.
- Tích hợp thuật toán **ByteTrack** (`bytetrack.yaml`) để duy trì `track_id` xuyên suốt pha cầu. Mỗi phiên phân tích khởi tạo bộ theo dõi riêng biệt giúp nhiều tài khoản có thể phân tích video cùng lúc mà không bị xung đột ID.
- Kiểm soát chất lượng tư thế: Chỉ chấp nhận khung hình khi tỷ lệ khớp có độ tin cậy $\ge 0.25$ đạt tối thiểu `60%` (`MIN_VALID_RATIO = 0.60`).

### 3.2. Phát hiện thời điểm chạm cầu (`BiLSTM Hit Detector` — PyTorch)
- **Kiến trúc**: Mạng **Bidirectional LSTM** 2 lớp (`hidden_size = 96`, hai chiều → `192` đơn vị) + `LayerNorm` + `Dropout(0.3)` + tầng `Linear` kết hợp hàm `Sigmoid` (tệp trọng số `hit_detector/best_hit_detector.pt`).
- **Biểu diễn đặc trưng**: Tọa độ $(x, y)$ của 17 khớp được **chuẩn hóa cục bộ theo Bounding Box** của người chơi ở từng khung hình (giúp bất biến với khoảng cách xa/gần camera), ghép thành chuỗi trượt `30` khung hình liên tiếp.
- **Lọc hậu xử lý thời gian**: Một cú đánh chỉ được xác nhận khi xác suất vượt ngưỡng $\ge 0.60$ liên tiếp trong `CONFIRM_FRAMES = 3` khung hình và cách cú đánh trước ít nhất `MIN_HIT_GAP = 15` khung hình.

### 3.3. Phân loại 5 động tác cầu lông (`BiGRU V3 Pose-Only` — TensorFlow/Keras)
- **Kiến trúc**: Các tầng `Dense (128 → 64)` trích xuất đặc trưng không gian kết hợp mạng hồi quy hai chiều **BiGRU (96 units)** trên chuỗi thời gian `21` khung hình × `51` đặc trưng (`bfmd_pose_21_5class_no_drop_bigru_v3/best_model_pose_only_v3.keras`).
- **Chuẩn hóa dữ liệu**: Tọa độ khớp chuẩn hóa theo kích thước khung hình, sau đó chuẩn hóa Z-score theo thống kê tập huấn luyện BFMD (`mean_x`, `std_x`, `mean_y`, `std_y`); các khớp bị che khuất được gán về `0` sau chuẩn hóa.
- **Đầu ra**: Phân phối xác suất Softmax trên 5 lớp kỹ thuật (`smash`, `drive`, `net_shot`, `lift`, `block`).

### 3.4. Phân tích sinh cơ học & Chấm điểm "Góc Vàng" (*Golden Angle Scoring*)
- **9 góc cơ thể 2D** được tính bằng tích vô hướng vector từ tọa độ khớp:
  - Khuỷu tay trái/phải (`left_elbow`, `right_elbow`), Vai trái/phải (`left_shoulder`, `right_shoulder`), Hông trái/phải (`left_hip`, `right_hip`), Gối trái/phải (`left_knee`, `right_knee`) và Độ nghiêng thân người so với phương thẳng đứng (`trunk_lean`).
- **Chia 3 pha chuyển động** trên cửa sổ 21 khung hình:
  - `before_hit` (Chuẩn bị: frame `0–9`), `hit` (Tiếp xúc cầu / Keyframe: frame `10`), `after_hit` (Kết thúc: frame `11–20`).
- **Công thức chấm điểm bền vững (Robust Gaussian Similarity)**:
  - Sử dụng độ lệch chuẩn ước lượng bền vững từ khoảng tứ phân vị $\sigma_{\text{IQR}} = \frac{Q_{75} - Q_{25}}{1.349}$ trên phân phối mẫu tham chiếu (`golden_angle_reference.csv`) để giảm nhiễu ngoại lai:
    $$z = \frac{|\theta_{\text{actual}} - \theta_{\text{median}}|}{\max(\sigma, 5.0)}, \qquad \text{Score} = 100 \cdot e^{-0.5 z^2}$$
  - Điểm tổng thể của cú đánh là trung bình cộng điểm của tất cả các khớp hợp lệ qua 3 pha.

### 3.5. Huấn luyện viên ảo AI (*LLM Coaching* + *Rule-based Fallback*)
- Chuyển đổi các khớp có độ lệch đáng kể ($|\Delta \theta| \ge 5^\circ$, ưu tiên pha tiếp xúc cầu `hit`) thành ngữ cảnh gửi tới **Google Gemini API** với System Prompt đóng vai huấn luyện viên cầu lông.
- Áp dụng bộ lọc Regex hậu kiểm để loại bỏ mọi câu trả lời chứa thông số độ kỹ thuật khô khan và lưu cache theo mã băm `SHA-256` đồng thời ghi trực tiếp lời khuyên vào bảng `hits` trong SQLite. Nếu không cấu hình `GEMINI_API_KEY` hoặc mất mạng Internet, hệ thống tự động dùng bộ sinh lời khuyên theo luật (`_rule_based_advice`).

### 3.6. Kỹ thuật Backend, Cơ sở dữ liệu & Bảo mật
- **FastAPI + Uvicorn** xử lý bất đồng bộ kết hợp luồng nền (`threading.Thread` + `Condition` + khóa suy luận mô hình `model_infer_lock`).
- **SQLite chế độ WAL (`Write-Ahead Logging`)**: Đảm bảo đọc/ghi đồng thời mượt mà mà không cần cài đặt máy chủ CSDL rời.
- **Bảo mật xác thực & Phân quyền**:
  - Mật khẩu người dùng được băm một chiều bằng `PBKDF2-HMAC-SHA256` (`120.000` vòng lặp + salt ngẫu nhiên 16 byte, so sánh chống tấn công thời gian bằng `hmac.compare_digest`).
  - Xác thực qua `HttpOnly Session Cookie` kết hợp `Bearer Token`, bảo vệ cả các API dữ liệu lẫn luồng phát video trực tiếp (`GET /api/videos/{filename}/stream`).

---

## 🛠️ 4. Yêu cầu hệ thống, Phần mềm & Extension cần cài đặt

### 4.1. Phần mềm bắt buộc
| Thành phần | Yêu cầu trên Máy chủ Windows (Host) | Yêu cầu trên Raspberry Pi *(Tùy chọn)* |
| :--- | :--- | :--- |
| **Hệ điều hành** | Windows 10 / 11 (64-bit) | Raspberry Pi OS (Bullseye / Bookworm) |
| **Python** | **Python 3.10 hoặc 3.11** *(khuyên dùng `3.11.9`)* | Python 3.9+ |
| **Công cụ đa phương tiện** | Không bắt buộc (đã có OpenCV) | **`ffmpeg`** và **`ffprobe`** (`sudo apt install ffmpeg`) |
| **Phần cứng tăng tốc** | CPU đa nhân hoặc GPU NVIDIA hỗ trợ CUDA *(tự động nhận diện `cuda:0` nếu có)* | Raspberry Pi 4 / 5 + USB Webcam hoặc Pi Camera (V4L2) |

### 4.2. Các Plugin & Extension khuyên cài trên VS Code / Antigravity / Cursor
Khi mở mã nguồn dự án trong trình soạn thảo, bạn nên cài đặt các extension sau trong mục **Extensions (`Ctrl + Shift + X`)**:

1. **Python** (`ms-python.python`) & **Pylance** (`ms-python.vscode-pylance`) — Hỗ trợ chạy môi trường ảo `venv`, kiểm tra kiểu dữ liệu và debug `host_server.py`.
2. **SQLite Viewer** (`qwtel.sqlite-viewer`) — Cho phép nhấp trực tiếp vào file `smashmentor.db` ngay trong IDE để xem trực quan các bảng `users`, `sessions`, `videos`, `hits` như bảng tính.
3. **DotENV** (`mikestead.dotenv`) — Hỗ trợ tô màu cú pháp cho file cấu hình `.env`.
4. **Thunder Client** (`rangav.vscode-thunder-client`) *(tùy chọn)* — Hỗ trợ test nhanh các REST API *(ngoài ra FastAPI cũng đã tích hợp sẵn trang Swagger UI tại `http://localhost:8000/docs`)*.

> ⚠️ **Lưu ý quan trọng về Extension *Live Server***:
> **KHÔNG** khởi chạy giao diện bằng extension *Live Server* (cổng `5500`). Toàn bộ giao diện web trong thư mục `web/` đã được tích hợp và phục vụ trực tiếp bởi máy chủ FastAPI tại **`http://localhost:8000`**.

---

## 🚀 5. Hướng dẫn cài đặt & Chạy dự án

### Bước 1: Clone dự án từ GitHub

```powershell
git clone https://github.com/<ten-tai-khoan-cua-ban>/SmashMentor.git
cd SmashMentor
```

### Bước 2: Tạo môi trường ảo (Virtual Environment) & Cài đặt thư viện trên Windows

Mở **PowerShell** tại thư mục gốc của dự án và chạy:

```powershell
# 1. Tạo môi trường ảo Python
python -m venv venv

# 2. Kích hoạt môi trường ảo
.\venv\Scripts\Activate.ps1

# (Nếu Windows báo lỗi ExecutionPolicy khi chạy Activate.ps1, hãy chạy lệnh dưới rồi thử lại):
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 3. Nâng cấp pip và cài đặt các thư viện cần thiết cho máy chủ AI
python -m pip install --upgrade pip
pip install -r requirements-host.txt
```

*(Ghi chú: Nếu máy của bạn có card đồ họa rời NVIDIA và muốn tăng tốc bằng GPU, bạn có thể cài bản PyTorch hỗ trợ CUDA từ [pytorch.org](https://pytorch.org/get-started/locally/) trước hoặc sau khi chạy `requirements-host.txt`).*

### Bước 3: Cấu hình biến môi trường (`.env`)

Sao chép file mẫu `.env.example` thành `.env`:

```powershell
Copy-Item .env.example .env
```

Mở file `.env` và điền khóa API Gemini của bạn (lấy miễn phí tại [Google AI Studio](https://aistudio.google.com/)):

```env
GEMINI_API_KEY=AIzaSy...
GEMINI_MODEL=gemini-2.5-flash
GEMINI_TIMEOUT_SEC=20.0
```

> *Nếu bạn chưa có `GEMINI_API_KEY`, hệ thống **vẫn chạy đầy đủ 100% tính năng** và tự động dùng bộ sinh lời khuyên theo luật nội bộ.*

### Bước 4: Khởi động Máy chủ AI trên Windows

```powershell
.\venv\Scripts\python.exe host_server.py
```

Khi màn hình console hiện thông báo `Models loaded` và `Uvicorn running on http://0.0.0.0:8000`, hãy mở trình duyệt truy cập:
- **Bảng điều khiển chính**: `http://localhost:8000`
- **Đăng nhập / Đăng ký tài khoản**: `http://localhost:8000/login.html`
- **Hồ sơ & Tải video từ máy tính**: `http://localhost:8000/profile.html`
- **Tài liệu API tự động (Swagger UI)**: `http://localhost:8000/docs`

### Bước 5: Chạy Camera Client trên Raspberry Pi *(Tùy chọn — dùng khi ghi hình sân tập)*

Trên Raspberry Pi (cùng mạng Wi-Fi / LAN với máy chủ Windows):

```bash
# 1. Cài đặt FFmpeg và thư viện Python
sudo apt update && sudo apt install -y ffmpeg
pip install -r requirements-pi.txt

# 2. Chạy client kết nối tới địa chỉ IPv4 của máy chủ Windows (thay IP của máy Windows vào --server)
python3 pi_camera.py --server http://<IP_MAY_WINDOWS>:8000 --camera /dev/video0 --width 1920 --height 1080 --record-fps 30
```

*(Để xem địa chỉ IPv4 của máy Windows, mở PowerShell gõ `ipconfig` và tìm dòng `IPv4 Address`).*

---

## 📂 6. Cấu trúc thư mục dự án

```text
SmashMentor/
├── host_server.py                 # Máy chủ FastAPI chính: Auth, API, Pipeline AI & Chấm điểm
├── database.py                    # Tầng cơ sở dữ liệu SQLite (users, sessions, videos, hits)
├── pi_camera.py                   # Client chạy trên Raspberry Pi (Preview MJPEG + Ghi MP4 FFmpeg)
├── yolov8n-pose.pt                # Trọng số mô hình YOLOv8n-Pose (17 khớp xương)
├── hit_detector/
│   └── best_hit_detector.pt       # Trọng số mô hình PyTorch BiLSTM phát hiện thời điểm chạm cầu
├── bfmd_pose_21_5class_no_drop_bigru_v3/
│   ├── best_model_pose_only_v3.keras  # Mô hình Keras BiGRU V3 phân loại 5 động tác
│   ├── config_pose_only_v3.json       # Cấu hình lớp & thông số chuẩn hóa Z-score
│   └── summary_pose_only_v3.json      # Báo cáo độ chính xác trên tập kiểm thử
├── angles_output/
│   └── golden_angles_pose_only_v3/
│       ├── golden_angle_reference.csv # Phân phối góc khớp tham chiếu chuẩn (Median, IQR, Std)
│       └── golden_angle_config.json   # Cấu hình định nghĩa 3 pha chuyển động
├── web/                           # Giao diện người dùng (Frontend)
│   ├── index.html                 # Trang điều khiển phiên ghi hình & chọn người chơi
│   ├── login.html                 # Trang đăng nhập, đăng ký & tài khoản mẫu
│   ├── profile.html               # Trang hồ sơ thể chất, biểu đồ đường cầu & quản lý video
│   ├── app.js                     # Logic giao tiếp API, xác thực, bảng điểm & trình phát video
│   └── style.css                  # Giao diện Dark Mode của hệ thống
├── requirements-host.txt          # Danh sách thư viện Python cho máy chủ Windows
├── requirements-pi.txt            # Danh sách thư viện Python cho Raspberry Pi
├── .env.example                   # File mẫu cấu hình biến môi trường
├── smashmentor.db                 # Cơ sở dữ liệu SQLite (tự động khởi tạo khi chạy server)
├── uploaded_videos/               # Thư mục lưu tệp MP4 tải lên (tự động tạo, không đẩy lên Git)
└── match_results/                 # Thư mục xuất báo cáo JSON/CSV chi tiết từng buổi tập
```

---

## 🔧 7. Xử lý sự cố thường gặp (Troubleshooting)

1. **Lỗi `Method Not Allowed` khi Đăng nhập / Đăng ký**:
   - Đảm bảo bạn đã khởi động `host_server.py` bản mới nhất (nhấn `Ctrl + C` ở cửa sổ terminal cũ và chạy lại `.\venv\Scripts\python.exe host_server.py`), và truy cập qua `http://localhost:8000/login.html` rồi nhấn `Ctrl + F5` để xóa bộ nhớ đệm trình duyệt.
2. **Raspberry Pi không kết nối được tới máy chủ Windows (`Cannot reach server`)**:
   - Kiểm tra cả hai thiết bị đang dùng chung một mạng LAN/Wi-Fi.
   - Mở cổng `8000` trên Windows Defender Firewall (Inbound Rule → TCP Port `8000`).
3. **Không dùng Raspberry Pi thì có chạy được dự án không?**:
   - **Hoàn toàn được.** Bạn chỉ cần chạy `host_server.py` trên Windows, đăng nhập tại `http://localhost:8000/login.html`, vào mục **Hồ sơ & Dáng đánh** → nhấn **+ Thêm video** để tải bất kỳ tệp `.mp4` cầu lông nào lên để AI phân tích.
4. **Muốn xóa trắng dữ liệu tài khoản để test lại từ đầu**:
   - Dừng `host_server.py`, xóa file `smashmentor.db` (cùng các thư mục con trong `uploaded_videos/` và `match_results/` nếu muốn), sau đó chạy lại `host_server.py` — hệ thống sẽ tự động khởi tạo lại cơ sở dữ liệu mới.
