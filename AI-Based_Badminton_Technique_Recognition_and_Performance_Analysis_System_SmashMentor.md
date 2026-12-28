# AI-Based Badminton Technique Recognition and Performance Analysis System (SmashMentor / SmashVision)

## Abstract
This study presents **SmashMentor (SmashVision)**, an end-to-end AI-based badminton technique recognition and biomechanical performance analysis system built upon **YOLOv8-Pose**, multi-object player tracking, sequential deep learning models, and large language model (LLM)-assisted coaching. Rather than relying solely on isolated frame classification, the implemented pipeline processes continuous rally and training videos through four sequential stages: (1) human keypoint extraction and multi-person tracking using **YOLOv8n-Pose** ($17$ COCO keypoints, $51$ spatial-confidence features) integrated with **ByteTrack** and interactive target-player locking; (2) temporal shuttlecock-impact localization using a two-layer **Bidirectional LSTM (BiLSTM) Hit Detector** operating on $30$-frame bounding-box-normalized pose windows; (3) stroke recognition across five core badminton techniques—**Smash**, **Drive**, **Net Shot**, **Lift**, and **Block**—using a hybrid **Multi-Layer Perceptron with Bidirectional Gated Recurrent Unit (MLP-BiGRU V3)** architecture over centered $21$-frame pose windows; and (4) **Movement Quality Assessment (MQA)** via **Golden-Angle Biomechanical Scoring** across nine 2D body angles segmented into three temporal phases (*Before Hit*, *Hit Keyframe*, and *After Hit*) using interquartile-range (IQR) robust Z-scores and Gaussian similarity functions. Corrective coaching cues are generated in natural language through the **Google Gemini API** with regex-enforced guardrails and a deterministic rule-based fallback. Architecturally, the system adopts an **Edge–Host design** combining a **Raspberry Pi FFmpeg camera client** for local Full-HD recording and MJPEG previewing with a **Windows FastAPI server** backed by a **SQLite Write-Ahead Logging (WAL)** multi-account database. Experimental evaluation on the curated BFMD pose-only dataset ($6,633$ stroke sequences) and $5,405$ temporal hit-detection test windows demonstrates **`94.95%` accuracy (`94.77%` F1-score)** for impact detection and **`70.01%` overall test accuracy (`70.19%` weighted F1-score, `88.22%` F1-score on Smash)** for five-class pose-only stroke classification, while end-to-end tests on self-collected Raspberry Pi and rally videos validate reliable phase-level biomechanical scoring and actionable coaching feedback.

**Keywords—** *Badminton, Human Pose Estimation, YOLOv8-Pose, ByteTrack, BiLSTM Hit Detection, MLP-BiGRU, Movement Quality Assessment, Golden-Angle Scoring, Edge–Host Web System.*

---

## I. Introduction

### 1.1 Background and Motivation
Badminton is a high-speed racket sport requiring athletes to execute diverse strokes with precise body posture, kinetic-chain coordination, accurate impact timing, and rapid recovery footwork. The biomechanical quality of each stroke directly governs shot velocity, trajectory control, energy efficiency, and musculoskeletal injury risk during both training and competitive play. Traditionally, technique evaluation relies on in-person coaching observation or manual frame-by-frame video inspection. While experienced coaches provide valuable qualitative guidance, manual assessment is time-intensive, unavailable to many recreational players, and susceptible to subjective variation. Furthermore, pinpointing subtle joint-angle deviations across the preparation, impact, and follow-through phases of a sub-second swing is difficult through naked-eye observation alone.

Recent advances in Artificial Intelligence (AI) and computer vision have enabled automated, quantitative sports performance analysis. **Human Pose Estimation (HPE)** extracts anatomical keypoints—such as shoulders, elbows, wrists, hips, knees, and ankles—directly from standard monocular RGB video without wearable sensors [1]. By coupling skeletal keypoint trajectories with temporal deep learning architectures, sequential motion patterns can be modeled to detect stroke instants and distinguish badminton techniques based on spatial-temporal kinematics. Beyond categorical recognition, **Action Quality Assessment (AQA)** evaluates how well an action is executed relative to reference biomechanical distributions, bridging the gap between stroke classification and practical coaching [2].

Motivated by these developments, this study designs and implements **SmashMentor (SmashVision)**, an integrated badminton technique recognition and performance analysis platform. The system extracts $17$-keypoint skeletal trajectories via **YOLOv8n-Pose** and **ByteTrack**, localizes impact frames with a **BiLSTM Hit Detector**, classifies five fundamental rally strokes (**Smash**, **Drive**, **Net Shot**, **Lift**, and **Block**) using an **MLP-BiGRU V3** network, and quantifies execution quality across nine body angles and three swing phases against empirical reference distributions. Finally, numerical joint deviations are translated into concise, player-friendly corrective advice through a hybrid **Gemini LLM + Rule-Based Coaching Engine** accessible via a multi-user web dashboard connected to a **Raspberry Pi** court recorder.

### 1.2 Related Works
Prior research has explored computer vision and deep learning methods for badminton stroke recognition, skeletal pose tracking, and movement quality evaluation.

Li et al. [3] proposed a deep learning framework for badminton action recognition and quality assessment integrating human pose estimation, player tracking, a SlowFast video backbone for action classification, and a Siamese network for execution quality scoring. Their work demonstrated the value of unifying stroke identification and quality evaluation within a single pipeline, though two-stream raw-pixel video backbones incur substantial computational overhead.

Luo et al. [4] developed an integrated deep learning framework combining human pose estimation with shot-level temporal modeling for real-time badminton action analysis. Their findings confirmed that skeletal pose cues capture compact, discriminative motion representations for dynamic overhead and mid-court strokes while reducing sensitivity to background clutter.

Fadhlan and Wiil [5] investigated recurrent LSTM stroke classification from OpenPose-extracted keypoints across four badminton strokes (*Serve*, *Smash*, *Backhand*, and *Lift*), highlighting how camera viewpoint variations, keypoint normalization strategies, and court recording conditions affect model generalization.

Despite these contributions, key practical gaps remain when deploying pose-based analysis in real training environments: (1) continuous rally or practice recordings require accurate **temporal hit localization** and **target-player tracking** before fixed-window stroke classification can be applied; (2) pose-only taxonomies must account for visual ambiguity when shuttlecock trajectories are absent; and (3) biomechanical quality scores must be converted into natural, non-technical coaching instructions rather than raw angular tables. Addressing these challenges forms the core motivation of SmashMentor.

### 1.3 Research Objectives
The overarching objective of this study is to develop and validate an end-to-end AI-based badminton technique recognition and biomechanical performance analysis system integrating pose estimation, temporal deep learning, reference-distribution angle scoring, and edge-assisted video capture. The specific objectives are:

1. **Pose Extraction & Multi-Player Tracking**: Extract $17$ anatomical keypoints per frame using **YOLOv8n-Pose** paired with **ByteTrack**, supporting interactive target-player selection and automatic occlusion skipping in multi-person courts.
2. **Temporal Hit Detection**: Develop a **Bidirectional LSTM (BiLSTM)** hit detector over sliding $30$-frame bounding-box-normalized pose sequences to localize shuttlecock impact keyframes in untrimmed videos.
3. **Five-Class Technique Recognition**: Investigate sequential deep learning architectures (contrasting spatial CNN, unidirectional CNN-LSTM, and bidirectional **MLP-BiGRU**) and deploy an optimized **MLP-BiGRU V3** classifier over $21$-frame windows for five core strokes: **Smash**, **Drive**, **Net Shot**, **Lift**, and **Block**.
4. **Phase-Specific Biomechanical Scoring**: Quantify movement quality on a `0–100` scale across nine 2D joint and trunk angles partitioned into three swing phases (*Before Hit*, *Hit*, *After Hit*) using IQR-robust Z-scores against empirical reference distributions.
5. **Automated Coaching Generation**: Translate detected phase and joint deviations into concise natural-language corrective cues via **Google Gemini API** with deterministic rule-based fallback.
6. **Edge–Host Multi-User Deployment**: Implement a complete **Raspberry Pi + Windows FastAPI + SQLite** platform supporting remote camera preview/recording, offline web video upload, per-account session isolation, and historical progress tracking.

---

## II. Literature Review

### 2.1 Background of Badminton Technique Analysis
Badminton strokes demand rapid kinetic-chain transfer from lower-limb ground reaction forces through hip-trunk rotation to shoulder abduction, elbow extension, and forearm pronation/supination. Common rally strokes—including **Smash**, **Drive**, **Net Shot**, **Lift**, and **Block**—exhibit distinct kinematic signatures across preparation, impact, and recovery phases. Manual coaching evaluation remains the gold standard in elite settings, yet recreational and club-level athletes rarely have continuous access to individualized biomechanical feedback. Automated pose-based video analysis offers an objective, repeatable, and sensor-free alternative.

### 2.2 Existing Badminton Action Recognition Systems
Existing vision-based badminton systems broadly fall into RGB appearance-based networks (e.g., 3D CNNs, SlowFast [3]) and skeleton pose-based temporal networks (e.g., OpenPose/YOLO-Pose + LSTM/GRU [4], [5]). Appearance-based models capture racket and shuttlecock context but require heavy GPU memory and are sensitive to lighting and court backgrounds. Skeleton-based approaches compress each frame into low-dimensional anatomical coordinates ($51$ floats for $17$ keypoints), enabling fast inference on standard hardware while directly exposing joint geometry for downstream biomechanical scoring.

| Study | Method / Backbone | Primary Task | Key Limitation / Focus |
| :--- | :--- | :--- | :--- |
| Li et al. [3] | Pose tracking + SlowFast + Siamese Network | Stroke recognition & quality scoring | High computational cost of RGB video backbones |
| Luo et al. [4] | Pose estimation + temporal shot-level network | Real-time shot-level recognition | Does not provide phase-level joint coaching cues |
| Fadhlan & Wiil [5] | OpenPose keypoints + unidirectional LSTM | Four-stroke pose classification | Sensitive to camera viewpoint; no quality scoring |
| **SmashMentor (Ours)** | **YOLOv8n-Pose + ByteTrack + BiLSTM + MLP-BiGRU V3 + Golden-Angle MQA + Gemini Coach** | **Untrimmed hit detection, 5-stroke classification, 3-phase angle scoring & AI coaching** | **Pose-only modality (excludes shuttlecock trajectory)** |

*Table I. Summary of Related Studies and Comparison with SmashMentor.*

### 2.3 Human Pose Estimation for Sports Analysis
Human Pose Estimation (HPE) localizes anatomical landmarks in 2D image space [1]. In this system, **YOLOv8n-Pose** [6] is adopted for single-stage human bounding-box detection and top-down/single-pass keypoint regression according to the $17$-keypoint COCO topology (`nose`, `eyes`, `ears`, `left/right shoulders`, `elbows`, `wrists`, `hips`, `knees`, and `ankles`). At frame $t$, the detected pose of the tracked player is represented as:

$$P_t = \left\{ \left(x_i^t, y_i^t, c_i^t\right) \right\}_{i=1}^{K}, \quad K = 17$$

where $(x_i^t, y_i^t)$ denote the horizontal and vertical coordinates of keypoint $i$, and $c_i^t \in [0, 1]$ denotes the detector confidence score. Flattening $P_t$ yields a $51$-dimensional feature vector per frame. While pose-only features do not explicitly encode shuttlecock position or racket-face angle, they provide a compact, privacy-preserving, and biomechanically interpretable representation of full-body technique execution.

### 2.4 Deep Learning for Sequential Pose Modeling
Because distinct badminton strokes often share visually similar postures at isolated instants (for instance, early preparation of a *Smash* vs. an overhead defense, or lunge postures in *Net Shot* vs. *Lift*), modeling temporal dynamics across consecutive frames is essential.

#### 2.4.1 Spatial Baseline: Convolutional Neural Network (1D/2D CNN)
Convolutional Neural Networks extract local receptive-field patterns across joint channels and short temporal neighborhoods. While computationally lightweight, purely convolutional baselines lack explicit recurrent state memory to capture long-range coordination between preparatory backswing and post-impact follow-through.

#### 2.4.2 Unidirectional Hybrid: CNN-LSTM
CNN-LSTM combines local convolutional feature extraction with Long Short-Term Memory (LSTM) cells [7] governed by input, forget, and output gates. However, unidirectional recurrent processing only conditions frame $t$ on past frames ($\le t$), whereas accurately classifying a stroke centered at impact benefits equally from observing the preparatory wind-up ($< t_{\text{hit}}$) and the follow-through trajectory ($> t_{\text{hit}}$).

#### 2.4.3 Bidirectional Representation Learning: BiLSTM and MLP-BiGRU
Bidirectional recurrent architectures process temporal sequences in both forward ($\overrightarrow{h}_t$) and backward ($\overleftarrow{h}_t$) directions:
- **BiLSTM for Temporal Hit Detection**: Utilizing memory cells with three gating mechanisms [7], a two-layer **BiLSTM** excels at modeling sharp kinematic transitions (rapid wrist whip and elbow extension peaks) within a $30$-frame sliding window to pinpoint shuttlecock contact frames.
- **MLP-BiGRU for Stroke Classification**: Combining a **Multi-Layer Perceptron (MLP)** spatial projection (`Dense(128) -> Dense(64)`) with a **Bidirectional Gated Recurrent Unit (BiGRU)** [8] (using *Update* and *Reset* gates with fewer parameters than LSTM) reduces overfitting on medium-scale skeletal datasets while capturing full bidirectional context across the $21$-frame stroke window.

| Criteria | CNN (Baseline) | CNN-LSTM | MLP-BiGRU (Selected Classifier) | BiLSTM (Selected Hit Detector) |
| :--- | :--- | :--- | :--- | :--- |
| **Core Architecture** | Conv + Pooling + Dense | Conv + Unidirectional LSTM | MLP (`128→64`) + BiGRU (`96`) | 2-Layer BiLSTM (`96×2`) + LayerNorm |
| **Feature Learning** | Local spatial/short-window | Local spatial + forward sequence | Nonlinear joint embedding + bidirectional sequence | BBox-normalized pose + bidirectional sequence |
| **Temporal Context** | Fixed local kernel | Past frames only ($\le t$) | Past & future frames ($t - 10 \dots t + 10$) | Sliding 30-frame window + 3-frame streak |
| **Role in System** | Architectural reference | Architectural reference | **Primary 5-stroke classifier** | **Primary impact frame detector** |

*Table II. Comparison of Sequential Deep Learning Architectures in the Research Framework.*

### 2.5 Target Badminton Technique Taxonomy (5-Class Pose-Only Design)
In pose-only stroke analysis (without high-speed shuttlecock tracking), overhead *Drop Shot* and *Clear* exhibit preparatory skeletal kinematics closely overlapping with *Smash* and *Lift*. Based on empirical dataset curation on the Badminton Full-Body Motion Dataset (**BFMD**), `Drop Shot` was excluded (`bfmd_pose_21_5class_no_drop`) to establish five biomechanically distinct rally stroke classes:

1. **Smash (`smash`)**: Aggressive overhead attacking stroke characterized by full trunk rotation, high contact point, rapid shoulder internal rotation, and steep elbow extension (`158.2°` median right-elbow angle at impact).
2. **Drive (`drive`)**: Fast, flat mid-court stroke featuring a compact horizontal swing, upright trunk (`16.0°` median lean at impact), and quick forearm snap in front of the body.
3. **Net Shot (`net_shot`)**: Delicate front-court stroke played near the net tape, marked by deep lunging knee flexion (`120.4°` left knee / `130.2°` right knee median at impact) and controlled wrist extension.
4. **Lift (`lift`)**: Underhand defensive/neutral stroke sending the shuttlecock high and deep to the opponent's backcourt, involving low center of gravity, pronounced hip flexion (`90.0°` right hip median at impact), and upward arm follow-through.
5. **Block (`block`)**: Compact defensive stroke absorbing pace from an opponent's smash, characterized by wide, stable stance, minimal backswing, and controlled racket-arm extension (`165.4°` right-elbow median at impact).

| Class ID | Technique | Vietnamese Label | Primary Biomechanical Characteristics |
| :---: | :--- | :--- | :--- |
| `0` | **Smash** | Đập cầu | Overhead power attack; trunk rotation, high shoulder elevation, rapid arm extension |
| `1` | **Drive** | Tạt cầu | Fast horizontal mid-court exchange; upright posture, compact swing arc |
| `2` | **Net Shot** | Bỏ nhỏ | Soft front-court control; deep forward lunge, stabilized shoulder and extended elbow |
| `3` | **Lift** | Phông / Lốp cầu | Deep underhand upward stroke; low hip/knee center of gravity, upward follow-through |
| `4` | **Block** | Chặn cầu | Defensive smash neutralization; compact preparation, firm forearm angle, quick recovery |

*Table III. Five Target Badminton Techniques Implemented in SmashMentor.*

### 2.6 Movement Quality Assessment (MQA)
Following vision-based AQA principles [2], movement quality must be evaluated against **technique-specific** and **phase-specific** biomechanical benchmarks rather than a single global posture rule. SmashMentor decomposes each detected stroke into preparation (`before_hit`), contact (`hit`), and recovery/follow-through (`after_hit`), evaluating upper-limb, trunk, and lower-limb joint angles against empirical quantile distributions derived from reference executions.

### 2.7 Research Gap and Problem Formulation
Integrating untrimmed video player tracking, impact detection, multi-class stroke classification, robust biomechanical scoring, and intelligible feedback into an affordable court-ready system remains under-explored. Accordingly, the central research question addressed in this project is:

> **How can monocular human pose estimation, multi-object tracking, bidirectional recurrent neural networks, and reference-distribution joint-angle analysis be unified within an Edge–Host web platform to accurately detect, classify, score, and coach badminton strokes from untrimmed videos?**

### 2.8 System Requirements Specification

#### 2.8.1 Functional Requirements
1. Capture Full-HD (`1920×1080 @ 30 FPS`) training videos remotely via a **Raspberry Pi** camera client with live alignment preview, and support direct `.mp4` video uploads from web browsers.
2. Detect and track multiple people on court using **YOLOv8n-Pose** and **ByteTrack**, allowing interactive target-player selection and automatic skipping of empty or occluded frames.
3. Automatically detect shuttlecock impact frames using the **BiLSTM Hit Detector** and classify each stroke into **Smash**, **Drive**, **Net Shot**, **Lift**, or **Block** via **MLP-BiGRU V3**.
4. Compute nine 2D biomechanical angles across three swing phases and generate `0–100` **Golden-Angle** phase and overall scores.
5. Generate natural Vietnamese coaching feedback via **Google Gemini API** (with offline rule-based fallback).
6. Isolate user profiles, sessions, videos, and stroke histories across accounts using **SQLite** authentication (plus temporary guest sessions with automatic TTL cleanup).

#### 2.8.2 Non-Functional Requirements
- **Resilience & Fault Tolerance**: Automatic timeout detection and session recovery if the Raspberry Pi is offline or disconnects mid-recording (`6s` online check, `12s` recording heartbeat, `30s` upload timeout).
- **Concurrency & Data Privacy**: Independent per-account analysis states (`owner_sessions`), PBKDF2-HMAC-SHA256 password hashing (`120,000` iterations), and authenticated video streaming.
- **Usability**: Clean dark-mode web interface requiring zero technical knowledge of joint degrees from end users.

---

## III. Methodology and System Design

### A. System Architecture
SmashMentor implements a decoupled **Edge–Host Architecture** consisting of seven coordinated modules (illustrated in **Figure 1**):
1. **Video Acquisition Module (`pi_camera.py` & Web Upload)**: On Raspberry Pi, FFmpeg streams `2 FPS` MJPEG previews during idle alignment and records local `libx264` (`ultrafast`, `yuv420p`, `+faststart`) MP4 files during active rallies, validating streams with `ffprobe` prior to HTTP upload. Users without a Pi can upload recorded MP4 clips directly via the web portal.
2. **Pose Estimation & Interactive Tracking Module**: Runs `YOLOv8n-Pose` (`imgsz=640`, `conf=0.35`) with `ByteTrack`. Each concurrent user session instantiates an isolated tracker to prevent cross-account ID collisions. When no target is locked—or when the target ID disappears—the server publishes an annotated selection frame (`waiting_selection`) to the browser, supporting one-click player locking or `id_change` occlusion skipping.
3. **Temporal Hit Detection Module (`HitDetector`)**: Scans contiguous $30$-frame windows of bounding-box-normalized keypoints using PyTorch **BiLSTM** to detect frame-accurate hit events.
4. **Stroke Classification Module (`MLP-BiGRU V3`)**: Extracts the $21$-frame global-normalized pose window $[t_{\text{hit}}-10, t_{\text{hit}}+10]$ and predicts top-3 stroke probabilities via TensorFlow/Keras.
5. **Golden-Angle MQA Module**: Computes $9$ geometric angles per frame, aggregates phase medians, and scores deviations against `135` BFMD reference distributions.
6. **Hybrid Coaching Module**: Queries `gemini-2.5-flash` (or configured Gemini model) with structured worst-joint deviations, filtering out raw numeric degree outputs via regex validation and falling back to deterministic coaching rules when offline.
7. **Multi-Account Persistence & Web UI (`database.py` + `web/`)**: Stores `users`, `sessions`, `videos`, and `hits` in `smashmentor.db` (SQLite WAL mode) and renders real-time progress, stroke breakdowns, BMI/reach metrics, and paginated histories.

![Figure 1. SmashMentor End-to-End System Architecture](report_figures/fig1_system_architecture.png)
*Figure 1. End-to-end architecture of the SmashMentor (SmashVision) Edge–Host AI analysis platform.*

---

### B. Dataset Curation and Partitioning
Model development and evaluation combine the curated **BFMD 5-Class Pose-Only Dataset (`bfmd_pose_21_5class_no_drop`)** with **self-collected validation videos** captured via Raspberry Pi and court recordings:
- **Stroke Classification Dataset (`6,633` sequences)**: Each sample comprises $T = 21$ consecutive frames centered at shuttlecock impact (`frame 10`), with $51$ pose features per frame. The dataset is partitioned into **Training (`2,624` original sequences; class-balanced during optimization)**, **Validation (`2,135` sequences)**, and **Testing (`1,874` sequences)** without sample overlap.
- **Hit Detection Evaluation Dataset (`5,405` windows)**: Sliding $30$-frame windows labeled as impact (`2,545` positive windows) vs. non-impact motion (`2,860` negative windows) for binary temporal event evaluation.
- **Self-Collected System Videos**: Indoor and court MP4 recordings (`1920×1080 @ 30 FPS`) used to validate end-to-end multi-person tracking, Raspberry Pi upload reliability, Golden-Angle scoring, and Gemini coaching generation (`32+` full pipeline hit evaluations).

| Dataset Subset | Role in Pipeline | Window Shape | Number of Sequences / Windows | Percentage (%) |
| :--- | :--- | :---: | :---: | :---: |
| **BFMD Training Split** | Classifier training & Golden-Angle reference statistics | `21 × 51` | 2,624 | 39.56% |
| **BFMD Validation Split** | Hyperparameter tuning, LR scheduling & early stopping | `21 × 51` | 2,135 | 32.19% |
| **BFMD Testing Split** | Held-out 5-stroke classification evaluation | `21 × 51` | 1,874 | 28.25% |
| **Total Stroke Dataset** | **5-Class Pose-Only Stroke Corpus** | **`21 × 51`** | **6,633** | **100.00%** |
| **Hit Detector Test Set** | Held-out binary impact window evaluation (`2,545` pos / `2,860` neg) | `30 × 51` | 5,405 | — |

*Table IV. Dataset Subsets and Partitioning Summary.*

| Class ID | Technique | Training Samples (`golden_angle_reference`) | Testing Samples (`support`) | Test Share (%) |
| :---: | :--- | :---: | :---: | :---: |
| `0` | **Smash** | 650 | 332 | 17.72% |
| `1` | **Drive** | 311 | 241 | 12.86% |
| `2` | **Net Shot** | 650 | 639 | 34.10% |
| `3` | **Lift** | 650 | 450 | 24.01% |
| `4` | **Block** | 363 | 212 | 11.31% |
| **Total** | **All 5 Classes** | **2,624** | **1,874** | **100.00%** |

*Table V. Per-Class Sample Distribution in Training Reference and Held-Out Test Splits.*

---

### C. Dual Pose Normalization Strategy
A key engineering insight in SmashMentor is that **hit detection** and **stroke classification** benefit from distinct coordinate normalizations:

1. **Frame Validity Gating**: A tracked player pose $P_t \in \mathbb{R}^{17 \times 3}$ is accepted only if all values are finite and at least `60%` of keypoints satisfy $c_i^t \ge 0.25$; otherwise, temporal buffers are reset to prevent corrupted trajectories.
2. **Bounding-Box Local Normalization (for `BiLSTM Hit Detector`)**: Given player bounding box $(x_1, y_1, x_2, y_2)$, keypoint coordinates are normalized relative to the player's instantaneous bounding box:
   $$\tilde{x}_i^{\text{box}} = \frac{x_i - x_1}{\max(x_2 - x_1, 1)}, \qquad \tilde{y}_i^{\text{box}} = \frac{y_i - y_1}{\max(y_2 - y_1, 1)}$$
   This isolates internal limb articulation (wrist whip, elbow extension) regardless of where the player stands on court.
3. **Global Frame + Z-Score Normalization (for `MLP-BiGRU V3 Classifier`)**: Coordinates are first scaled by frame resolution $(W_{\text{img}}, H_{\text{img}})$ and then standardized using training-split statistics ($\mu_x = 0.4903$, $\sigma_x = 0.2330$, $\mu_y = 0.3722$, $\sigma_y = 0.2603$):
   $$\hat{x}_i = \frac{x_i / W_{\text{img}} - \mu_x}{\sigma_x}, \qquad \hat{y}_i = \frac{y_i / H_{\text{img}} - \mu_y}{\sigma_y}$$
   For any missing or occluded keypoint ($c_i \le 0$), $(\hat{x}_i, \hat{y}_i)$ are zero-masked ($\hat{x}_i = \hat{y}_i = 0$) while preserving raw confidence $c_i$.

---

### D. Deep Learning Model Architectures

#### 1. Two-Layer BiLSTM Temporal Hit Detector
Given a contiguous sequence $X_{\text{hit}} \in \mathbb{R}^{30 \times 51}$ belonging to the same `track_id`, the `HitDetector` computes:
$$H = \text{BiLSTM}_{2\text{-layer}}(X_{\text{hit}}; \text{hidden}=96, \text{dropout}=0.3) \in \mathbb{R}^{30 \times 192}$$
$$p_{\text{hit}} = \sigma\!\left(W_{\text{fc}} \cdot \text{Dropout}\!\left(\text{LayerNorm}(H_{-1})\right) + b_{\text{fc}}\right)$$
To suppress transient false positives during fast footwork, a hit event is triggered only when $p_{\text{hit}} \ge 0.60$ persists for `CONFIRM_FRAMES = 3` consecutive frames and at least `MIN_HIT_GAP = 15` frames have elapsed since the previous hit. Once triggered at `event_frame`, the pipeline waits `10` additional frames to assemble the full $21$-frame window `[event_frame - 10, event_frame + 10]`.

#### 2. MLP-BiGRU V3 Five-Class Stroke Classifier
Given the standardized sequence $X_{\text{cls}} \in \mathbb{R}^{21 \times 51}$, two time-distributed dense layers (`128` and `64` units, L2 regularization $10^{-5}$) project frame-level joint configurations into a compact latent space before a **Bidirectional GRU (`96` units per direction)** models forward preparation and backward follow-through dynamics. The final representation is passed through a `5`-way Softmax layer:
$$\hat{y} = \text{Softmax}(W h_{\text{BiGRU}} + b), \qquad y_{\text{pred}} = \arg\max_{c \in \{0..4\}} \hat{y}_c$$
The model is trained with Adam (`lr = 0.0003`, gradient clipping `clipnorm = 1.0`, `batch_size = 32`), ReduceLROnPlateau learning-rate halving, and early stopping (converging at `33` epochs with best validation loss at epoch `18`).

---

### E. Biomechanical Movement Quality Assessment (Golden-Angle Scoring)

#### 1. Nine Geometric Joint and Posture Angles
At each frame of the $21$-frame stroke window, keypoints with confidence $\ge 0.25$ are rescaled to pixel space to preserve true aspect-ratio geometry. Eight anatomical joint angles are computed from 3-pointCOCO triplets $(A, B, C)$ centered at vertex joint $B$ (illustrated in **Figure 2**):
$$\theta(A, B, C) = \arccos\!\left(\text{clip}\!\left(\frac{(A - B) \cdot (C - B)}{\|A - B\|_2 \, \|C - B\|_2}, -1, 1\right)\right) \times \frac{180^\circ}{\pi}$$
Specifically: `left_elbow` `(5,7,9)`, `right_elbow` `(6,8,10)`, `left_shoulder` `(7,5,11)`, `right_shoulder` `(8,6,12)`, `left_hip` `(5,11,13)`, `right_hip` `(6,12,14)`, `left_knee` `(11,13,15)`, and `right_knee` `(12,14,16)`. In addition, **trunk lean** (`trunk_lean`) measures upper-body inclination between the hip-to-shoulder midpoint vector $\mathbf{v}_{\text{trunk}} = \frac{P_5+P_6}{2} - \frac{P_{11}+P_{12}}{2}$ and the upward vertical unit vector $\mathbf{u}_y = (0, -1)$.

![Figure 2. YOLOv8-Pose Keypoints and 9 Biomechanical Angles](report_figures/fig6_joint_angle_skeleton.png)
*Figure 2. Illustration of the 17 COCO keypoints and the 9 geometric joint and trunk angles evaluated by SmashMentor.*

#### 2. Three-Phase Aggregation and Robust Gaussian Scoring
Each $21$-frame stroke sequence is divided into three biomechanical phases:
- **Before Hit (`before_hit`, frames `0–9`)**: Racket preparation, backswing, and stance loading (requires $\ge 3$ valid frames per joint; aggregated via median).
- **Hit Keyframe (`hit`, frame `10`)**: Instant of shuttlecock impact (single keyframe measurement).
- **After Hit (`after_hit`, frames `11–20`)**: Follow-through deceleration and recovery posture ($\ge 3$ valid frames; aggregated via median).

For predicted stroke class $c$, phase $p$, and joint $j$, the player's measured angle $\theta_{p,j}$ is compared against the empirical BFMD reference median $\tilde{\theta}_{c,p,j}$ and interquartile range $[Q_{25}, Q_{75}]$ from `golden_angle_reference.csv`. An outlier-resistant spread $\sigma_{c,p,j}$ is estimated via the normal-consistent IQR scale:
$$\sigma_{\text{IQR}} = \frac{Q_{75} - Q_{25}}{1.349}, \qquad z_{p,j} = \frac{\left|\theta_{p,j} - \tilde{\theta}_{c,p,j}\right|}{\max(\sigma_{c,p,j}, 5.0^\circ)}$$
The joint similarity score $s_{p,j} \in (0, 100]$ is mapped through a Gaussian kernel:
$$s_{p,j} = 100 \cdot \exp\!\left(-0.5 \, z_{p,j}^2\right)$$
Phase scores $S_p$ are obtained as the arithmetic mean of valid joint scores in phase $p$, and the overall stroke quality score $S_{\text{overall}}$ is the mean across all evaluated `(phase, joint)` pairs, categorized on the user profile into **Very Good / Excellent** ($\ge 85$), **Good / Fair** ($70\text{–}84.9$), and **Needs Improvement** ($< 70$).

---

## IV. Results, Evaluation, and Conclusion

### A. Experimental Results

#### 1. Temporal Hit Detection Performance (`BiLSTM`)
Evaluated on $N = 5,405$ held-out $30$-frame test windows ($2,545$ positive hit windows and $2,860$ non-hit windows), the two-layer **BiLSTM Hit Detector** achieves strong discrimination at both standard ($\tau = 0.50$) and production ($\tau = 0.60$) probability thresholds (**Table VI** and **Figure 3**). Raising the operating threshold to $\tau = 0.60$ increases precision to **`92.48%`** while maintaining **`97.17%` recall** and **`94.95%` overall accuracy**, ensuring very few missed strokes during rally analysis while minimizing false triggers.

| Operating Threshold ($\tau$) | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | TP | FP | FN | TN |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\tau = 0.50$ | 94.65% | 91.56% | **97.64%** | 94.50% | 2,485 | 229 | 60 | 2,631 |
| **$\tau = 0.60$ (Deployed)** | **94.95%** | **92.48%** | 97.17% | **94.77%** | **2,473** | **201** | **72** | **2,659** |

*Table VI. Binary Evaluation Results of the 2-Layer BiLSTM Hit Detector ($N = 5,405$ Windows).*

![Figure 3. BiLSTM Hit Detector Confusion Matrix](report_figures/fig_hit_detector_cm.png)
*Figure 3. Confusion matrix of the BiLSTM Hit Detector on the held-out test set at production threshold $\tau = 0.60$.*

---

#### 2. Five-Class Badminton Technique Recognition Results (`MLP-BiGRU V3`)
During training over `33` epochs (`best_val_loss = 0.9556` at epoch `18`, peak `val_accuracy = 67.35%`), **MLP-BiGRU V3** demonstrated smooth convergence without severe divergence (**Figure 4** and **Figure 5**). On the held-out test split of $N = 1,874$ sequences (**Table VII** and **Figure 6**), the model achieves **`70.01%` overall accuracy**, **`70.73%` weighted precision**, and **`70.19%` weighted F1-score** (`68.51%` macro F1) using **pose keypoints alone** (zero RGB pixels, racket, or shuttlecock inputs).

| Stroke Class | Precision (%) | Recall (%) | F1-Score (%) | Test Support ($N$) |
| :--- | :---: | :---: | :---: | :---: |
| **Smash** | **88.48%** | **87.95%** | **88.22%** | 332 |
| **Drive** | 53.91% | 54.36% | 54.13% | 241 |
| **Net Shot** | 73.28% | 69.95% | 71.58% | 639 |
| **Lift** | 71.29% | 65.11% | 68.06% | 450 |
| **Block** | 53.21% | 70.28% | 60.57% | 212 |
| **Accuracy** | — | — | **70.01%** | **1,874** |
| **Macro Average** | 68.04% | 69.53% | 68.51% | 1,874 |
| **Weighted Average** | **70.73%** | **70.01%** | **70.19%** | 1,874 |

*Table VII. Held-Out Test Performance of the MLP-BiGRU V3 Five-Class Stroke Classifier ($N = 1,874$).*

![Figure 4. MLP-BiGRU V3 Training and Validation Accuracy](report_figures/accuracy_pose_only_v3.png)
*Figure 4. Training and validation accuracy curves of MLP-BiGRU V3 across 33 epochs.*

![Figure 5. MLP-BiGRU V3 Training and Validation Loss](report_figures/loss_pose_only_v3.png)
*Figure 5. Training and validation cross-entropy loss curves of MLP-BiGRU V3.*

![Figure 6. MLP-BiGRU V3 Per-Class Metrics](report_figures/fig_per_class_metrics.png)
*Figure 6. Per-class Precision, Recall, and F1-score comparison across the five target badminton strokes.*

---

#### 3. Confusion Matrix and Error Analysis
The $5 \times 5$ test confusion matrix (**Table VIII** and **Figure 7**) reveals clear biomechanical patterns:
1. **High Distinctiveness of Overhead Smash (`292 / 332` correct, `87.95%` recall)**: Because *Smash* involves explosive overhead shoulder elevation (`97.2°` median right-shoulder angle at impact vs. `63.7°–75.7°` for other strokes) and pronounced full-body rotation, MLP-BiGRU V3 separates it cleanly from underhand and front-court strokes.
2. **Reciprocal Confusion Between `Net Shot` and `Lift` (`105` Net Shots predicted as Lift; `112` Lifts predicted as Net Shot)**: Both strokes are executed from a deep forward lunge in the front/mid-court with similar lower-body knee and hip flexion during `before_hit` and `hit`. Without shuttlecock trajectory (high deep arc for *Lift* vs. tight net tumble for *Net Shot*), subtle wrist flick differences at `640px` pose resolution account for the majority of cross-errors.
3. **Overlap Between `Drive` and `Block` (`56` Drives predicted as Block; `35` Blocks predicted as Drive)**: Both are compact, flat-racket mid-court strokes with minimal backswing; when a defensive block is played actively in front of the torso, its skeletal trajectory closely resembles a short drive.

| True \ Predicted | Smash | Drive | Net Shot | Lift | Block | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Smash** | **292** | 26 | 7 | 1 | 6 | 332 |
| **Drive** | 22 | **131** | 24 | 8 | 56 | 241 |
| **Net Shot** | 9 | 32 | **447** | 105 | 46 | 639 |
| **Lift** | 3 | 19 | 112 | **293** | 23 | 450 |
| **Block** | 4 | 35 | 20 | 4 | **149** | 212 |

*Table VIII. Confusion Matrix of MLP-BiGRU V3 on the Held-Out Test Set ($N = 1,874$).*

![Figure 7. Confusion Matrix of MLP-BiGRU V3](report_figures/confusion_matrix_pose_only_v3.png)
*Figure 7. Normalized/raw confusion matrix visualization of the MLP-BiGRU V3 five-class model.*

---

#### 4. Movement Quality Assessment & Coaching Results
**Table IX** and **Figure 8** present representative real stroke evaluations recorded in `smashmentor.db` and `match_results/` from uploaded rally clips and live **Raspberry Pi** sessions:
- In **Sample 1 (`Block`, Score `80.18 / 100` — Good)**, preparation (`85.43`) and impact (`82.23`) closely match BFMD medians, whereas post-hit right-hip extension (`174.4°` vs. `119.1°` reference median) lowers follow-through recovery (`72.87`), prompting coaching advice to stabilize shoulder/torso posture upon contact and recover defensive stance.
- In **Sample 2 (`Smash`, Score `66.98 / 100` — Needs Improvement)**, right-shoulder elevation at impact is insufficient (`-85.7°` deviation from overhead median `97.2°`), and Gemini Coach translates this directly into actionable advice to open the hitting shoulder higher and engage forward trunk rotation rather than relying solely on arm swing.
- In **Sample 3 (`Block` via Raspberry Pi Camera, Confidence `91.7%`, Score `60.61 / 100` — Needs Improvement)**, excessive right-elbow flexion at contact (`hit` score `64.61`, `after_hit` `50.55`) is pinpointed and converted into a natural cue to keep the racket arm comfortably extended in front of the body.

| Sample | Source Video | Detected Stroke (Conf.) | Before Hit | Hit Keyframe | After Hit | Overall Score & Category | Primary Biomechanical Issue & Generated Coaching Summary |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Sample 1** | Rally Clip (`test1`, F234) | **Block** (`46.4%`) | 85.43 | 82.23 | 72.87 | **80.18 / 100** (*Good*) | Low right shoulder at impact (`-54.1°`) & upright hip recovery (`+55.3°`); raise racket shoulder slightly and reset defensive base. |
| **Sample 2** | Rally Clip (`test1`, F273) | **Smash** (`50.4%`) | 65.40 | 69.03 | 66.52 | **66.98 / 100** (*Needs Imp.*) | Insufficient right-shoulder elevation at contact (`-85.7°`); elevate hitting arm higher and rotate trunk forward into impact. |
| **Sample 3** | Pi Camera (`f9fabba5`) | **Block** (`91.7%`) | 66.66 | 64.61 | 50.55 | **60.61 / 100** (*Needs Imp.*) | Over-flexed right elbow at contact & unstable follow-through; maintain firmer forearm extension in front of torso. |
| **Sample 4** | Pi Camera (`2527471c`) | **Block** (`81.9%`) | 57.86 | 66.10 | 71.41 | **65.12 / 100** (*Needs Imp.*) | Cramped preparatory posture (`before_hit` `57.86`); widen ready stance and prepare racket earlier before impact. |

*Table IX. Representative End-to-End Movement Quality Assessment and AI Coaching Outputs.*

![Figure 8. Representative Movement Quality Assessment Phase Breakdown](report_figures/fig7_mqa_sample_breakdown.png)
*Figure 8. Phase-level Golden-Angle similarity scores across representative evaluated strokes.*

---

#### 5. Model Footprint and System Functionality Evaluation
All three deployed neural networks maintain compact memory footprints (**Table X**), allowing concurrent multi-user operation on a single Windows workstation without dedicated datacenter hardware:
- `YOLOv8n-Pose` (`yolov8n-pose.pt`): **`6.52 MB`**
- `BiLSTM Hit Detector` (`best_hit_detector.pt`): **`1.30 MB`**
- `MLP-BiGRU V3 Classifier` (`best_model_pose_only_v3.keras`): **`1.32 MB`**
- **Total Combined AI Model Disk Footprint**: **`9.14 MB`**

Functional verification across the Web Dashboard (`index.html`), Profile & Analytics Portal (`profile.html`), Authentication (`login.html`), and Raspberry Pi client (`pi_camera.py`) confirmed:
1. **Multi-Account Isolation**: Separate SQLite-authenticated users can upload and analyze the same or different videos concurrently without session blocking or cross-account data leakage.
2. **Hardware Disconnect Resilience**: Offline Raspberry Pi state checks (`503` guard prior to recording) and automatic phase timeouts (`6s / 12s / 30s`) prevent UI hangs when camera hardware is powered off or loses Wi-Fi.
3. **Zero-Jargon Feedback**: Regex post-filtering guarantees players receive intuitive body-feel instructions rather than raw degree tables.

| Deployed Component | Framework | Input Tensor | Model File Size | Primary Runtime Role |
| :--- | :--- | :---: | :---: | :--- |
| **YOLOv8n-Pose + ByteTrack** | Ultralytics / PyTorch | `640 × 640 × 3` | 6.52 MB | Per-frame 17-keypoint extraction & player ID tracking |
| **2-Layer BiLSTM Hit Detector** | PyTorch | `1 × 30 × 51` | 1.30 MB | Sliding-window shuttlecock impact localization |
| **MLP-BiGRU V3 Classifier** | TensorFlow / Keras | `1 × 21 × 51` | 1.32 MB | 5-class stroke recognition around detected hits |
| **Golden-Angle Scorer** | NumPy / Vector Math | `21 × 17 × 3` | 22 KB CSV | 9-angle × 3-phase IQR Gaussian biomechanical scoring |

*Table X. Deployed Model Specifications and Computational Footprint.*

---

### B. Limitations and Challenges
1. **Absence of Shuttlecock and Racket Keypoints**: Because classification relies purely on $17$ human body keypoints, strokes sharing similar lower-body lunges or compact mid-court swings (*Net Shot* vs. *Lift*, and *Drive* vs. *Block*) exhibit higher confusion than *Smash*.
2. **2D Monocular Viewpoint Sensitivity**: Projected 2D joint angles vary with camera azimuth and elevation angles relative to the court; extreme rear-view or severe occlusion angles degrade keypoint confidence below `0.25`, causing incomplete `21`-frame pose windows to be skipped.
3. **Empirical Reference Distribution Scope**: As noted in `golden_angle_config.json`, Golden-Angle scores measure statistical similarity to BFMD training distributions rather than universal clinical or biomechanical optimality across all body somatotypes and handedness profiles (e.g., left-handed vs. right-handed symmetry).

---

### C. Conclusion and Future Work

#### 1. Conclusion
This project presented **SmashMentor (SmashVision)**, a complete AI-driven badminton technique recognition and performance analysis system bridging edge video capture, multi-person pose tracking, sequential deep learning, biomechanical joint-angle evaluation, and generative AI coaching. By combining **YOLOv8n-Pose** and **ByteTrack** with a **`94.95%`-accurate BiLSTM Hit Detector** and a **`70.01%`-accurate (`88.22%` Smash F1) MLP-BiGRU V3 Stroke Classifier** inside a compact **`9.14 MB`** total model footprint, the platform reliably segments untrimmed videos into scored stroke events. Coupled with **IQR-robust Golden-Angle scoring**, **Gemini LLM feedback**, and **SQLite multi-account session isolation**, SmashMentor delivers an accessible, practical digital training assistant for badminton players.

#### 2. Future Work
- **Shuttlecock & Racket Fusion**: Incorporate lightweight shuttlecock trajectory tracking (e.g., TrackNet) and racket-pose keypoints to resolve *Net Shot* vs. *Lift* and re-introduce *Drop Shot* and *Clear* categories.
- **Handedness-Aware & 3D Pose Lifting**: Mirror left/right reference joint distributions automatically based on the user's `hand` profile attribute (`Tay trái` / `Tay phải`) stored in SQLite, and explore 2D-to-3D pose lifting for viewpoint invariance.
- **Real-Time Streaming Inference & Video Clip Replay**: Export annotated 21-frame slow-motion skeleton overlays per hit directly in the web video player alongside coach commentary.

---

## References
[1] G. Aulton et al., "Deep learning-based human pose estimation in sports movement analysis, performance optimization, and injury prevention: A review," *Sports Biomechanics / Computer Vision in Sports*, 2023.

[2] Y. Liu et al., "Vision-based human action quality assessment: A systematic review," *IEEE Transactions on Circuits and Systems for Video Technology*, 2023.

[3] J. Li et al., "Deep learning-based framework for badminton action recognition and quality assessment using pose tracking, SlowFast, and Siamese networks," *Multimedia Tools and Applications*, 2023.

[4] Z. Luo et al., "An integrated deep learning framework for real-time badminton action recognition and human pose estimation at the shot level," *Sensors*, 2023.

[5] M. Fadhlan and U. K. Wiil, "LSTM-based badminton stroke classification using human pose keypoints under varying viewpoints," *Procedia Computer Science*, 2022.

[6] G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8: State-of-the-art object detection and human pose estimation," *Ultralytics*, 2023. [Online]. Available: https://docs.ultralytics.com

[7] S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.

[8] K. Cho et al., "Learning phrase representations using RNN encoder–decoder for statistical machine translation," in *Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP)*, 2014, pp. 1724–1734.
