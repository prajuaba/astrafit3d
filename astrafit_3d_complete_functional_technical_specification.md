# AstraFit 3D: Functional & Technical Specification
**Target Platform:** Windows 10 (64-bit), Lenovo Legion Y-Series (Native USB 3.0 Type-A, NVIDIA GPU)  
**Primary Sensor:** Orbbec Astra Pro (UVC RGB + 850nm Structured Light IR Depth via OpenNI2)  
**Document Purpose:** Complete, unambiguous engineering blueprint for autonomous AI agent implementation.

---

## 1. System Overview & Architectural Goals
**AstraFit 3D** is a local-first, desktop 3D RGB-D bike fitting application. It replaces manual tape measures and dual-camera studio rigs with a single **Orbbec Astra Pro** positioned perpendicular to the bike's sagittal plane (`1.8 m – 2.2 m` distance, `~0.95 m` height, `0°` pitch/roll).

### Core Objectives
1. **True 3D Metric Tracking:** Eliminate perspective parallax and manual pixel calibration using Depth-to-Color (D2C) aligned 16-bit millimeter depth deprojection.
2. **Hybrid Precision Tracking:** Run MediaPipe Pose (`PoseLandmarker`) as a fallback/region-of-interest guide, snapping to high-contrast **6+1 neon anatomical sticker dots** via HSV centroid locking for `±2–4 mm` joint accuracy.
3. **Complete Commercial Workflow:** Guided calibration, contactless 4-click bike contact-point baseline measurement, 15–20 s multi-revolution crank-phase averaging, Before/After ghost overlay, Left/Right symmetry pass, Pain Map & Auto-Optimize solver, Aero CdA vs. Comfort estimator, +60m Fatigue-Drift simulator, New-Bike Frame Matcher, SQLite persistence, and 1-page printable PDF Fit Report.

---

## 2. Target Hardware & Environment Specification

| Layer | Requirement / Specification |
| :--- | :--- |
| **OS** | Windows 10 Pro/Home 64-bit |
| **Host Hardware** | Lenovo Legion Y-series laptop (native USB 3.0 Type-A, optional CUDA GPU) |
| **Camera** | Orbbec Astra Pro (original UVC + OpenNI2 firmware) |
| **RGB Stream** | UVC via OpenCV (`cv2.VideoCapture(1, cv2.CAP_DSHOW)` — index configurable in UI, default `1` because index `0` is Legion built-in webcam), `640×480 @ 30 fps` (or `1280×720 @ 30 fps` scaled to `640×480` for D2C parity) |
| **Depth Stream** | OpenNI2 (`openni` Python wrapper wrapping `OpenNI2.dll` x64 v2.3.0.86), `640×480`, `PIXEL_FORMAT_DEPTH_1_MM` (`uint16`), `30 fps` |
| **Active Range** | Working distance `1800 mm – 2200 mm`; Depth Masking threshold `Z_min = 1200 mm`, `Z_max = 2600 mm` |
| **Lighting & Setup** | Indoor LED/fluorescent lighting (no direct sunlight); plain matte wall ≥0.5 m behind bike; **no green screen required** |
| **Markers (Optional)** | 6 neon matte sticker dots (15–20 mm diameter: Green, Pink, or Orange) on camera-facing Greater Trochanter (hip), Lateral Femoral Epicondyle (knee), Lateral Malleolus (ankle), 5th Metatarsal Head (foot/pedal), Acromion (shoulder), Lateral Epicondyle of Humerus (elbow) + 1 optional dot on Bottom Bracket (crank bolt) |

---

## 3. Repository & Technology Stack

**Recommended Stack (Zero-cloud, single-machine desktop architecture):**
* **Backend (Python 3.10/3.11):** `FastAPI` + `uvicorn` + `websockets` (streams MJPEG/WebSocket frames & 30 Hz telemetry JSON to frontend)
* **Computer Vision & Signal Processing:** `opencv-python`, `mediapipe`, `numpy`, `scipy` (`scipy.signal.savgol_filter`, `scipy.interpolate.CubicSpline`), `openni`
* **Database:** `sqlite3` (embedded local file `astrafit.db`)
* **Report Generation:** `jinja2` + browser `window.print()` / `weasyprint` (1-page PDF Fit Report)
* **Frontend:** Single-page React or Vanilla HTML5 Canvas + Tailwind CSS served locally by FastAPI on `http://127.0.0.1:8000` (matching the existing `bike_fit_prototype.html` layout & aesthetic).

```text
astrafit_3d/
├── backend/
│   ├── main.py                 # FastAPI app, REST endpoints, WebSocket telemetry stream
│   ├── config.py               # Camera indices, OpenNI2 path, D2C intrinsics, thresholds
│   ├── camera_manager.py       # Dual-stream thread: UVC RGB + OpenNI2 Depth + Depth Masking
│   ├── calibration.py          # Checkerboard D2C stereo calibration & 4-click bike measurement
│   ├── tracker.py              # Hybrid MediaPipe Pose + HSV neon sticker centroid snapper
│   ├── biomechanics.py         # 3D dot products, circle-fit crank phase, multi-rev averaging
│   ├── solver.py               # Rule engine, Pain Map weights, Auto-Optimize, CdA & Frame Matcher
│   ├── database.py             # SQLite schema & CRUD operations
│   └── models.py               # Pydantic schemas for API requests/responses
├── frontend/
│   ├── index.html              # Production UI (upgraded from bike_fit_prototype.html)
│   └── report_template.html    # 1-page printable PDF Fit Report template
├── data/
│   ├── calibration.json        # Saved camera intrinsics (fx, fy, cx, cy) & extrinsics (R, T)
│   └── astrafit.db             # Local SQLite database
└── requirements.txt
```

---

## 4. Functional Requirements (FR)

### FR-1: Guided Setup & Camera Calibration Wizard
* **Camera Check:** Verify both UVC RGB (`camera_index`) and OpenNI2 Depth stream are active at ~30 fps. Display live FPS and frame drop counter.
* **Distance & Level Check:** Compute median depth `Z` at center ROI; show Green indicator when `1800 <= Z <= 2200 mm`, Amber/Red otherwise.
* **Depth Thresholding Toggle:** Enable/disable automatic background cutout (`1200 mm <= Z <= 2600 mm`), setting out-of-range pixels to `0` (transparent/masked) without requiring a green screen.
* **One-Time D2C Stereo Calibration:** Capture 10–15 pairs of a `9×6` checkerboard (`25 mm` square size) to compute and persist `data/calibration.json`.
* **4-Click Bike Baseline Measurement (No Rider):** User clicks **Bottom Bracket (BB)**, **Saddle Top Center**, **Handlebar Tops/Hoods**, and **Front & Rear Wheel Axles** on the aligned frame. System computes and stores exact starting geometry in mm: `saddle_height_mm`, `saddle_setback_mm`, `stack_mm`, `reach_mm`, `wheelbase_mm`. Includes a 2D fallback scale factor (`actual_wheelbase_mm / pixel_dist`) if depth on thin tubes returns `0 mm`.

### FR-2: Hybrid Pose & Sticker Marker Tracking
* **Mode Toggle:** `MARKERLESS` (MediaPipe Pose only, `±12 mm` jitter) vs. `HYBRID_STICKER` (MediaPipe ROI + HSV color centroid snap, `±2–4 mm` precision).
* **Selectable HSV Presets:**
  * `NEON_GREEN`: H `[35, 85]`, S `[100, 255]`, V `[100, 255]`
  * `NEON_PINK`: H `[140, 175]`, S `[90, 255]`, V `[100, 255]`
  * `NEON_ORANGE`: H `[5, 25]`, S `[120, 255]`, V `[120, 255]`
* **ROI Search Radius:** For each of the 6 anatomical landmarks detected by MediaPipe, crop a circular search window of radius `r = 35 px`, threshold by active HSV range, apply morphological open/close (`3×3` kernel), find largest contour with area `30 px² <= area <= 900 px²`, and snap landmark `(u, v)` to contour centroid `(cx, cy)`.
* **Occlusion Fallback:** If no valid sticker blob is found inside the search window (e.g., hip occluded by arm), gracefully fall back to the MediaPipe coordinate, mark `lock_status = "FALLBACK"` in UI diagnostics, and linearly interpolate short dropouts (`<= 3` frames).
* **3D Deprojection:** Sample the **median** of a `5×5` pixel depth patch around `(u, v)` (ignoring `0 mm` invalid pixels). Deproject to `(X, Y, Z)` in millimeters using pinhole intrinsics.

### FR-3: Multi-Revolution Biomechanical Engine
* **Recording Window:** Capture `15–20 seconds` at steady cadence (`70–110 RPM`). Automatically reject frames where cadence drops below `50 RPM` or rider stands up.
* **Crank Angle Sync:** Fit a 2D circle `(cx_bb, cy_bb, R)` via least-squares to the ankle/foot marker trajectory over the capture window to determine exact crank angle `θ ∈ [0°, 360°]` (`0° = TDC`, `180° = BDC`, `90° = 3 o'clock forward`).
* **Temporal Smoothing:** Apply Savitzky-Golay filter (`window_length=7`, `polyorder=2`) to 3D joint trajectories to suppress 30 fps depth jitter, then interpolate continuous `0°–360°` curves with `CubicSpline`.
* **Required Biomechanical Metrics (Target Zones for Endurance/Road):**

| Metric | Formula / Landmark Definition | Optimal Zone | Alert Threshold |
| :--- | :--- | :--- | :--- |
| **Max Knee Extension (BDC)** | 3D angle `(Hip → Knee → Ankle)` at max extension (~165°–195° crank) | `140° – 150°` | `< 135°` or `> 152°` |
| **Closed Hip Angle (TDC)** | 3D angle `(Shoulder → Hip → Knee)` at min value (~350°–20° crank) | `48° – 58°` | `< 44°` |
| **Torso Angle** | Angle of `(Hip → Shoulder)` vector above horizontal | `35° – 45°` | `< 30°` or `> 52°` |
| **Shoulder Flexion Angle** | 3D angle `(Hip → Shoulder → Elbow)` | `80° – 90°` | `> 92°` (over-reach) / `< 75°` (cramped) |
| **Elbow Flexion Angle** | 3D angle `(Shoulder → Elbow → Wrist)` | `150° – 165°` | `> 170°` (locked arms) |
| **KOPS Fore-Aft (3 o'clock)** | `X_knee - X_pedal` at `θ = 90°` (in mm) | `-10 mm to +10 mm` | `|offset| > 20 mm` |
| **Lateral Knee Wobble (Z-axis)** | Peak-to-peak `Z_knee(t) - mean(Z_hip, Z_ankle)` across downstroke | `< 6 mm` | `> 10 mm` |

### FR-4: Commercial Workflow & Differentiator Modules
1. **Before vs. After Ghost Overlay:** User clicks **Save Baseline** to lock current contact points and averaged angle curves. Subsequent live frames display a translucent ghost skeleton of the baseline posture and compute numeric deltas (`Before → After`).
2. **Left vs. Right Symmetry Pass:** Two-pass workflow (`CAPTURE_RIGHT` → prompt bike flip → `CAPTURE_LEFT`). Flag asymmetry if `|Right_Knee_BDC - Left_Knee_BDC| > 3°` or `|Right_Wobble - Left_Wobble| > 5 mm`.
3. **Rider Intake & Pain Map:** Checkboxes for `lower_back`, `neck_shoulders`, `hands_numbness`, `anterior_knee`, `posterior_knee`, `saddle_pressure` + goal (`endurance`, `race`, `gravel`, `minivelo`, `rehab`) + flexibility score (`1–5`).
4. **Instant Auto-Optimize Fit Solver:** Rule-based optimizer computing millimeter adjustments (`Δsaddle_height`, `Δsaddle_setback`, `Δstem_reach`, `Δspacer_stack`) weighted by active Pain Map selections.
5. **Dynamic Aero / CdA Drag Estimator:** Real-time approximation from torso angle:
   $$\text{CdA} = \text{clamp}\big(0.325 + (\theta_{\text{torso}} - 41) \times 0.0042,\; 0.24,\; 0.42\big)\text{ m}^2$$
   $$\Delta P_{\text{aero@35km/h}} = (0.325 - \text{CdA}) \times 620\text{ W}$$
6. **+60m Fatigue-Drift Simulation:** Toggle predicting late-ride posture breakdown (`+4 mm` knee wobble, torso rounding, shoulder creep, risk classification `Low / Moderate / High`).
7. **New-Bike Frame Matcher:** Compares rider's fitted effective Stack/Reach against stored target frames (e.g., *Endurance 54*, *Aero Race 54*, *Gravel 54*, *20" Mini-Velo*) and outputs required `spacers_mm` and `stem_length_mm`, warning if outside `0–40 mm` spacers or `70–130 mm` stem.
8. **1-Page Printable PDF Fit Report:** Generates clean summary containing rider profile, bike contact-point "Fit Recipe", Before/After angle table, Symmetry summary, Recommendations, and snapshot image.

---

## 5. Mathematical Specifications

### Pinhole 3D Deprojection
Given pixel `(u, v)`, valid median depth `Z` (mm), and intrinsics `(f_x, f_y, c_x, c_y)`:
$$X = \frac{(u - c_x) \cdot Z}{f_x}, \quad Y = \frac{(v - c_y) \cdot Z}{f_y}, \quad Z = Z$$

### 3D Joint Angle Calculation
Given three 3D points `A`, `B` (vertex), `C`:
$$\vec{u} = A - B, \quad \vec{v} = C - B$$
$$\theta = \arccos\!\left(\text{clamp}\left(\frac{\vec{u} \cdot \vec{v}}{\|\vec{u}\| \|\vec{v}\|},\; -1.0,\; 1.0\right)\right) \cdot \frac{180}{\pi}$$

---

## 6. SQLite Database Schema (`data/astrafit.db`)

```sql
CREATE TABLE riders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    height_mm REAL,
    inseam_mm REAL,
    flexibility_score INTEGER DEFAULT 3, -- 1 (stiff) to 5 (flexible)
    goal TEXT DEFAULT 'endurance',       -- endurance | race | gravel | minivelo | rehab
    pain_points_json TEXT DEFAULT '[]',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE bikes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rider_id INTEGER,
    label TEXT NOT NULL,
    frame_stack_mm REAL,
    frame_reach_mm REAL,
    crank_length_mm REAL DEFAULT 170.0,
    stem_length_mm REAL DEFAULT 100.0,
    spacers_mm REAL DEFAULT 20.0,
    saddle_height_mm REAL,
    saddle_setback_mm REAL,
    wheelbase_mm REAL,
    FOREIGN KEY (rider_id) REFERENCES riders(id)
);

CREATE TABLE fit_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rider_id INTEGER,
    bike_id INTEGER,
    side TEXT DEFAULT 'right',           -- right | left
    tracking_mode TEXT DEFAULT 'HYBRID_STICKER',
    sticker_color TEXT DEFAULT 'NEON_GREEN',
    baseline_metrics_json TEXT,
    final_metrics_json TEXT,
    adjustments_json TEXT,
    recommendations_json TEXT,
    aero_cda REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (rider_id) REFERENCES riders(id),
    FOREIGN KEY (bike_id) REFERENCES bikes(id)
);
```

---

## 7. Backend API Contract (FastAPI)

| Method & Endpoint | Description | Key Payload / Response |
| :--- | :--- | :--- |
| `GET /api/health` | Camera & OpenNI2 status | `{ rgb_ok, depth_ok, fps, median_depth_mm }` |
| `POST /api/camera/config` | Set RGB index, depth mask range, tracking mode, HSV color | `{ rgb_index, z_min, z_max, mode, sticker_color }` |
| `POST /api/calibration/measure` | Deproject 4–5 clicked RGB points to mm | `{ clicks: [{name, u, v}] }` → `{ saddle_height_mm, setback_mm, stack_mm, reach_mm, wheelbase_mm }` |
| `POST /api/session/record` | Start 15–20 s multi-rev averaging | `{ duration_s, side, rider_id, bike_id }` → Averaged 0°–360° telemetry |
| `POST /api/solver/optimize` | Run Auto-Optimize solver | `{ metrics, pain_points, goal }` → `{ delta_saddle_h, delta_setback, delta_stem, delta_spacers, recommendations }` |
| `GET /api/frames/match` | Match fitted cockpit to target frame | `?eff_stack=..&eff_reach=..&target_frame=..` → `{ spacers_mm, stem_mm, status }` |
| `GET /api/report/{session_id}` | Render 1-page printable Fit Report | HTML/PDF output |
| `WS /ws/live` | 30 Hz live stream | `{ frame_b64, depth_b64, keypoints_3d, angles, lock_status, diagnostics }` |

---

## 8. Non-Functional Requirements & Acceptance Criteria
1. **Latency & FPS:** End-to-end pipeline (OpenNI2 + RGB grab + MediaPipe + HSV snap + 3D deprojection + WebSocket push) must sustain **≥ 25 fps** on Lenovo Legion Y-series laptop at `640×480`.
2. **Thread Safety:** Camera capture (`camera_manager.py`) must run in a dedicated background daemon thread with a thread-safe ring buffer so UI requests never block frame acquisition.
3. **Graceful Degradation:** If the Orbbec Astra Pro is disconnected or `OpenNI2.dll` is absent, the backend must automatically enter **`SIMULATION_MODE`** feeding synthetic RGB-D kinematics so the frontend remains testable.
4. **Windows USB Stability:** Disable USB Root Hub selective suspend documented in setup; handle transient OpenNI2 timeouts with automatic reconnect (max 3 retries before alerting UI).
5. **Acceptance Verification:**
   * Measuring a stationary bike's wheelbase via 2-click 3D deprojection matches a tape measure within **±10 mm**.
   * `HYBRID_STICKER` mode achieves joint centroid jitter **≤ 4 mm** RMS over 100 static frames.
   * Full End-to-End session (Calibrate → Capture Right → Capture Left → Save Baseline → Optimize → Export PDF Report) completes cleanly with zero unhandled exceptions.